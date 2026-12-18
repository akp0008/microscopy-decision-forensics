#!/usr/bin/env python3
"""Phase 2 Master Experiment Runner: Baselines, Interpretable Models, Ablations,
Nonlinear Benchmarks, Permutation Controls, and 10x10 Cross-Trace Transfer Matrix.

Strict anti-leakage guarantees:
- Scaling, correlation/VIF pruning (`prune_vif_in_fold=True`), and regularization tuning
  occur strictly inside each training fold on active training candidates only.
- Spatial CV uses the Luce-IIA pixel-disjoint 4-quadrant candidate-subpool protocol
  (0.00 px overlap between all training candidates and the held-out quadrant R_q).

Writes all machine-readable outputs to results/core/:
- baselines_results.json
- core_models_results.json
- ablations_results.json
- nonlinear_results.json
- permutation_controls.json
- transfer_matrix.json
- learned_weights.json
- oof_predictions.npz
"""

from __future__ import annotations

import json
import os
from concurrent.futures import ProcessPoolExecutor
from typing import Any, Callable

# Prevent BLAS thread contention when running parallel trace workers
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import numpy as np

from src.forensics.baselines import (
    BestSingleFeatureBaseline,
    EmpiricalIndexPriorBaseline,
    UniformRandomBaseline,
)
from src.forensics.evaluation import compute_choice_metrics
from src.forensics.features import compute_candidate_relative_features
from src.forensics.io import ALL_TRACE_IDS, CORE_RESULTS_DIR, GPT_TRACE_IDS, SIM_TRACE_IDS
from src.forensics.models import (
    ConditionalLogitModel,
    ConditionalMLPModel,
    ListwiseGBDTModel,
)


def make_index_features(N: int, K: int = 20) -> np.ndarray:
    """19 one-hot indicators for candidate index 1..K-1 (index 0 = reference)."""
    eye = np.eye(K, dtype=np.float64)[:, 1:]
    return np.tile(eye[None, :, :], (N, 1, 1))


def make_causal_history_features(X_raw: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Strictly causal history features for step t using ONLY past chosen patches 0..t-1.

    Uses within-step standardized content features so distance scales are invariant.
    Features (4 dims):
    0: L2 distance to immediately preceding chosen patch x_{t-1} (0 at t=0)
    1: min L2 distance to all prior chosen patches x_{0..t-1} (novelty proxy)
    2: mean L2 distance to all prior chosen patches x_{0..t-1}
    3: cosine similarity to running mean of prior chosen patches (anchor-seeking proxy)
    """
    N, K, D = X_raw.shape
    Xz = compute_candidate_relative_features(X_raw, mode="zscore")
    H = np.zeros((N, K, 4), dtype=np.float64)
    chosen_vecs: list[np.ndarray] = []

    for t in range(N):
        if t > 0:
            prev_mat = np.stack(chosen_vecs, axis=0)
            cand = Xz[t]
            d_last = np.linalg.norm(cand - prev_mat[-1][None, :], axis=1) / np.sqrt(D)
            diffs = cand[:, None, :] - prev_mat[None, :, :]
            dists = np.linalg.norm(diffs, axis=2) / np.sqrt(D)
            d_min = np.min(dists, axis=1)
            d_mean = np.mean(dists, axis=1)
            run_mean = np.mean(prev_mat, axis=0)
            rm_norm = float(np.linalg.norm(run_mean))
            c_norms = np.linalg.norm(cand, axis=1)
            cos_sim = (cand @ run_mean) / np.maximum(c_norms * rm_norm, 1e-8)
            H[t, :, 0] = d_last
            H[t, :, 1] = d_min
            H[t, :, 2] = d_mean
            H[t, :, 3] = cos_sim
        chosen_vecs.append(Xz[t, y[t]].copy())
    return H


def evaluate_oof_folds(
    X: np.ndarray,
    y: np.ndarray,
    folds: list[dict[str, Any]],
    model_factory: Callable[[], Any],
) -> tuple[np.ndarray, dict[str, Any], list[dict[str, Any]]]:
    """Run strict out-of-fold evaluation on full-20 folds."""
    N, K, _ = X.shape
    oof_probs = np.full((N, K), np.nan, dtype=np.float64)
    covered = np.zeros(N, dtype=bool)
    fold_meta = []

    for f in folds:
        tr = np.array(f["train_steps"], dtype=np.int64)
        te = np.array(f["test_steps"], dtype=np.int64)
        if len(tr) < 10 or len(te) == 0:
            continue
        model = model_factory()
        model.fit(X[tr], y[tr])
        probs = model.predict_proba(X[te])
        oof_probs[te] = probs
        covered[te] = True
        meta: dict[str, Any] = {
            "n_train": int(len(tr)),
            "n_test": int(len(te)),
            "fold_top1": float(np.mean(np.argmax(probs, axis=1) == y[te])),
            "fold_log_loss": float(
                -np.mean(np.log(np.clip(probs[np.arange(len(te)), y[te]], 1e-15, 1.0)))
            ),
        }
        if hasattr(model, "best_alpha_") and model.best_alpha_ is not None:
            meta["best_alpha"] = float(model.best_alpha_)
        if hasattr(model, "kept_idx_") and model.kept_idx_ is not None:
            meta["n_features_kept"] = int(len(model.kept_idx_))
        if hasattr(model, "best_feature_name_") and model.best_feature_name_:
            meta["best_feature"] = model.best_feature_name_
            meta["best_slope"] = float(model.best_slope_)
        if hasattr(model, "best_cfg_") and model.best_cfg_:
            meta["best_cfg"] = model.best_cfg_
        fold_meta.append(meta)

    metrics = compute_choice_metrics(oof_probs[covered], y[covered])
    metrics["covered_decisions"] = int(np.sum(covered))
    return oof_probs, metrics, fold_meta


def evaluate_spatial_luce_iia(
    X: np.ndarray,
    y: np.ndarray,
    sq_folds: list[dict[str, Any]],
    model_factory: Callable[[], Any],
) -> tuple[np.ndarray, dict[str, Any]]:
    """Evaluate strictly pixel-disjoint Luce-IIA 4-quadrant spatial CV.

    Trains on (tr_steps, tr_mask = C_t cap R_{-q}) so ZERO pixels from R_q ever enter training.
    Evaluates BOTH:
    - subpool_iia: test steps with y_t in R_q and |C_t cap R_q| >= 2 on masked subpool C_t cap R_q
    - full20: test steps with y_t in R_q across all 20 candidates C_t
    """
    N, K, _ = X.shape
    oof_full20 = np.full((N, K), np.nan, dtype=np.float64)
    cov_full20 = np.zeros(N, dtype=bool)

    sub_probs_list = []
    sub_y_list = []
    sub_mask_list = []
    fold_details = []

    for f in sq_folds:
        tr = np.array(f["train_steps"], dtype=np.int64)
        te_full = np.array(f["test_steps_full20"], dtype=np.int64)
        te_sub = np.array(f["test_steps_subpool"], dtype=np.int64)
        if len(tr) < 10 or len(te_full) == 0:
            continue
        tr_mask = np.array(f["train_candidate_masks"], dtype=bool)
        model = model_factory()
        model.fit(X[tr], y[tr], mask=tr_mask)

        p_full = model.predict_proba(X[te_full])
        oof_full20[te_full] = p_full
        cov_full20[te_full] = True

        sub_meta = {}
        if len(te_sub) > 0:
            te_mask = np.array(f["test_candidate_masks_subpool"], dtype=bool)
            p_sub = model.predict_proba(X[te_sub], mask=te_mask)
            sub_probs_list.append(p_sub)
            sub_y_list.append(y[te_sub])
            sub_mask_list.append(te_mask)
            sub_meta = compute_choice_metrics(p_sub, y[te_sub], mask=te_mask, n_bootstrap=0)

        fold_details.append(
            {
                "fold": int(f["fold"]),
                "n_train": int(len(tr)),
                "n_test_full20": int(len(te_full)),
                "n_test_subpool": int(len(te_sub)),
                "verified_zero_px_overlap": bool(f["verified_zero_pixel_overlap_all_train_cands_vs_Rq"]),
                "full20_top1": float(np.mean(np.argmax(p_full, axis=1) == y[te_full])),
                "subpool_top1": sub_meta.get("top1", float("nan")),
                "subpool_ll": sub_meta.get("log_loss", float("nan")),
            }
        )

    full20_metrics = compute_choice_metrics(oof_full20[cov_full20], y[cov_full20])
    if sub_probs_list:
        sub_probs_all = np.concatenate(sub_probs_list, axis=0)
        sub_y_all = np.concatenate(sub_y_list, axis=0)
        sub_mask_all = np.concatenate(sub_mask_list, axis=0)
        subpool_metrics = compute_choice_metrics(sub_probs_all, sub_y_all, mask=sub_mask_all)
    else:
        subpool_metrics = {"n_decisions": 0, "top1": float("nan"), "log_loss": float("nan")}

    return oof_full20, {
        "full20": full20_metrics,
        "subpool_iia": subpool_metrics,
        "fold_details": fold_details,
    }


def evaluate_logo(
    X_by_trace: dict[str, np.ndarray],
    y_by_trace: dict[str, np.ndarray],
    logo_folds: list[dict[str, Any]],
    model_factory: Callable[[], Any],
) -> dict[str, Any]:
    """Evaluate Leave-One-GPT-Trace-Out across gpt_0, gpt_1, gpt_2."""
    per_trace: dict[str, Any] = {}
    all_probs = []
    all_y = []
    for fold in logo_folds:
        tr_tids = fold["train_traces"]
        te_tid = fold["test_trace"]
        X_tr = np.concatenate([X_by_trace[t] for t in tr_tids], axis=0)
        y_tr = np.concatenate([y_by_trace[t] for t in tr_tids], axis=0)
        X_te = X_by_trace[te_tid]
        y_te = y_by_trace[te_tid]

        model = model_factory()
        model.fit(X_tr, y_tr)
        probs = model.predict_proba(X_te)
        m = compute_choice_metrics(probs, y_te)
        if hasattr(model, "best_alpha_") and model.best_alpha_ is not None:
            m["best_alpha"] = float(model.best_alpha_)
        if hasattr(model, "best_feature_name_") and model.best_feature_name_:
            m["best_feature"] = model.best_feature_name_
            m["best_slope"] = float(model.best_slope_)
        per_trace[te_tid] = m
        all_probs.append(probs)
        all_y.append(y_te)

    pooled_probs = np.concatenate(all_probs, axis=0)
    pooled_y = np.concatenate(all_y, axis=0)
    return {
        "pooled_300": compute_choice_metrics(pooled_probs, pooled_y),
        "per_trace": per_trace,
        "probs_by_trace": {
            fold["test_trace"]: all_probs[i] for i, fold in enumerate(logo_folds)
        },
    }


def _eval_one_trace_job(args: tuple[str, np.ndarray, np.ndarray, dict[str, Any], str, dict[str, Any]]) -> tuple[str, np.ndarray, dict[str, Any], dict[str, Any], np.ndarray, dict[str, Any]]:
    """Worker-safe per-trace evaluation across 5-fold blocked, chrono 70/30, and Luce-IIA spatial."""
    tid, X, y, trace_splits, model_type, model_kwargs = args

    def factory():
        if model_type == "uniform":
            return UniformRandomBaseline()
        elif model_type == "index_prior":
            return EmpiricalIndexPriorBaseline()
        elif model_type == "best_single":
            return BestSingleFeatureBaseline(**model_kwargs)
        elif model_type == "cond_logit":
            return ConditionalLogitModel(**model_kwargs)
        elif model_type == "gbdt":
            return ListwiseGBDTModel(**model_kwargs)
        elif model_type == "mlp":
            return ConditionalMLPModel(**model_kwargs)
        raise ValueError(model_type)

    probs_5f, m_5f, fmeta = evaluate_oof_folds(X, y, trace_splits["blocked_5fold"], factory)
    m_5f["fold_details"] = fmeta
    _, m_ch, cmeta = evaluate_oof_folds(X, y, [trace_splits["chrono_70_30"]], factory)
    m_ch["fold_details"] = cmeta
    probs_sp, m_sp = evaluate_spatial_luce_iia(X, y, trace_splits["spatial_luce_iia"], factory)
    return tid, probs_5f, m_5f, m_ch, probs_sp, m_sp


def _run_suite_parallel(
    specs: list[tuple[str, str, str, dict[str, Any]]],
    reps: dict[str, dict[str, np.ndarray]],
    y_by_trace: dict[str, np.ndarray],
    splits: dict[str, Any],
    executor: ProcessPoolExecutor,
    save_oof_keys: set[str] | None = None,
    save_spatial_keys: set[str] | None = None,
    oof_prefix: str = "",
) -> tuple[dict[str, Any], dict[str, np.ndarray]]:
    out: dict[str, Any] = {
        "logo_gpt": {},
        "per_trace_blocked_5fold": {},
        "per_trace_chrono_70_30": {},
        "per_trace_spatial_luce_iia": {},
    }
    oof_local: dict[str, np.ndarray] = {}

    for mname, rkey, mtype, mkwargs in specs:
        def factory(mt=mtype, kw=mkwargs):
            if mt == "uniform":
                return UniformRandomBaseline()
            elif mt == "index_prior":
                return EmpiricalIndexPriorBaseline()
            elif mt == "best_single":
                return BestSingleFeatureBaseline(**kw)
            elif mt == "cond_logit":
                return ConditionalLogitModel(**kw)
            elif mt == "gbdt":
                return ListwiseGBDTModel(**kw)
            elif mt == "mlp":
                return ConditionalMLPModel(**kw)
            raise ValueError(mt)

        logo_res = evaluate_logo(reps[rkey], y_by_trace, splits["logo_gpt"], factory)
        out["logo_gpt"][mname] = {
            "pooled_300": logo_res["pooled_300"],
            "per_trace": logo_res["per_trace"],
        }
        out["per_trace_blocked_5fold"][mname] = {}
        out["per_trace_chrono_70_30"][mname] = {}
        out["per_trace_spatial_luce_iia"][mname] = {}

        jobs = [
            (
                tid,
                reps[rkey][tid],
                y_by_trace[tid],
                {
                    "blocked_5fold": splits["per_trace_blocked_5fold"][tid],
                    "chrono_70_30": splits["per_trace_chrono_70_30"][tid],
                    "spatial_luce_iia": splits["per_trace_spatial_luce_iia_4fold"][tid],
                },
                mtype,
                mkwargs,
            )
            for tid in ALL_TRACE_IDS
        ]
        for tid, probs_5f, m_5f, m_ch, probs_sp, m_sp in executor.map(_eval_one_trace_job, jobs):
            out["per_trace_blocked_5fold"][mname][tid] = m_5f
            out["per_trace_chrono_70_30"][mname][tid] = m_ch
            out["per_trace_spatial_luce_iia"][mname][tid] = m_sp
            if save_oof_keys is None or mname in save_oof_keys:
                oof_local[f"{tid}_{oof_prefix}{mname}_5f"] = probs_5f
            if save_spatial_keys and mname in save_spatial_keys and tid in GPT_TRACE_IDS:
                oof_local[f"{tid}_{oof_prefix}{mname}_spatial_full20"] = probs_sp
        print(f"  [done] {mname}", flush=True)

    return out, oof_local


def main() -> None:
    feat_npz = np.load(CORE_RESULTS_DIR / "features_cache.npz", allow_pickle=True)
    reg_npz = np.load(CORE_RESULTS_DIR / "patch_registration.npz")
    splits = json.loads((CORE_RESULTS_DIR / "splits.json").read_text())

    raw_names = [str(x) for x in feat_npz["feature_names"]]
    ppn_names = [str(x) for x in feat_npz["scale_invariant_feature_names"]]
    saliency_names = [str(x) for x in feat_npz["simple_saliency_features"]]
    saliency_idx = [raw_names.index(f) for f in saliency_names]

    # Build canonical feature representations per trace (ZERO global VIF/label leakage!)
    reps: dict[str, dict[str, np.ndarray]] = {
        "raw_full": {},
        "ppn_full": {},
        "raw_plus_ppn": {},
        "simple_saliency": {},
        "rel_zscore": {},
        "rel_rank": {},
        "rel_outlier": {},
        "index_only": {},
        "raw_plus_index": {},
        "ppn_plus_index": {},
        "raw_plus_ppn_plus_index": {},
        "raw_plus_history": {},
        "raw_plus_ppn_plus_history": {},
        "position_only_audit": {},
    }
    y_by_trace: dict[str, np.ndarray] = {}

    for tid in ALL_TRACE_IDS:
        Xr = feat_npz[f"{tid}_X_raw"]
        Xp = feat_npz[f"{tid}_X_ppn"]
        y = feat_npz[f"{tid}_y"].astype(np.int64)
        y_by_trace[tid] = y
        N, K, _ = Xr.shape

        X_sal = Xr[:, :, saliency_idx]
        X_idx = make_index_features(N, K)
        X_hist = make_causal_history_features(Xr, y)
        coords = reg_npz[f"{tid}_coords_rc"].astype(np.float64) / 256.0

        reps["raw_full"][tid] = Xr
        reps["ppn_full"][tid] = Xp
        reps["raw_plus_ppn"][tid] = np.concatenate([Xr, Xp], axis=2)
        reps["simple_saliency"][tid] = X_sal
        reps["rel_zscore"][tid] = compute_candidate_relative_features(Xr, "zscore")
        reps["rel_rank"][tid] = compute_candidate_relative_features(Xr, "rank")
        reps["rel_outlier"][tid] = compute_candidate_relative_features(Xr, "outlier")
        reps["index_only"][tid] = X_idx
        reps["raw_plus_index"][tid] = np.concatenate([Xr, X_idx], axis=2)
        reps["ppn_plus_index"][tid] = np.concatenate([Xp, X_idx], axis=2)
        reps["raw_plus_ppn_plus_index"][tid] = np.concatenate([Xr, Xp, X_idx], axis=2)
        reps["raw_plus_history"][tid] = np.concatenate([Xr, X_hist], axis=2)
        reps["raw_plus_ppn_plus_history"][tid] = np.concatenate([Xr, Xp, X_hist], axis=2)
        reps["position_only_audit"][tid] = coords

    oof_store: dict[str, np.ndarray] = {}
    n_workers = min(10, os.cpu_count() or 4)
    print(f"Running Phase 2 master suite with {n_workers} parallel workers...", flush=True)

    with ProcessPoolExecutor(max_workers=n_workers) as executor:
        # 1. BASELINES
        print("1/6 Running baselines...", flush=True)
        baseline_specs = [
            ("uniform_random", "raw_full", "uniform", {}),
            ("empirical_index_prior", "raw_full", "index_prior", {}),
            ("best_single_feature_raw", "raw_full", "best_single", {"feature_names": raw_names}),
            ("best_single_feature_ppn", "ppn_full", "best_single", {"feature_names": ppn_names}),
        ]
        baselines_out, oof_b = _run_suite_parallel(
            baseline_specs,
            reps,
            y_by_trace,
            splits,
            executor,
            save_oof_keys={"empirical_index_prior", "best_single_feature_raw", "best_single_feature_ppn"},
            oof_prefix="baseline_",
        )
        oof_store.update(oof_b)
        (CORE_RESULTS_DIR / "baselines_results.json").write_text(json.dumps(baselines_out, indent=2))

        # 2. CORE INTERPRETABLE CONDITIONAL LOGIT
        print("2/6 Running core conditional logit models (L2, L1, ElasticNet, in-fold VIF pruned)...", flush=True)
        core_specs = [
            ("cond_logit_l2_raw_full", "raw_full", "cond_logit", {"penalty": "l2"}),
            ("cond_logit_l1_raw_full", "raw_full", "cond_logit", {"penalty": "l1"}),
            ("cond_logit_enet_raw_full", "raw_full", "cond_logit", {"penalty": "elasticnet", "l1_ratio": 0.5}),
            (
                "cond_logit_l2_raw_pruned_infold",
                "raw_full",
                "cond_logit",
                {"penalty": "l2", "prune_vif_in_fold": True, "feature_names": raw_names},
            ),
            ("cond_logit_l2_ppn_full", "ppn_full", "cond_logit", {"penalty": "l2"}),
            ("cond_logit_l2_raw_plus_ppn", "raw_plus_ppn", "cond_logit", {"penalty": "l2"}),
            ("cond_logit_enet_raw_plus_ppn", "raw_plus_ppn", "cond_logit", {"penalty": "elasticnet", "l1_ratio": 0.5}),
        ]
        core_out, oof_c = _run_suite_parallel(
            core_specs,
            reps,
            y_by_trace,
            splits,
            executor,
            save_oof_keys=None,
            save_spatial_keys={"cond_logit_l2_raw_full", "cond_logit_l2_ppn_full", "cond_logit_l2_raw_plus_ppn"},
        )
        oof_store.update(oof_c)
        (CORE_RESULTS_DIR / "core_models_results.json").write_text(json.dumps(core_out, indent=2))

        # 3. STRUCTURED ABLATIONS
        print("3/6 Running structured ablations...", flush=True)
        ablation_specs = [
            ("raw_full", "raw_full", "cond_logit", {"penalty": "l2"}),
            (
                "raw_pruned_infold",
                "raw_full",
                "cond_logit",
                {"penalty": "l2", "prune_vif_in_fold": True, "feature_names": raw_names},
            ),
            ("ppn_full", "ppn_full", "cond_logit", {"penalty": "l2"}),
            ("raw_plus_ppn", "raw_plus_ppn", "cond_logit", {"penalty": "l2"}),
            ("simple_saliency", "simple_saliency", "cond_logit", {"penalty": "l2"}),
            ("rel_zscore", "rel_zscore", "cond_logit", {"penalty": "l2"}),
            ("rel_rank", "rel_rank", "cond_logit", {"penalty": "l2"}),
            ("rel_outlier", "rel_outlier", "cond_logit", {"penalty": "l2"}),
            ("index_only", "index_only", "cond_logit", {"penalty": "l2", "standardize": False}),
            ("raw_plus_index", "raw_plus_index", "cond_logit", {"penalty": "l2"}),
            ("ppn_plus_index", "ppn_plus_index", "cond_logit", {"penalty": "l2"}),
            ("raw_plus_ppn_plus_index", "raw_plus_ppn_plus_index", "cond_logit", {"penalty": "l2"}),
            ("raw_plus_history", "raw_plus_history", "cond_logit", {"penalty": "l2"}),
            ("raw_plus_ppn_plus_history", "raw_plus_ppn_plus_history", "cond_logit", {"penalty": "l2"}),
            ("position_only_audit", "position_only_audit", "cond_logit", {"penalty": "l2"}),
        ]
        ablations_out, oof_a = _run_suite_parallel(
            ablation_specs,
            reps,
            y_by_trace,
            splits,
            executor,
            save_oof_keys={
                "index_only",
                "raw_plus_index",
                "raw_plus_ppn_plus_index",
                "simple_saliency",
                "rel_zscore",
                "rel_rank",
                "raw_plus_history",
            },
            oof_prefix="ablation_",
        )
        oof_store.update(oof_a)
        (CORE_RESULTS_DIR / "ablations_results.json").write_text(json.dumps(ablations_out, indent=2))

        # 4. NONLINEAR BENCHMARKS
        print("4/6 Running nonlinear benchmarks (Listwise GBDT + Conditional MLP)...", flush=True)
        nl_specs = [
            ("gbdt_listwise_raw_full", "raw_full", "gbdt", {"seed": 42}),
            ("gbdt_listwise_ppn_full", "ppn_full", "gbdt", {"seed": 42}),
            ("gbdt_listwise_raw_plus_ppn", "raw_plus_ppn", "gbdt", {"seed": 42}),
            (
                "mlp_cond_raw_pruned_infold",
                "raw_full",
                "mlp",
                {"hidden_dim": 16, "seed": 42, "prune_vif_in_fold": True, "feature_names": raw_names},
            ),
            ("mlp_cond_raw_full", "raw_full", "mlp", {"hidden_dim": 16, "seed": 42}),
            ("mlp_cond_raw_plus_ppn", "raw_plus_ppn", "mlp", {"hidden_dim": 16, "seed": 42}),
        ]
        nl_out, oof_n = _run_suite_parallel(
            nl_specs,
            reps,
            y_by_trace,
            splits,
            executor,
            save_oof_keys=None,
        )
        oof_store.update(oof_n)
        (CORE_RESULTS_DIR / "nonlinear_results.json").write_text(json.dumps(nl_out, indent=2))

    # =========================================================================
    # 5. CANDIDATE-ORDER PERMUTATION CONTROLS
    # =========================================================================
    print("5/6 Running candidate-order permutation controls...", flush=True)
    perm_out: dict[str, Any] = {}
    rng = np.random.default_rng(12345)
    n_perm = 200

    for tid in GPT_TRACE_IDS:
        folds = splits["per_trace_blocked_5fold"][tid]
        y = y_by_trace[tid]
        X_content = reps["raw_plus_ppn"][tid]
        X_idx = reps["index_only"][tid]
        X_both = reps["raw_plus_ppn_plus_index"][tid]
        N, K, _ = X_content.shape

        c_models, i_models, b_models = [], [], []
        orig_c_probs = np.zeros((N, K))
        orig_i_probs = np.zeros((N, K))
        orig_b_probs = np.zeros((N, K))

        for f in folds:
            tr = np.array(f["train_steps"], dtype=np.int64)
            te = np.array(f["test_steps"], dtype=np.int64)
            mc = ConditionalLogitModel(penalty="l2").fit(X_content[tr], y[tr])
            mi = ConditionalLogitModel(penalty="l2", standardize=False).fit(X_idx[tr], y[tr])
            mb = ConditionalLogitModel(penalty="l2").fit(X_both[tr], y[tr])
            c_models.append((te, mc))
            i_models.append((te, mi))
            b_models.append((te, mb))
            orig_c_probs[te] = mc.predict_proba(X_content[te])
            orig_i_probs[te] = mi.predict_proba(X_idx[te])
            orig_b_probs[te] = mb.predict_proba(X_both[te])

        orig_c_m = compute_choice_metrics(orig_c_probs, y, n_bootstrap=0)
        orig_i_m = compute_choice_metrics(orig_i_probs, y, n_bootstrap=0)
        orig_b_m = compute_choice_metrics(orig_b_probs, y, n_bootstrap=0)

        c_equiv_max_diff = 0.0
        i_perm_top1, i_perm_ll = [], []
        b_perm_top1, b_perm_ll = [], []

        for _ in range(n_perm):
            perms = np.array([rng.permutation(K) for _ in range(N)])
            inv_y = np.array([int(np.where(perms[t] == y[t])[0][0]) for t in range(N)])

            Xp_content = np.array([X_content[t, perms[t]] for t in range(N)])
            Xp_both = np.concatenate([Xp_content, X_idx], axis=2)

            p_c = np.zeros((N, K))
            p_i = np.zeros((N, K))
            p_b = np.zeros((N, K))
            for (te, mc), (_, mi), (_, mb) in zip(c_models, i_models, b_models):
                p_c[te] = mc.predict_proba(Xp_content[te])
                p_i[te] = mi.predict_proba(X_idx[te])
                p_b[te] = mb.predict_proba(Xp_both[te])

            mc_p = compute_choice_metrics(p_c, inv_y, n_bootstrap=0)
            mi_p = compute_choice_metrics(p_i, inv_y, n_bootstrap=0)
            mb_p = compute_choice_metrics(p_b, inv_y, n_bootstrap=0)

            c_equiv_max_diff = max(c_equiv_max_diff, abs(mc_p["log_loss"] - orig_c_m["log_loss"]))
            i_perm_top1.append(mi_p["top1"])
            i_perm_ll.append(mi_p["log_loss"])
            b_perm_top1.append(mb_p["top1"])
            b_perm_ll.append(mb_p["log_loss"])

        perm_out[tid] = {
            "n_permutations": n_perm,
            "content_only_orig": {"top1": orig_c_m["top1"], "log_loss": orig_c_m["log_loss"]},
            "content_only_equivariance_max_ll_diff": float(c_equiv_max_diff),
            "index_only_orig": {"top1": orig_i_m["top1"], "log_loss": orig_i_m["log_loss"]},
            "index_only_permuted": {
                "top1_mean": float(np.mean(i_perm_top1)),
                "top1_std": float(np.std(i_perm_top1)),
                "log_loss_mean": float(np.mean(i_perm_ll)),
                "log_loss_std": float(np.std(i_perm_ll)),
                "p_val_orig_ll_better": float(np.mean(np.array(i_perm_ll) <= orig_i_m["log_loss"])),
            },
            "content_plus_index_orig": {"top1": orig_b_m["top1"], "log_loss": orig_b_m["log_loss"]},
            "content_plus_index_permuted": {
                "top1_mean": float(np.mean(b_perm_top1)),
                "top1_std": float(np.std(b_perm_top1)),
                "log_loss_mean": float(np.mean(b_perm_ll)),
                "log_loss_std": float(np.std(b_perm_ll)),
                "delta_ll_when_index_broken": float(np.mean(b_perm_ll) - orig_b_m["log_loss"]),
                "p_val_orig_ll_better": float(np.mean(np.array(b_perm_ll) <= orig_b_m["log_loss"])),
            },
        }

    (CORE_RESULTS_DIR / "permutation_controls.json").write_text(json.dumps(perm_out, indent=2))

    # =========================================================================
    # 6. 10x10 CROSS-TRACE TRANSFER MATRIX & LEARNED WEIGHTS
    # =========================================================================
    print("Computing 10x10 cross-trace transfer matrix and learned reward weights...")
    transfer_out: dict[str, Any] = {"trace_ids": list(ALL_TRACE_IDS), "by_representation": {}}
    weights_out: dict[str, Any] = {
        "raw_feature_names": raw_names,
        "ppn_feature_names": ppn_names,
        "by_trace": {},
    }

    for rkey in ("raw_full", "ppn_full", "raw_plus_ppn"):
        n_t = len(ALL_TRACE_IDS)
        top1_mat = np.zeros((n_t, n_t), dtype=np.float64)
        top3_mat = np.zeros((n_t, n_t), dtype=np.float64)
        mrr_mat = np.zeros((n_t, n_t), dtype=np.float64)
        ll_mat = np.zeros((n_t, n_t), dtype=np.float64)
        betas = []

        fitted_models = {}
        for i, src in enumerate(ALL_TRACE_IDS):
            m = ConditionalLogitModel(penalty="l2").fit(reps[rkey][src], y_by_trace[src])
            fitted_models[src] = m
            betas.append(m.beta_.copy())

            for j, tgt in enumerate(ALL_TRACE_IDS):
                if i == j:
                    probs = oof_store[f"{src}_cond_logit_l2_{rkey}_5f"]
                else:
                    probs = m.predict_proba(reps[rkey][tgt])
                met = compute_choice_metrics(probs, y_by_trace[tgt], n_bootstrap=0)
                top1_mat[i, j] = met["top1"]
                top3_mat[i, j] = met["top3"]
                mrr_mat[i, j] = met["mrr"]
                ll_mat[i, j] = met["log_loss"]

        B = np.stack(betas, axis=0)
        Bn = B / np.maximum(np.linalg.norm(B, axis=1, keepdims=True), 1e-12)
        cos_mat = Bn @ Bn.T

        transfer_out["by_representation"][rkey] = {
            "top1_matrix": top1_mat.tolist(),
            "top3_matrix": top3_mat.tolist(),
            "mrr_matrix": mrr_mat.tolist(),
            "log_loss_matrix": ll_mat.tolist(),
            "beta_cosine_similarity_matrix": cos_mat.tolist(),
        }

        fnames = (
            raw_names
            if rkey == "raw_full"
            else (
                ppn_names
                if rkey == "ppn_full"
                else ([f"raw:{f}" for f in raw_names] + [f"ppn:{f}" for f in ppn_names])
            )
        )
        for i, tid in enumerate(ALL_TRACE_IDS):
            entry = weights_out["by_trace"].setdefault(tid, {})
            b = betas[i]
            order = np.argsort(-np.abs(b))
            entry[rkey] = {
                "best_alpha": float(fitted_models[tid].best_alpha_),
                "l2_norm": float(np.linalg.norm(b)),
                "weights": {fnames[k]: float(b[k]) for k in range(len(fnames))},
                "top_10_by_abs_weight": [
                    {"feature": fnames[k], "weight": float(b[k])} for k in order[:10]
                ],
            }

    # Sparse L1 weights for GPT traces
    comb_names = [f"raw:{f}" for f in raw_names] + [f"ppn:{f}" for f in ppn_names]
    for tid in GPT_TRACE_IDS:
        m_l1 = ConditionalLogitModel(penalty="l1").fit(reps["raw_plus_ppn"][tid], y_by_trace[tid])
        b = m_l1.beta_
        nz = np.where(np.abs(b) > 1e-4)[0]
        order = nz[np.argsort(-np.abs(b[nz]))]
        weights_out["by_trace"][tid]["l1_raw_plus_ppn"] = {
            "best_alpha": float(m_l1.best_alpha_),
            "n_nonzero": int(len(nz)),
            "nonzero_weights": [
                {"feature": comb_names[k], "weight": float(b[k])} for k in order
            ],
        }

    (CORE_RESULTS_DIR / "transfer_matrix.json").write_text(json.dumps(transfer_out, indent=2))
    (CORE_RESULTS_DIR / "learned_weights.json").write_text(json.dumps(weights_out, indent=2))
    np.savez_compressed(CORE_RESULTS_DIR / "oof_predictions.npz", **oof_store)

    # Print crisp executive summary table!
    print("\n=== SUMMARY: GPT TRACES (LOGO | 5F-BLOCKED OOF | SPATIAL LUCE-IIA FULL20 & SUBPOOL) ===")
    header = (
        f"{'Model / Ablation':30s} | {'LOGO Top1/LL':13s} | "
        f"{'gpt_0 5F (Sp20/Sub)':22s} | {'gpt_1 5F (Sp20/Sub)':22s} | {'gpt_2 5F (Sp20/Sub)':22s}"
    )
    print(header)
    print("-" * len(header))
    for label, src, key in [
        ("Uniform Random", baselines_out, "uniform_random"),
        ("Empirical Index Prior", baselines_out, "empirical_index_prior"),
        ("Best Single Feature (Raw)", baselines_out, "best_single_feature_raw"),
        ("Best Single Feature (PPN)", baselines_out, "best_single_feature_ppn"),
        ("CondLogit L2 Raw Full", core_out, "cond_logit_l2_raw_full"),
        ("CondLogit L1 Raw Full", core_out, "cond_logit_l1_raw_full"),
        ("CondLogit ENet Raw Full", core_out, "cond_logit_enet_raw_full"),
        ("CondLogit L2 Pruned(InFold)", core_out, "cond_logit_l2_raw_pruned_infold"),
        ("CondLogit L2 PPN Full", core_out, "cond_logit_l2_ppn_full"),
        ("CondLogit L2 Raw+PPN", core_out, "cond_logit_l2_raw_plus_ppn"),
        ("CondLogit ENet Raw+PPN", core_out, "cond_logit_enet_raw_plus_ppn"),
        ("Abl: Simple Saliency", ablations_out, "simple_saliency"),
        ("Abl: Rel Z-score", ablations_out, "rel_zscore"),
        ("Abl: Rel Rank", ablations_out, "rel_rank"),
        ("Abl: Rel Outlier", ablations_out, "rel_outlier"),
        ("Abl: Index Only", ablations_out, "index_only"),
        ("Abl: Raw + Index", ablations_out, "raw_plus_index"),
        ("Abl: Raw+PPN + Index", ablations_out, "raw_plus_ppn_plus_index"),
        ("Abl: Raw+PPN + History", ablations_out, "raw_plus_ppn_plus_history"),
        ("Audit: Position Only", ablations_out, "position_only_audit"),
        ("GBDT Listwise Raw Full", nl_out, "gbdt_listwise_raw_full"),
        ("GBDT Listwise PPN Full", nl_out, "gbdt_listwise_ppn_full"),
        ("GBDT Listwise Raw+PPN", nl_out, "gbdt_listwise_raw_plus_ppn"),
        ("MLP Cond Pruned(InFold)", nl_out, "mlp_cond_raw_pruned_infold"),
        ("MLP Cond Raw Full", nl_out, "mlp_cond_raw_full"),
        ("MLP Cond Raw+PPN", nl_out, "mlp_cond_raw_plus_ppn"),
    ]:
        lg = src["logo_gpt"][key]["pooled_300"]
        cells = []
        for tid in GPT_TRACE_IDS:
            m5 = src["per_trace_blocked_5fold"][key][tid]
            ms = src["per_trace_spatial_luce_iia"][key][tid]
            s20 = ms["full20"]["top1"] * 100
            ssub = ms["subpool_iia"]["top1"] * 100
            cells.append(f"{m5['top1']*100:4.1f}%/{m5['log_loss']:.2f} ({s20:4.1f}/{ssub:4.1f})")
        print(
            f"{label:30s} | {lg['top1']*100:4.1f}% / {lg['log_loss']:.2f} | "
            + " | ".join(cells)
        )

    print("\n=== SUMMARY: SIMULATED TRACES (5-FOLD BLOCKED OOF Top-1 / Log-Loss | Sp20) ===")
    for tid in SIM_TRACE_IDS:
        r_raw = core_out["per_trace_blocked_5fold"]["cond_logit_l2_raw_full"][tid]
        r_ppn = core_out["per_trace_blocked_5fold"]["cond_logit_l2_ppn_full"][tid]
        r_comb = core_out["per_trace_blocked_5fold"]["cond_logit_l2_raw_plus_ppn"][tid]
        r_gbdt = nl_out["per_trace_blocked_5fold"]["gbdt_listwise_raw_plus_ppn"][tid]
        r_sp = core_out["per_trace_spatial_luce_iia"]["cond_logit_l2_raw_plus_ppn"][tid]["full20"]
        print(
            f"  {tid}: Raw={r_raw['top1']*100:5.1f}%/{r_raw['log_loss']:.2f} | "
            f"PPN={r_ppn['top1']*100:5.1f}%/{r_ppn['log_loss']:.2f} | "
            f"Raw+PPN={r_comb['top1']*100:5.1f}%/{r_comb['log_loss']:.2f} (Sp20={r_sp['top1']*100:4.1f}%) | "
            f"GBDT={r_gbdt['top1']*100:5.1f}%/{r_gbdt['log_loss']:.2f}"
        )


if __name__ == "__main__":
    main()
