"""
Master End-to-End Scientific Discovery Runner (Directions A, B, C, D + Synthetic Controls).

Author: Ayush Kumar Pandey
Affiliation: Department of Physics, Indian Institute of Technology Roorkee, India

Usage:
    .venv/bin/python -m src.discovery.run_discovery
"""

from __future__ import annotations

import json
import os
import pickle
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple
import numpy as np
from igor2 import binarywave

from src.discovery.identifiability import (
    compute_coordinate_identifiability_bounds,
    compute_eigenvector_boundary_witnesses,
    compute_fisher_spectrum,
    evaluate_choice_predictions,
    fit_conditional_logit,
    predict_proba,
    quantify_predictive_invariance,
    solve_polyhedral_rationalizability,
)
from src.discovery.preference_consistency import (
    analyze_revealed_preference_graph,
    assign_exact_patch_ids,
    assign_spatial_cluster_ids,
    calibrate_cycles_against_luce_null,
    compare_decision_laws_within_trace,
    compute_contextual_montage_features,
    evaluate_buffered_spatial_quadrant_cv,
    test_cross_trace_reward_homogeneity,
    test_identical_candidate_set_agreement,
)
from src.discovery.display_vs_science import (
    audit_display_layout_hypotheses,
    audit_multichannel_pfm_oracle,
    extract_partitioned_feature_blocks,
    extract_single_patch_saliency_and_morphology,
    partition_display_saliency_morphology_deviance,
)
from src.discovery.active_query import (
    design_optimal_afm_montage_query,
    rank_prospective_candidate_sets,
    run_sequential_active_learning_benchmark,
)


ROOT_DIR = Path(__file__).resolve().parents[2]
RAW_DIR = ROOT_DIR / "data" / "raw"
CORE_DIR = ROOT_DIR / "results" / "core"
OUT_DIR = ROOT_DIR / "results" / "discovery"


def _to_jsonable(obj: Any) -> Any:
    """Recursively convert numpy types/arrays into clean JSON-serializable Python objects."""
    if isinstance(obj, dict):
        return {str(k): _to_jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_to_jsonable(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
        val = float(obj)
        if np.isnan(val) or np.isinf(val):
            return None
        return val
    if isinstance(obj, (np.bool_,)):
        return bool(obj)
    return obj


def load_dataset_and_register() -> Tuple[np.ndarray, Dict[str, Dict[str, Any]]]:
    """
    Load `scan_main_0000.ibw` and all `.pkl` decision traces from `data/raw/`,
    and perform exact pixel registration of every candidate patch onto normalized
    `Amplitude2.T` (`max L_inf < 1e-7`).
    """
    ibw_path = RAW_DIR / "scan_main_0000.ibw"
    ibw = binarywave.load(str(ibw_path))
    wdata = np.asarray(ibw["wave"]["wData"], dtype=np.float32)  # (256, 256, 6)

    amp2 = wdata[:, :, 2].T.astype(np.float64)
    amp2_norm = (amp2 - np.min(amp2)) / (np.max(amp2) - np.min(amp2))

    # Build fast hash index of all 237 x 237 windows of size 20x20 on amp2_norm
    H_img, W_img = amp2_norm.shape
    ps = 20
    corner_index: Dict[Tuple[int, int, int], List[Tuple[int, int]]] = {}
    for r in range(H_img - ps + 1):
        for c in range(W_img - ps + 1):
            key = (
                int(round(amp2_norm[r, c] * 10000)),
                int(round(amp2_norm[r + 10, c + 10] * 10000)),
                int(round(amp2_norm[r + 19, c + 19] * 10000)),
            )
            corner_index.setdefault(key, []).append((r, c))

    trace_files = sorted(RAW_DIR.glob("*.pkl"))
    dataset: Dict[str, Dict[str, Any]] = {}
    patch_coord_cache: Dict[bytes, Tuple[int, int]] = {}

    for fpath in trace_files:
        short_name = (
            fpath.stem.replace("gpt_decision_trace_", "gpt_")
            .replace("simulated_decision_trace_", "sim_")
        )
        with open(fpath, "rb") as f:
            raw_tr = pickle.load(f)

        steps = sorted(raw_tr.keys())
        T = len(steps)
        K = len(raw_tr[steps[0]]["patches"])
        patches = np.empty((T, K, ps, ps), dtype=np.float32)
        y = np.empty(T, dtype=np.int64)
        rec_pos = np.empty((T, 2), dtype=np.int64)
        coords_rc = np.empty((T, K, 2), dtype=np.int64)

        for idx_t, st in enumerate(steps):
            entry = raw_tr[st]
            p_arr = np.asarray(entry["patches"], dtype=np.float32)
            patches[idx_t] = p_arr
            y[idx_t] = int(entry["selected_candidate"])
            rec_pos[idx_t] = [int(entry["position"][0]), int(entry["position"][1])]

            for j in range(K):
                bkey = p_arr[j].tobytes()
                rc_found = patch_coord_cache.get(bkey)
                if rc_found is None:
                    pj = p_arr[j].astype(np.float64)
                    ckey = (
                        int(round(pj[0, 0] * 10000)),
                        int(round(pj[10, 10] * 10000)),
                        int(round(pj[19, 19] * 10000)),
                    )
                    candidates = corner_index.get(ckey, [])
                    best_rc = (-1, -1)
                    best_err = np.inf
                    for (r, c) in candidates:
                        err = float(np.max(np.abs(amp2_norm[r : r + ps, c : c + ps] - pj)))
                        if err < best_err:
                            best_err = err
                            best_rc = (r, c)
                    if best_err > 1e-5:
                        # Exhaustive fallback if rounding boundary straddled
                        diffs = np.lib.stride_tricks.sliding_window_view(amp2_norm, (ps, ps))
                        errs = np.max(np.abs(diffs - pj[None, None, :, :]), axis=(2, 3))
                        flat_min = int(np.argmin(errs))
                        best_rc = (flat_min // errs.shape[1], flat_min % errs.shape[1])
                    rc_found = best_rc
                    patch_coord_cache[bkey] = rc_found
                coords_rc[idx_t, j] = rc_found

            # Verify selected patch position matches (col + 10, row + 10)
            sel_r, sel_c = coords_rc[idx_t, y[idx_t]]
            assert (sel_c + 10 == rec_pos[idx_t, 0]) and (sel_r + 10 == rec_pos[idx_t, 1]), (
                f"Position mismatch in {short_name} step {st}"
            )

        dataset[short_name] = {
            "patches": patches,
            "y": y,
            "recorded_selected_pos_xy": rec_pos,
            "coords_rc": coords_rc,
            "is_gpt": short_name.startswith("gpt_"),
        }

    return wdata, dataset


def run_synthetic_ground_truth_controls(
    reference_Phi_content: np.ndarray,
) -> Dict[str, Any]:
    """
    Validate all 4 discovery modules on known synthetic ground-truth decision traces
    built on real 20-patch AFM candidate feature tensors!
    """
    rng = np.random.default_rng(2026)
    T, K, D_orig = reference_Phi_content.shape
    flat = reference_Phi_content.reshape(-1, D_orig)
    mu = np.mean(flat, axis=0)
    sd = np.where(np.std(flat, axis=0) > 1e-12, np.std(flat, axis=0), 1.0)
    Phi_std = (reference_Phi_content - mu) / sd

    # Control 1: Strictly deterministic sparse linear morphology reward (D=6 subset)
    Phi_6 = Phi_std[:, :, [0, 1, 6, 9, 10, 14]]
    names_6 = ["mean", "rms", "trench", "coherence", "lf_frac", "otsu"]
    beta_true_det = np.array([0.0, 0.0, 2.5, 1.5, -1.0, 0.0])
    y_det = np.argmax(Phi_6 @ beta_true_det, axis=1)
    poly_det = solve_polyhedral_rationalizability(Phi_6, y_det)
    cos_recovery = float(
        np.dot(poly_det["beta_chebyshev_l2"], beta_true_det)
        / (np.linalg.norm(poly_det["beta_chebyshev_l2"]) * np.linalg.norm(beta_true_det))
    )

    # Control 2: Near-collinear feature pair identifiability & predictive invariance test
    col_copy = Phi_6[:, :, 2:3] + 0.015 * rng.normal(size=(T, K, 1))
    Phi_col = np.concatenate([Phi_6[:, :, :3], col_copy, Phi_6[:, :, 3:]], axis=2)
    names_col = ["mean", "rms", "trench_A", "trench_B_collinear", "coherence", "lf_frac", "otsu"]
    beta_col_true = np.array([0.0, 0.0, 3.0, 0.0, 1.5, -1.5, 0.0])
    u_col = Phi_col @ beta_col_true
    p_col = np.exp(u_col - np.max(u_col, axis=1, keepdims=True))
    p_col /= np.sum(p_col, axis=1, keepdims=True)
    y_col = np.array([int(rng.choice(K, p=p_col[t])) for t in range(T)])

    fit_col = fit_conditional_logit(Phi_col, y_col, l2_reg=1e-2)
    fim_col = compute_fisher_spectrum(Phi_col, fit_col["beta_hat"], names_col)
    bounds_col = compute_coordinate_identifiability_bounds(
        Phi_col, y_col, fit_col["beta_hat"], l2_reg=1e-2, feature_names=names_col
    )
    b_map = {b["feature"]: b for b in bounds_col["bounds"]}

    # Control 3: Contextual oddball rule vs. Stationary Luce rule
    ctx_feats = compute_contextual_montage_features(Phi_6)
    u_odd = 3.5 * ctx_feats[:, :, 6 + 2]  # oddball outlier on trench
    p_odd = np.exp(u_odd - np.max(u_odd, axis=1, keepdims=True))
    p_odd /= np.sum(p_odd, axis=1, keepdims=True)
    y_odd = np.array([int(rng.choice(K, p=p_odd[t])) for t in range(T)])
    law_cmp_odd = compare_decision_laws_within_trace(Phi_6, y_odd, n_history_shuffles=30)

    # Control 4: Genuine causal history-dependent novelty rule
    y_nov = np.zeros(T, dtype=np.int64)
    y_nov[0] = int(np.argmax(Phi_6[0] @ beta_true_det))
    for t in range(1, T):
        past = Phi_6[np.arange(t), y_nov[:t]]
        d_min = np.min(np.linalg.norm(Phi_6[t][:, None, :] - past[None, :, :], axis=2), axis=1)
        y_nov[t] = int(np.argmax(2.5 * d_min + 0.3 * (Phi_6[t] @ beta_true_det)))
    law_cmp_nov = compare_decision_laws_within_trace(Phi_6, y_nov, n_history_shuffles=40)

    return {
        "control_1_deterministic_cone_recovery": {
            "is_strictly_rationalizable": poly_det["is_strictly_rationalizable"],
            "farkas_conflict_index": poly_det["farkas_pairwise_conflict_index"],
            "primal_dual_gap": poly_det["primal_dual_gap"],
            "chebyshev_l2_cosine_with_ground_truth": cos_recovery,
        },
        "control_2_collinear_identifiability_bounds": {
            "stiffest_eigenvalue": float(fim_col["eigenvalues"][0]),
            "sloppiest_eigenvalue": float(fim_col["eigenvalues"][-1]),
            "condition_number": fim_col["condition_number"],
            "trench_A_status": b_map["trench_A"]["sign_status"],
            "trench_B_status": b_map["trench_B_collinear"]["sign_status"],
            "coherence_status": b_map["coherence"]["sign_status"],
            "lf_frac_status": b_map["lf_frac"]["sign_status"],
            "collinear_pair_correctly_flagged_ambiguous": bool(
                b_map["trench_A"]["sign_status"] == "sign_ambiguous"
                and b_map["trench_B_collinear"]["sign_status"] == "sign_ambiguous"
            ),
            "orthogonal_signals_correctly_guaranteed": bool(
                b_map["coherence"]["sign_status"] == "guaranteed_positive"
                and b_map["lf_frac"]["sign_status"] == "guaranteed_negative"
            ),
        },
        "control_3_contextual_oddball_recovery": {
            "best_law": law_cmp_odd["best_heldout_law_by_logloss"],
            "stationary_logloss": law_cmp_odd["cv_metrics"]["law_a_stationary_linear"]["log_loss"],
            "contextual_logloss": law_cmp_odd["cv_metrics"]["law_c_contextual_only"]["log_loss"],
        },
        "control_4_causal_history_recovery": {
            "best_law": law_cmp_nov["best_heldout_law_by_logloss"],
            "genuine_causal_history_detected": law_cmp_nov["true_chronological_history_test"][
                "genuine_causal_history_detected"
            ],
            "chronological_vs_shuffled_pvalue": law_cmp_nov["true_chronological_history_test"][
                "chronological_vs_shuffled_pvalue"
            ],
        },
    }


def main() -> None:
    t0 = time.time()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    print("[discovery] Loading dataset and verifying exact Amplitude2 registration...")
    wdata, dataset = load_dataset_and_register()
    trace_names = sorted(dataset.keys())
    gpt_names = [n for n in trace_names if n.startswith("gpt_")]
    sim_names = [n for n in trace_names if n.startswith("sim_")]
    print(f"[discovery] Loaded {len(gpt_names)} GPT traces and {len(sim_names)} simulated traces.")

    # Extract partitioned feature blocks for all 10 traces (cached across shared candidate sets!)
    shared_patch_cache: Dict[bytes, Tuple[np.ndarray, np.ndarray]] = {}
    feature_blocks: Dict[str, Dict[str, Any]] = {}
    for name in trace_names:
        feature_blocks[name] = extract_partitioned_feature_blocks(
            dataset[name]["patches"], shared_cache=shared_patch_cache
        )
    content_names = feature_blocks["gpt_0"]["content_all_names"]
    D_content = len(content_names)

    # -----------------------------------------------------------------------
    # DIRECTION A: Geometry of Reward Identifiability across all 10 traces
    # -----------------------------------------------------------------------
    print("[discovery] Running Direction A: Geometry of Reward Identifiability...")
    dir_a_results: Dict[str, Any] = {"feature_names": content_names, "per_trace": {}}

    # Use OOD symmetry-breaking candidate pool from gpt_2 when evaluating gpt_0/1 (and vice versa)
    for name in trace_names:
        Phi_raw = feature_blocks[name]["content_all"]
        y = dataset[name]["y"]
        # Select L2 reg via strictly leak-free 5-block CV (fold-specific mu_tm, sd_tm on Phi_raw[tm]!)
        folds = (np.arange(len(y)) * 5 // len(y)).astype(np.int64)
        best_reg = 0.2
        best_cv_ll = -np.inf
        for rg in (1e-2, 0.05, 0.2, 1.0, 5.0):
            ll_cv = 0.0
            for f in range(5):
                tm = folds != f
                vm = ~tm
                tm_flat = Phi_raw[tm].reshape(-1, D_content)
                mu_tm = np.mean(tm_flat, axis=0)
                sd_tm = np.where(np.std(tm_flat, axis=0) > 1e-12, np.std(tm_flat, axis=0), 1.0)
                X_tm = (Phi_raw[tm] - mu_tm) / sd_tm
                X_vm = (Phi_raw[vm] - mu_tm) / sd_tm
                fb = fit_conditional_logit(X_tm, y[tm], l2_reg=rg)
                pv = predict_proba(X_vm, fb["beta_hat"])
                ll_cv += float(np.sum(np.log(np.clip(pv[np.arange(np.sum(vm)), y[vm]], 1e-15, 1.0))))
            if ll_cv > best_cv_ll:
                best_cv_ll = ll_cv
                best_reg = rg

        # Full-trace standardized tensor used ONLY for full-sample Fisher & profile geometry
        flat = Phi_raw.reshape(-1, D_content)
        mu = np.mean(flat, axis=0)
        sd = np.where(np.std(flat, axis=0) > 1e-12, np.std(flat, axis=0), 1.0)
        Phi_std = (Phi_raw - mu) / sd

        ood_ref_name = "gpt_2" if name != "gpt_2" else "gpt_0"
        Phi_ood_std = (feature_blocks[ood_ref_name]["content_all"] - mu) / sd

        poly = solve_polyhedral_rationalizability(Phi_std, y)
        # Drop bulky 1900-dim dual alpha array from JSON output while keeping summary stats
        poly_clean = {k: v for k, v in poly.items() if k not in ("farkas_dual_alpha",)}

        fit = fit_conditional_logit(Phi_std, y, l2_reg=best_reg)
        fim = compute_fisher_spectrum(Phi_std, fit["beta_hat"], content_names)
        bounds_prof = compute_coordinate_identifiability_bounds(
            Phi_std,
            y,
            beta_hat=fit["beta_hat"],
            l2_reg=best_reg,
            confidence=0.95,
            simultaneous=False,
            feature_names=content_names,
        )

        eig_witnesses = compute_eigenvector_boundary_witnesses(
            Phi_std,
            y,
            beta_hat=fit["beta_hat"],
            eigenvectors=fim["eigenvectors"],
            l2_reg=best_reg,
            delta_ll=bounds_prof["delta_ll"],
        )
        eig_w_map = {
            f"eig_mode_{w['mode_rank']:02d}_{w['direction_sign']}": w["beta"]
            for w in eig_witnesses
        }
        all_witnesses = {**bounds_prof["witness_vectors"], **eig_w_map}
        invariance = quantify_predictive_invariance(
            Phi_std, fit["beta_hat"], all_witnesses, Phi_ood=Phi_ood_std
        )

        dir_a_results["per_trace"][name] = {
            "polyhedral_cone": poly_clean,
            "selected_l2_reg": best_reg,
            "cv_mean_log_loss": float(-best_cv_ll / len(y)),
            "in_sample_fit": {k: v for k, v in fit.items() if k != "probs"},
            "fisher_spectrum": {
                k: v for k, v in fim.items() if k not in ("fisher_matrix", "fisher_per_decision", "eigenvectors")
            },
            "coordinate_bounds_95pct_profile": {
                k: v for k, v in bounds_prof.items() if k != "witness_vectors"
            },
            "predictive_invariance": invariance,
        }

    # -----------------------------------------------------------------------
    # DIRECTION B: Revealed Preference Consistency, Heterogeneity & Laws
    # -----------------------------------------------------------------------
    print("[discovery] Running Direction B: Revealed Preference Consistency & Decision Laws...")
    # 1. Exact Cauchy-Schwarz & pooled-policy agreement test on shared 100 candidate sets (gpt_0 vs gpt_1)
    Phi_g01_pool = np.concatenate(
        [feature_blocks["gpt_0"]["content_all"], feature_blocks["gpt_1"]["content_all"]], axis=0
    )
    y_g01_pool = np.concatenate([dataset["gpt_0"]["y"], dataset["gpt_1"]["y"]], axis=0)
    mu01 = np.mean(Phi_g01_pool.reshape(-1, D_content), axis=0)
    sd01 = np.where(np.std(Phi_g01_pool.reshape(-1, D_content), axis=0) > 1e-12, np.std(Phi_g01_pool.reshape(-1, D_content), axis=0), 1.0)
    fit_g01_shared = fit_conditional_logit((Phi_g01_pool - mu01) / sd01, y_g01_pool, l2_reg=0.5)
    probs_null_on_100 = predict_proba(
        (feature_blocks["gpt_0"]["content_all"] - mu01) / sd01, fit_g01_shared["beta_hat"]
    )
    cs_gpt0_vs_gpt1 = test_identical_candidate_set_agreement(
        dataset["gpt_0"]["y"], dataset["gpt_1"]["y"], K=20, probs_null=probs_null_on_100
    )

    # 2. Cross-trace LRT & transfer matrix across the 3 GPT traces AND across all 10 traces
    gpt_homogeneity = test_cross_trace_reward_homogeneity(
        [feature_blocks[n]["content_all"] for n in gpt_names],
        [dataset[n]["y"] for n in gpt_names],
        trace_names=gpt_names,
        l2_reg=0.5,
        n_perm=150,
    )
    all10_homogeneity = test_cross_trace_reward_homogeneity(
        [feature_blocks[n]["content_all"] for n in trace_names],
        [dataset[n]["y"] for n in trace_names],
        trace_names=trace_names,
        l2_reg=0.5,
        n_perm=50,
    )

    # 3. Empirical Revealed-Preference Graph (Exact Patch IDs & 4px Spatial Overlap Clusters) + Luce MC Null
    rp_per_trace: Dict[str, Any] = {}
    decision_laws_per_trace: Dict[str, Any] = {}
    spatial_quadrant_cv_per_trace: Dict[str, Any] = {}

    for name in trace_names:
        print(f"[discovery]   Direction B trace {name}...", flush=True)
        patches_t = dataset[name]["patches"]
        y_t = dataset[name]["y"]
        rc_t = dataset[name]["coords_rc"]
        Phi_t = feature_blocks[name]["content_all"]
        mu_t = np.mean(Phi_t.reshape(-1, D_content), axis=0)
        sd_t = np.where(np.std(Phi_t.reshape(-1, D_content), axis=0) > 1e-12, np.std(Phi_t.reshape(-1, D_content), axis=0), 1.0)
        reg_t = dir_a_results["per_trace"][name]["selected_l2_reg"]
        fit_t = fit_conditional_logit((Phi_t - mu_t) / sd_t, y_t, l2_reg=reg_t)

        exact_ids = assign_exact_patch_ids(patches_t)
        spatial_4px_ids = assign_spatial_cluster_ids(rc_t, grid_bin_px=4)
        n_mc_rp = 200 if name.startswith("gpt_") else 80

        rp_per_trace[name] = {
            "exact_patch_graph": calibrate_cycles_against_luce_null(
                fit_t["probs"], exact_ids, y_t, n_mc=n_mc_rp, seed=42
            ),
            "spatial_overlap_4px_graph": calibrate_cycles_against_luce_null(
                fit_t["probs"], spatial_4px_ids, y_t, n_mc=n_mc_rp, seed=43
            ),
        }

        # Competing decision laws (with exact chronological permutation test!)
        n_shuf = 100 if name.startswith("gpt_") else 30
        decision_laws_per_trace[name] = compare_decision_laws_within_trace(
            Phi_t, y_t, patches_raw=patches_t, n_folds=5, n_history_shuffles=n_shuf, seed=42
        )

        # Zero-pixel-overlap Luce regional sub-menu spatial quadrant CV
        spatial_quadrant_cv_per_trace[name] = evaluate_buffered_spatial_quadrant_cv(
            Phi_t, y_t, rc_t, l2_reg=max(reg_t, 0.5)
        )

    # Also test revealed-preference graph when naively pooling gpt_0 + gpt_1 + gpt_2!
    pooled_gpt_patches = np.concatenate([dataset[n]["patches"] for n in gpt_names], axis=0)
    pooled_gpt_y = np.concatenate([dataset[n]["y"] for n in gpt_names], axis=0)
    pooled_gpt_Phi = np.concatenate([feature_blocks[n]["content_all"] for n in gpt_names], axis=0)
    mu_gp = np.mean(pooled_gpt_Phi.reshape(-1, D_content), axis=0)
    sd_gp = np.where(np.std(pooled_gpt_Phi.reshape(-1, D_content), axis=0) > 1e-12, np.std(pooled_gpt_Phi.reshape(-1, D_content), axis=0), 1.0)
    fit_gp = fit_conditional_logit((pooled_gpt_Phi - mu_gp) / sd_gp, pooled_gpt_y, l2_reg=0.5)
    pooled_gpt_exact_ids = assign_exact_patch_ids(pooled_gpt_patches)
    pooled_gpt_rp = calibrate_cycles_against_luce_null(
        fit_gp["probs"], pooled_gpt_exact_ids, pooled_gpt_y, n_mc=250, seed=99
    )

    dir_b_results = {
        "cauchy_schwarz_gpt0_vs_gpt1_identical_sets": cs_gpt0_vs_gpt1,
        "gpt_3trace_homogeneity_test": gpt_homogeneity,
        "all_10trace_homogeneity_and_transfer": all10_homogeneity,
        "revealed_preference_per_trace": rp_per_trace,
        "revealed_preference_pooled_gpt_012": pooled_gpt_rp,
        "decision_laws_comparison_per_trace": decision_laws_per_trace,
        "buffered_zero_overlap_spatial_quadrant_cv": spatial_quadrant_cv_per_trace,
    }

    # -----------------------------------------------------------------------
    # DIRECTION C: Display Shortcuts vs. Visual Saliency vs. Condensed-Matter Physics
    # -----------------------------------------------------------------------
    print("[discovery] Running Direction C: Display vs. Saliency vs. DART-PFM Physics...")
    layout_per_trace = {
        name: audit_display_layout_hypotheses(dataset[name]["y"]) for name in trace_names
    }
    layout_pooled_gpt = audit_display_layout_hypotheses(pooled_gpt_y)
    pooled_sim_y = np.concatenate([dataset[n]["y"] for n in sim_names], axis=0)
    layout_pooled_sim = audit_display_layout_hypotheses(pooled_sim_y)

    deviance_partition_per_trace = {
        name: partition_display_saliency_morphology_deviance(
            feature_blocks[name], dataset[name]["y"], n_folds=5
        )
        for name in trace_names
    }
    # Pooled GPT deviance decomposition under Leave-One-GPT-Trace-Out (LOGO) group_ids!
    pooled_gpt_blocks = {
        "display": np.concatenate([feature_blocks[n]["display"] for n in gpt_names], axis=0),
        "saliency": np.concatenate([feature_blocks[n]["saliency"] for n in gpt_names], axis=0),
        "morphology": np.concatenate([feature_blocks[n]["morphology"] for n in gpt_names], axis=0),
    }
    logo_groups = np.repeat(np.arange(len(gpt_names)), 100)
    deviance_partition_gpt_logo = partition_display_saliency_morphology_deviance(
        pooled_gpt_blocks, pooled_gpt_y, group_ids=logo_groups, n_folds=3
    )

    pfm_oracle_per_trace = {
        name: audit_multichannel_pfm_oracle(
            wdata, dataset[name]["coords_rc"], dataset[name]["y"]
        )
        for name in trace_names
    }

    dir_c_results = {
        "display_layout_audit_per_trace": layout_per_trace,
        "display_layout_audit_pooled_gpt_300": layout_pooled_gpt,
        "display_layout_audit_pooled_sim_700": layout_pooled_sim,
        "shapley_deviance_partition_per_trace": deviance_partition_per_trace,
        "shapley_deviance_partition_gpt_logo_cv": deviance_partition_gpt_logo,
        "post_hoc_multichannel_dart_pfm_oracle": pfm_oracle_per_trace,
    }

    # -----------------------------------------------------------------------
    # DIRECTION D: Prospective Optimal Experiment Design (Active Querying)
    # -----------------------------------------------------------------------
    print("[discovery] Running Direction D: Prospective Optimal Experiment Design...")
    # Build dense stride-6 non-overlapping master-scan patch bank on normalized Amplitude2
    amp2 = wdata[:, :, 2].T.astype(np.float64)
    amp2_norm = (amp2 - np.min(amp2)) / (np.max(amp2) - np.min(amp2))
    bank_coords: List[Tuple[int, int]] = []
    bank_feats: List[np.ndarray] = []
    for r in range(0, 256 - 20 + 1, 6):
        for c in range(0, 256 - 20 + 1, 6):
            sal, mor = extract_single_patch_saliency_and_morphology(
                amp2_norm[r : r + 20, c : c + 20]
            )
            bank_coords.append((r, c))
            bank_feats.append(np.concatenate([sal, mor]))
    F_bank_raw = np.vstack(bank_feats)  # (1600, 16)
    rc_bank = np.array(bank_coords, dtype=np.float64)

    # Standardize bank using pooled GPT candidate feature mean & std (no label leakage!)
    F_bank_std = (F_bank_raw - mu_gp) / sd_gp
    Phi_pool_shared_std = (feature_blocks["gpt_0"]["content_all"] - mu_gp) / sd_gp
    Phi_pool_gpt2_std = (feature_blocks["gpt_2"]["content_all"] - mu_gp) / sd_gp

    # Ensemble 1: Adjudicating the 3 GPT Trace Policies (M_gpt0 vs M_gpt1 vs M_gpt2)
    gpt_betas_std = []
    for n in gpt_names:
        fn = fit_conditional_logit(
            (feature_blocks[n]["content_all"] - mu_gp) / sd_gp,
            dataset[n]["y"],
            l2_reg=dir_a_results["per_trace"][n]["selected_l2_reg"],
        )
        gpt_betas_std.append(fn["beta_hat"])
    B_gpt_3 = np.vstack(gpt_betas_std)

    opt_montage_gpt_regimes = design_optimal_afm_montage_query(
        F_bank_std,
        rc_bank,
        B_gpt_3,
        K=20,
        min_spatial_separation_px=20.0,
        ensemble_names=gpt_names,
    )
    ranked_existing_for_gpt_regimes = rank_prospective_candidate_sets(
        Phi_pool_gpt2_std, B_gpt_3, ensemble_names=gpt_names
    )

    # Ensemble 2: Within-trace Sloppy-Mode vs. Stiff-Mode & Saliency-vs-Morphology Adjudication for gpt_0 and gpt_2
    within_trace_oed: Dict[str, Any] = {}
    for target_gpt in ["gpt_0", "gpt_1", "gpt_2"]:
        P_t_std = (feature_blocks[target_gpt]["content_all"] - mu_gp) / sd_gp
        y_t = dataset[target_gpt]["y"]
        rg_t = dir_a_results["per_trace"][target_gpt]["selected_l2_reg"]

        # Competing mechanistic sub-models on standardized 16-dim space:
        # H1: Pure Generic Saliency (zeros on morphology indices 6..15)
        fit_sal = fit_conditional_logit(P_t_std[:, :, :6], y_t, l2_reg=rg_t)
        b_sal_full = np.concatenate([fit_sal["beta_hat"], np.zeros(10)])
        # H2: Pure AFM Physical Morphology (zeros on saliency indices 0..5)
        fit_mor = fit_conditional_logit(P_t_std[:, :, 6:], y_t, l2_reg=rg_t)
        b_mor_full = np.concatenate([np.zeros(6), fit_mor["beta_hat"]])
        # H3 & H4: Joint Saliency+Morphology plus Sloppiest Identifiability Boundary Witness
        fit_joint = fit_conditional_logit(P_t_std, y_t, l2_reg=rg_t)
        fim_j = compute_fisher_spectrum(P_t_std, fit_joint["beta_hat"], content_names)
        ew_j = compute_eigenvector_boundary_witnesses(
            P_t_std, y_t, fit_joint["beta_hat"], fim_j["eigenvectors"], l2_reg=rg_t
        )
        # Pick the boundary witness with largest parameter shift (sloppiest mode)
        sloppy_w = max(ew_j, key=lambda w: float(np.linalg.norm(w["beta"] - fit_joint["beta_hat"])))

        B_mech = np.vstack([b_sal_full, b_mor_full, fit_joint["beta_hat"], sloppy_w["beta"]])
        mech_names = [
            "saliency_only_mechanism",
            "morphology_only_mechanism",
            "joint_map_policy",
            "sloppy_cone_boundary_policy",
        ]
        within_trace_oed[target_gpt] = design_optimal_afm_montage_query(
            F_bank_std,
            rc_bank,
            B_mech,
            K=20,
            min_spatial_separation_px=20.0,
            ensemble_names=mech_names,
        )

    # Quantitative Sequential Active-Learning Proof:
    # (1) Identifying true unknown policy among all 7 simulated AFM policies + 3 GPT policies (H=10)
    #     using pool of candidate sets (100 from shared + 100 from gpt_2 = 200 real AFM sets;
    #     split 140 query pool / 60 held-out test sets!)
    all10_betas = []
    for n in trace_names:
        fn = fit_conditional_logit(
            (feature_blocks[n]["content_all"] - mu_gp) / sd_gp,
            dataset[n]["y"],
            l2_reg=dir_a_results["per_trace"][n]["selected_l2_reg"],
        )
        all10_betas.append(fn["beta_hat"])
    B_all10 = np.vstack(all10_betas)
    Phi_200_real = np.concatenate([Phi_pool_shared_std, Phi_pool_gpt2_std], axis=0)
    # Use interleaved pool/test so both pool diversity & test diversity cover the scan
    pool_idx = np.arange(0, 200, 1)[np.arange(200) % 3 != 0]  # 133 query sets
    test_idx = np.arange(0, 200, 1)[np.arange(200) % 3 == 0]  # 67 held-out test sets

    # Also build 60 synthesized diverse non-overlapping query sets from F_bank_std so active learner has
    # high-contrast queries alongside standard random sets in its candidate query pool
    rng_oed = np.random.default_rng(123)
    synth_sets = []
    for m_idx in range(10):
        # Sets enriched in contrast along pair contrasts
        for partner in range(m_idx + 1, min(m_idx + 4, 10)):
            scores_a = F_bank_std @ B_all10[m_idx]
            scores_b = F_bank_std @ B_all10[partner]
            top_a = np.argsort(scores_a - scores_b)[::-1][:10]
            top_b = np.argsort(scores_b - scores_a)[::-1][:10]
            comb = np.concatenate([top_a, top_b])
            synth_sets.append(F_bank_std[comb])
    while len(synth_sets) < 60:
        synth_sets.append(F_bank_std[rng_oed.choice(len(F_bank_std), size=20, replace=False)])
    Phi_augmented_pool = np.concatenate([Phi_200_real[pool_idx], np.stack(synth_sets, axis=0)], axis=0)

    seq_benchmarks = {}
    for target_idx, target_label in [
        (trace_names.index("gpt_0"), "true_oracle_gpt_0_policy"),
        (trace_names.index("sim_3"), "true_oracle_sim_3_domain_wall_policy"),
        (trace_names.index("sim_5"), "true_oracle_sim_5_anisotropy_policy"),
    ]:
        seq_benchmarks[target_label] = run_sequential_active_learning_benchmark(
            Phi_augmented_pool,
            Phi_200_real[test_idx],
            B_all10,
            true_model_idx=target_idx,
            max_queries=20,
            n_trials=60,
            seed=42 + target_idx,
        )

    dir_d_results = {
        "prospective_montage_separating_3_gpt_policies": opt_montage_gpt_regimes,
        "existing_gpt2_sets_ranked_for_3_gpt_policies": ranked_existing_for_gpt_regimes,
        "prospective_montages_separating_within_trace_mechanisms": within_trace_oed,
        "sequential_active_vs_random_benchmarks": seq_benchmarks,
    }

    # -----------------------------------------------------------------------
    # SYNTHETIC GROUND-TRUTH VALIDATION SUITE
    # -----------------------------------------------------------------------
    print("[discovery] Running Synthetic Ground-Truth Control Validation Suite...")
    synth_controls = run_synthetic_ground_truth_controls(
        feature_blocks["gpt_0"]["content_all"]
    )

    # Save all structured JSON deliverables
    outputs = {
        "direction_a_identifiability.json": dir_a_results,
        "direction_b_consistency_and_laws.json": dir_b_results,
        "direction_c_display_vs_science.json": dir_c_results,
        "direction_d_active_query.json": dir_d_results,
        "synthetic_ground_truth_validation.json": synth_controls,
    }
    for fname, payload in outputs.items():
        with open(OUT_DIR / fname, "w", encoding="utf-8") as f:
            json.dump(_to_jsonable(payload), f, indent=2)

    # Build compact headline summary table for immediate inspection & cross-agent integration
    headline: Dict[str, Any] = {
        "runtime_seconds": round(time.time() - t0, 2),
        "gpt_inter_trace_heterogeneity": {
            "gpt0_vs_gpt1_identical_set_agreements": cs_gpt0_vs_gpt1["observed_agreements"],
            "cauchy_schwarz_min_expected_agreements": cs_gpt0_vs_gpt1[
                "cauchy_schwarz_min_expected_count"
            ],
            "exact_binom_p_vs_uniform_floor": cs_gpt0_vs_gpt1[
                "exact_binom_lower_tail_p_vs_min_floor"
            ],
            "pooled_herfindahl_expected_agreements": cs_gpt0_vs_gpt1[
                "pooled_policy_expected_count"
            ],
            "mc_p_vs_pooled_policy": cs_gpt0_vs_gpt1["mc_lower_tail_p_vs_pooled_policy"],
            "lrt_3gpt_statistic": gpt_homogeneity["lrt_statistic"],
            "lrt_3gpt_permutation_pvalue": gpt_homogeneity["lrt_permutation_pvalue"],
            "gpt_beta_cosine_matrix": gpt_homogeneity["beta_cosine_matrix"],
            "gpt_cross_trace_top1_matrix": gpt_homogeneity["transfer_top1_matrix"],
        },
        "ten_trace_taxonomy": {},
    }
    for name in trace_names:
        da = dir_a_results["per_trace"][name]
        db_law = decision_laws_per_trace[name]
        dc_shap = deviance_partition_per_trace[name]
        dc_pfm = pfm_oracle_per_trace[name]
        pos_feats = [
            b["feature"]
            for b in da["coordinate_bounds_95pct_profile"]["bounds"]
            if b["sign_status"] == "guaranteed_positive"
        ]
        neg_feats = [
            b["feature"]
            for b in da["coordinate_bounds_95pct_profile"]["bounds"]
            if b["sign_status"] == "guaranteed_negative"
        ]
        headline["ten_trace_taxonomy"][name] = {
            "strictly_linear_rationalizable": da["polyhedral_cone"]["is_strictly_rationalizable"],
            "farkas_pairwise_conflict_index": round(
                da["polyhedral_cone"]["farkas_pairwise_conflict_index"], 4
            ),
            "fisher_participation_dim": round(
                da["fisher_spectrum"]["participation_ratio_dim"], 2
            ),
            "guaranteed_positive_features": pos_feats,
            "guaranteed_negative_features": neg_feats,
            "content_cv_top1": round(
                dc_shap["subset_cv_metrics"]["S+M"]["top1_accuracy"], 4
            ),
            "full_dsm_cv_top1": round(
                dc_shap["subset_cv_metrics"]["D+S+M"]["top1_accuracy"], 4
            ),
            "content_cv_logloss": round(
                dc_shap["subset_cv_metrics"]["S+M"]["log_loss"], 4
            ),
            "buffered_spatial_quadrant_submenu_top1": round(
                spatial_quadrant_cv_per_trace[name]["submenu_top1_accuracy"], 4
            ),
            "buffered_spatial_quadrant_random_top1": round(
                spatial_quadrant_cv_per_trace[name]["submenu_random_top1_baseline"], 4
            ),
            "shapley_nats": dc_shap["shapley_logloss_reduction_nats"],
            "best_decision_law": db_law["best_heldout_law_by_logloss"],
            "genuine_causal_history": db_law["true_chronological_history_test"][
                "genuine_causal_history_detected"
            ],
            "pfm_physical_regime": dc_pfm["physical_regime_classification"],
            "phase2_dispersion_z": round(
                dc_pfm["channel_signatures"]["phase2_circular_dispersion"]["mean_within_set_z"],
                3,
            ),
            "amp2_min_floor_z": round(
                dc_pfm["channel_signatures"]["amp2_min_floor_pm"]["mean_within_set_z"], 3
            ),
            "height_roughness_z": round(
                dc_pfm["channel_signatures"]["height_roughness_nm"]["mean_within_set_z"], 3
            ),
        }

    with open(OUT_DIR / "discovery_headline_summary.json", "w", encoding="utf-8") as f:
        json.dump(_to_jsonable(headline), f, indent=2)

    print(f"[discovery] Complete in {time.time() - t0:.1f}s. Results saved to {OUT_DIR}")


if __name__ == "__main__":
    main()
