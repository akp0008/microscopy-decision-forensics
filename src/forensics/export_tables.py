#!/usr/bin/env python3
"""Export human-readable CSV tables and explicit closed-form mathematical reward equations.

Generates in results/core/:
- metrics_summary.csv: flat comparison table across all models, ablations, splits, traces
- oof_predictions_summary.csv: step-by-step OOF predictions on all 300 GPT decisions
- explicit_reward_equations.json & explicit_reward_equations.md:
  * Distilled 5-term closed-form interpretable reward equations R^(g)(x) with OOF validation
    and 500-draw decision-level bootstrap 95% CIs on every weight
  * Full top-10 L2 standardized reward weights + physical descriptor definitions
  * Compact behavioral signature table for simulated benchmarks sim_0..6
"""

from __future__ import annotations

import csv
import json
import os
from typing import Any

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import numpy as np

from src.forensics.evaluation import compute_choice_metrics
from src.forensics.io import ALL_TRACE_IDS, CORE_RESULTS_DIR, GPT_TRACE_IDS, SIM_TRACE_IDS
from src.forensics.models import ConditionalLogitModel, _apply_scaler, _fit_cond_logit_l2, _fit_scaler

# Physical descriptions & units for key descriptors (Amplitude2 globally normalized to [0, 1], 19.61 nm/px)
FEATURE_PHYSICS_DESC: dict[str, str] = {
    "raw:int_mean": "Mean global PFM Amplitude2 [0,1] (mean local piezoresponse)",
    "raw:int_median": "Median global PFM Amplitude2 [0,1]",
    "raw:int_p05": "5th-percentile global Amplitude2 (dark domain-wall trench depth)",
    "raw:int_p95": "95th-percentile global Amplitude2 (bright domain peak)",
    "raw:int_min": "Minimum global Amplitude2 in 20x20 patch",
    "raw:int_max": "Maximum global Amplitude2 in 20x20 patch",
    "raw:int_iqr": "Interquartile range p75-p25 of global Amplitude2",
    "raw:int_p95_p05": "Robust dynamic range p95-p05 of global Amplitude2",
    "raw:int_skew": "Intensity skewness (<0: dark trench in bright domain; >0: bright peak)",
    "raw:int_kurt": "Excess kurtosis (heavy-tailed isolated defect vs smooth plateau)",
    "raw:int_frac_dark": "Dark-pixel area fraction (Amplitude2 < 0.15; domain-wall core)",
    "raw:int_frac_bright": "Bright-pixel area fraction (Amplitude2 > 0.55; strong domain)",
    "raw:rough_rq": "RMS amplitude roughness R_q (std of global Amplitude2)",
    "raw:rough_ra": "Arithmetic roughness R_a (mean absolute deviation)",
    "raw:rough_rz": "Peak-to-valley amplitude range R_z = max - min",
    "raw:contrast_michelson": "Michelson contrast (max-min)/(max+min)",
    "raw:contrast_rms_norm": "Normalized RMS contrast R_q / mean",
    "raw:grad_mean": "Mean interior Sobel gradient magnitude |grad I| (per-px)",
    "raw:grad_p90": "90th-percentile interior gradient magnitude (sharp wall strength)",
    "raw:grad_max": "Maximum interior gradient magnitude",
    "raw:grad_std": "Standard deviation of interior gradient magnitude",
    "raw:grad_edge_density_abs": "Edge-pixel fraction with |grad I| > 0.04",
    "raw:grad_edge_density_rel": "Relative edge-pixel fraction (|grad I| > mean + std)",
    "raw:grad_to_std_ratio": "High-frequency gradient-to-roughness ratio mean(|grad I|)/R_q",
    "raw:curv_laplacian_energy": "RMS discrete Laplacian energy sqrt(mean((nabla^2 I)^2))",
    "raw:curv_laplacian_mean": "Mean discrete Laplacian (>0: dark valley; <0: bright peak)",
    "raw:hess_ridge_index": "Smoothed Hessian ridge/wall index (|l1|-|l2|)/(|l1|+|l2|)",
    "raw:hess_valley_energy": "Mean positive Hessian eigenvalue max(l1, 0) (dark-trench strength)",
    "raw:hess_ridge_energy": "Mean negative Hessian eigenvalue max(-l1, 0) (bright-ridge strength)",
    "raw:hess_blob_index": "Smoothed Hessian isotropic blob/pit index |l2|/|l1|",
    "raw:hess_mean_curv_abs": "Mean absolute Hessian mean curvature 0.5|l1+l2|",
    "raw:hess_gauss_curv_abs": "Mean Gaussian curvature magnitude sqrt(|l1*l2|)",
    "raw:hess_saddle_frac": "Saddle-point / domain-junction fraction (l1*l2 < 0)",
    "raw:tex_shannon_entropy_global": "Global 16-bin Shannon histogram entropy [bits]",
    "raw:tex_shannon_entropy_norm": "Scale-invariant 16-bin histogram entropy [bits]",
    "raw:glcm_contrast": "GLCM contrast (16-level, d=1, 4-angle average)",
    "raw:glcm_homogeneity": "GLCM homogeneity (inverse difference moment)",
    "raw:glcm_dissimilarity": "GLCM dissimilarity (mean |i-j| across adjacent pixels)",
    "raw:glcm_energy": "GLCM angular second moment energy (uniformity)",
    "raw:tex_local_var_mean": "Mean 3x3 local variance",
    "raw:tex_local_var_entropy": "Shannon entropy of 3x3 local variance distribution",
    "raw:psd_low_frac": "2D PSD low-frequency power fraction (k <= 0.12 cyc/px, lambda > 163 nm)",
    "raw:psd_mid_frac": "2D PSD mid-frequency power fraction (0.12 < k <= 0.25 cyc/px)",
    "raw:psd_high_frac": "2D PSD high-frequency power fraction (k > 0.25 cyc/px, lambda < 78 nm)",
    "raw:psd_spectral_centroid": "Power-weighted radial spatial frequency centroid [cyc/px]",
    "raw:psd_powerlaw_slope": "Log-log 2D PSD radial decay slope (fractal exponent)",
    "raw:psd_dominant_wavelength": "Peak radial 2D PSD wavelength [px; 1 px = 19.61 nm]",
    "raw:psd_log_ac_power": "Log total non-DC 2D AC power log(1 + P_AC)",
    "raw:morph_otsu_thresh": "Otsu binarization threshold",
    "raw:morph_otsu_sep": "Otsu bimodality separability (between-class / total variance)",
    "raw:morph_fg_frac": "Otsu foreground area fraction",
    "raw:morph_domain_count": "Total 4-connected foreground + background component count",
    "raw:morph_euler": "Otsu binary Euler characteristic (components minus holes)",
    "raw:morph_max_cc_frac": "Largest foreground connected-component area fraction",
    "raw:morph_mean_cc_frac": "Mean foreground connected-component area fraction",
    "raw:morph_perimeter_density": "Otsu phase-boundary perimeter per pixel",
    "raw:morph_autocorr_len": "Radial 2D autocorrelation 1/e decay length xi [px]",
    "raw:aniso_coherence": "Structure tensor orientational coherence (lmax-lmin)/(lmax+lmin)",
    "raw:aniso_orient_cos2": "Dominant orientation cos(2*theta) (+1: horiz/vert, -1: diag)",
    "raw:aniso_orient_sin2": "Dominant orientation sin(2*theta)",
    "raw:spat_center_minus_border_int": "Center (r<=5px) minus border (r>5px) mean intensity",
    "raw:spat_center_to_border_grad": "Log ratio of center vs border gradient magnitude",
    "raw:spat_center_to_border_std": "Log ratio of center vs border intensity std",
    "raw:spat_radial_peak_conc": "Centrality of peak gradient location (1=center, 0=corner)",
    "raw:spat_com_offset": "Normalized intensity center-of-mass distance from center",
    "raw:spat_dev_com_offset": "Normalized |I-mean| deviation center-of-mass offset",
}


def describe_feature(name: str) -> str:
    if name in FEATURE_PHYSICS_DESC:
        return FEATURE_PHYSICS_DESC[name]
    if name.startswith("ppn:"):
        base = "raw:" + name[4:]
        if base in FEATURE_PHYSICS_DESC:
            return "[Per-patch autoscaled imshow] " + FEATURE_PHYSICS_DESC[base]
    return name


def export_metrics_csv() -> None:
    files = [
        ("baseline", CORE_RESULTS_DIR / "baselines_results.json"),
        ("core_model", CORE_RESULTS_DIR / "core_models_results.json"),
        ("ablation", CORE_RESULTS_DIR / "ablations_results.json"),
        ("nonlinear", CORE_RESULTS_DIR / "nonlinear_results.json"),
    ]
    rows = []
    for family, path in files:
        data = json.loads(path.read_text())
        # LOGO
        for model_name, res in data["logo_gpt"].items():
            m = res["pooled_300"]
            ci_t1 = m.get("top1_ci95", [np.nan, np.nan])
            ci_ll = m.get("log_loss_ci95", [np.nan, np.nan])
            rows.append(
                {
                    "family": family,
                    "model": model_name,
                    "split": "logo_gpt_pooled_300",
                    "trace_id": "gpt_all",
                    "n_decisions": m["n_decisions"],
                    "top1": m["top1"],
                    "top1_ci_lo": ci_t1[0],
                    "top1_ci_hi": ci_t1[1],
                    "top3": m["top3"],
                    "mrr": m["mrr"],
                    "log_loss": m["log_loss"],
                    "log_loss_ci_lo": ci_ll[0],
                    "log_loss_ci_hi": ci_ll[1],
                    "random_top1": m.get("random_top1", 0.05),
                    "random_log_loss": m.get("random_log_loss", np.log(20)),
                    "ll_reduction_pct": m.get("log_loss_reduction_pct", np.nan),
                }
            )
            for tid, tm in res["per_trace"].items():
                ci_t1 = tm.get("top1_ci95", [np.nan, np.nan])
                ci_ll = tm.get("log_loss_ci95", [np.nan, np.nan])
                rows.append(
                    {
                        "family": family,
                        "model": model_name,
                        "split": "logo_gpt_per_trace",
                        "trace_id": tid,
                        "n_decisions": tm["n_decisions"],
                        "top1": tm["top1"],
                        "top1_ci_lo": ci_t1[0],
                        "top1_ci_hi": ci_t1[1],
                        "top3": tm["top3"],
                        "mrr": tm["mrr"],
                        "log_loss": tm["log_loss"],
                        "log_loss_ci_lo": ci_ll[0],
                        "log_loss_ci_hi": ci_ll[1],
                        "random_top1": tm.get("random_top1", 0.05),
                        "random_log_loss": tm.get("random_log_loss", np.log(20)),
                        "ll_reduction_pct": tm.get("log_loss_reduction_pct", np.nan),
                    }
                )
        # Per-trace splits
        for split_key, split_label in [
            ("per_trace_blocked_5fold", "blocked_5fold"),
            ("per_trace_chrono_70_30", "chrono_70_30"),
        ]:
            for model_name, by_t in data[split_key].items():
                for tid, m in by_t.items():
                    ci_t1 = m.get("top1_ci95", [np.nan, np.nan])
                    ci_ll = m.get("log_loss_ci95", [np.nan, np.nan])
                    rows.append(
                        {
                            "family": family,
                            "model": model_name,
                            "split": split_label,
                            "trace_id": tid,
                            "n_decisions": m["n_decisions"],
                            "top1": m["top1"],
                            "top1_ci_lo": ci_t1[0],
                            "top1_ci_hi": ci_t1[1],
                            "top3": m["top3"],
                            "mrr": m["mrr"],
                            "log_loss": m["log_loss"],
                            "log_loss_ci_lo": ci_ll[0],
                            "log_loss_ci_hi": ci_ll[1],
                            "random_top1": m.get("random_top1", 0.05),
                            "random_log_loss": m.get("random_log_loss", np.log(20)),
                            "ll_reduction_pct": m.get("log_loss_reduction_pct", np.nan),
                        }
                    )
        # Spatial Luce-IIA (both full20 and subpool_iia)
        for model_name, by_t in data["per_trace_spatial_luce_iia"].items():
            for tid, sp in by_t.items():
                for subk, slabel in [("full20", "spatial_luce_iia_full20"), ("subpool_iia", "spatial_luce_iia_subpool")]:
                    m = sp[subk]
                    if m["n_decisions"] == 0:
                        continue
                    ci_t1 = m.get("top1_ci95", [np.nan, np.nan])
                    ci_ll = m.get("log_loss_ci95", [np.nan, np.nan])
                    rows.append(
                        {
                            "family": family,
                            "model": model_name,
                            "split": slabel,
                            "trace_id": tid,
                            "n_decisions": m["n_decisions"],
                            "top1": m["top1"],
                            "top1_ci_lo": ci_t1[0],
                            "top1_ci_hi": ci_t1[1],
                            "top3": m["top3"],
                            "mrr": m["mrr"],
                            "log_loss": m["log_loss"],
                            "log_loss_ci_lo": ci_ll[0],
                            "log_loss_ci_hi": ci_ll[1],
                            "random_top1": m.get("random_top1", 0.05),
                            "random_log_loss": m.get("random_log_loss", np.log(20)),
                            "ll_reduction_pct": m.get("log_loss_reduction_pct", np.nan),
                        }
                    )

    out_csv = CORE_RESULTS_DIR / "metrics_summary.csv"
    with open(out_csv, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    print(f"Wrote {out_csv} ({len(rows)} rows)")


def export_oof_predictions_csv() -> None:
    oof = np.load(CORE_RESULTS_DIR / "oof_predictions.npz")
    reg = np.load(CORE_RESULTS_DIR / "patch_registration.npz")

    rows = []
    for tid in GPT_TRACE_IDS:
        y = reg[f"{tid}_selected"]
        pos = reg[f"{tid}_recorded_pos"]
        p_raw = oof[f"{tid}_cond_logit_l2_raw_full_5f"]
        p_ppn = oof[f"{tid}_cond_logit_l2_ppn_full_5f"]
        p_comb = oof[f"{tid}_cond_logit_l2_raw_plus_ppn_5f"]
        p_gbdt = oof[f"{tid}_gbdt_listwise_raw_plus_ppn_5f"]
        p_mlp = oof[f"{tid}_mlp_cond_raw_full_5f"]

        for s in range(len(y)):
            yi = int(y[s])
            def stats(pm: np.ndarray) -> tuple[int, float, int]:
                pred = int(np.argmax(pm[s]))
                py = float(pm[s, yi])
                rank = int(np.sum(pm[s] > py + 1e-14)) + 1
                return pred, py, rank

            r_pred, r_py, r_rk = stats(p_raw)
            pp_pred, pp_py, pp_rk = stats(p_ppn)
            c_pred, c_py, c_rk = stats(p_comb)
            g_pred, g_py, g_rk = stats(p_gbdt)
            m_pred, m_py, m_rk = stats(p_mlp)
            rows.append(
                {
                    "trace_id": tid,
                    "step": s,
                    "y_true": yi,
                    "x_center_px": float(pos[s, 0]),
                    "y_center_px": float(pos[s, 1]),
                    "logit_raw_pred": r_pred,
                    "logit_raw_p_true": r_py,
                    "logit_raw_rank": r_rk,
                    "logit_ppn_pred": pp_pred,
                    "logit_ppn_p_true": pp_py,
                    "logit_ppn_rank": pp_rk,
                    "logit_comb_pred": c_pred,
                    "logit_comb_p_true": c_py,
                    "logit_comb_rank": c_rk,
                    "gbdt_comb_pred": g_pred,
                    "gbdt_comb_p_true": g_py,
                    "gbdt_comb_rank": g_rk,
                    "mlp_raw_pred": m_pred,
                    "mlp_raw_p_true": m_py,
                    "mlp_raw_rank": m_rk,
                }
            )

    out_csv = CORE_RESULTS_DIR / "oof_predictions_summary.csv"
    with open(out_csv, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    print(f"Wrote {out_csv} ({len(rows)} rows)")


def _forward_select_distilled(
    X: np.ndarray,
    y: np.ndarray,
    fnames: list[str],
    n_terms: int = 5,
    l2: float = 0.1,
) -> list[int]:
    """Greedy forward selection by exact conditional-logit NLL strictly on training fold."""
    D = X.shape[2]
    selected: list[int] = []
    remaining = list(range(D))
    mu, sd = _fit_scaler(X)
    Xs = _apply_scaler(X, mu, sd)

    for _ in range(n_terms):
        best_j = remaining[0]
        best_ll = float("inf")
        for j in remaining:
            cand = selected + [j]
            sub = Xs[:, :, cand]
            b = _fit_cond_logit_l2(sub, y, l2=l2)
            logits = (sub.reshape(-1, len(cand)) @ b).reshape(len(y), -1)
            ml = np.max(logits, axis=1, keepdims=True)
            lse = ml[:, 0] + np.log(np.sum(np.exp(logits - ml), axis=1))
            nll = float(np.mean(lse - logits[np.arange(len(y)), y]))
            if nll < best_ll:
                best_ll = nll
                best_j = j
        selected.append(best_j)
        remaining.remove(best_j)
    return selected


def export_explicit_reward_equations() -> None:
    """Build exact distilled 5-term closed-form reward equations with OOF validation & bootstrap CIs."""
    feat_npz = np.load(CORE_RESULTS_DIR / "features_cache.npz", allow_pickle=True)
    splits = json.loads((CORE_RESULTS_DIR / "splits.json").read_text())
    weights_full = json.loads((CORE_RESULTS_DIR / "learned_weights.json").read_text())
    core_res = json.loads((CORE_RESULTS_DIR / "core_models_results.json").read_text())

    raw_names = [f"raw:{x}" for x in feat_npz["feature_names"]]
    ppn_names = [f"ppn:{x}" for x in feat_npz["scale_invariant_feature_names"]]
    comb_names = raw_names + ppn_names

    # Build a clean interpretable candidate library (pruning trivially redundant near-duplicates
    # from the display pool ONLY by fixed a-priori physical canonical choice, no label access)
    canonical_pool = [
        "raw:int_mean", "raw:int_p05", "raw:int_skew", "raw:int_kurt",
        "raw:rough_rq", "raw:contrast_michelson",
        "raw:grad_mean", "raw:grad_p90", "raw:grad_edge_density_abs", "raw:grad_to_std_ratio",
        "raw:curv_laplacian_energy", "raw:curv_laplacian_mean",
        "raw:hess_ridge_index", "raw:hess_valley_energy", "raw:hess_gauss_curv_abs", "raw:hess_saddle_frac",
        "raw:tex_shannon_entropy_global", "raw:glcm_contrast", "raw:glcm_dissimilarity", "raw:tex_local_var_entropy",
        "raw:psd_low_frac", "raw:psd_high_frac", "raw:psd_spectral_centroid", "raw:psd_dominant_wavelength",
        "raw:morph_otsu_sep", "raw:morph_domain_count", "raw:morph_max_cc_frac", "raw:morph_perimeter_density", "raw:morph_autocorr_len",
        "raw:aniso_coherence", "raw:aniso_orient_cos2", "raw:aniso_orient_sin2",
        "raw:spat_center_minus_border_int", "raw:spat_center_to_border_grad", "raw:spat_radial_peak_conc", "raw:spat_dev_com_offset",
        # Scale-invariant per-patch-autoscaled counterparts for rendering forensics
        "ppn:int_p05", "ppn:int_skew", "ppn:int_kurt",
        "ppn:grad_p90", "ppn:grad_edge_density_abs", "ppn:curv_laplacian_energy",
        "ppn:hess_valley_energy", "ppn:hess_gauss_curv_abs",
        "ppn:glcm_contrast", "ppn:glcm_dissimilarity", "ppn:tex_local_var_mean",
        "ppn:morph_otsu_thresh", "ppn:morph_otsu_sep", "ppn:morph_max_cc_frac",
    ]
    pool_idx = [comb_names.index(n) for n in canonical_pool]

    eq_json: dict[str, Any] = {
        "note": (
            "Distilled 5-term equations are fit with standardized features phi_tilde = (phi - mu)/sigma. "
            "OOF performance is evaluated strictly by running greedy 5-term selection + L2 fitting inside "
            "each of the 5 chronological-block training folds (zero test-fold leakage). "
            "Displayed equation weights and 500-draw decision-level bootstrap 95% CIs are fit on all 100 steps."
        ),
        "gpt_traces": {},
        "simulated_traces": {},
    }

    rng = np.random.default_rng(42)

    for tid in ALL_TRACE_IDS:
        Xr = feat_npz[f"{tid}_X_raw"]
        Xp = feat_npz[f"{tid}_X_ppn"]
        X_comb = np.concatenate([Xr, Xp], axis=2)[:, :, pool_idx]
        y = feat_npz[f"{tid}_y"].astype(np.int64)
        N, K, _ = X_comb.shape

        # 1. Strict OOF 5-fold validation of the 5-term distilled procedure
        oof_probs = np.zeros((N, K), dtype=np.float64)
        folds = splits["per_trace_blocked_5fold"][tid]
        fold_selected_names = []
        for f in folds:
            tr = np.array(f["train_steps"], dtype=np.int64)
            te = np.array(f["test_steps"], dtype=np.int64)
            sel_j = _forward_select_distilled(X_comb[tr], y[tr], canonical_pool, n_terms=5, l2=0.1)
            fold_selected_names.append([canonical_pool[j] for j in sel_j])
            m = ConditionalLogitModel(penalty="l2").fit(X_comb[tr][:, :, sel_j], y[tr])
            oof_probs[te] = m.predict_proba(X_comb[te][:, :, sel_j])
        oof_m = compute_choice_metrics(oof_probs, y, n_bootstrap=1000, seed=42)

        # 2. Full-trace 5-term distilled equation + 500-draw decision bootstrap 95% CI on weights
        sel_full = _forward_select_distilled(X_comb, y, canonical_pool, n_terms=5, l2=0.1)
        X_sub = X_comb[:, :, sel_full]
        mu, sd = _fit_scaler(X_sub)
        Xs = _apply_scaler(X_sub, mu, sd)
        m_full = ConditionalLogitModel(penalty="l2").fit(X_sub, y)
        alpha_star = float(m_full.best_alpha_)
        beta_hat = m_full.beta_.copy()

        # Bootstrap CIs holding the 5-term basis fixed (conditional inference CI)
        n_boot = 500
        boot_betas = np.zeros((n_boot, len(sel_full)), dtype=np.float64)
        for bi in range(n_boot):
            idx_b = rng.integers(0, N, size=N)
            boot_betas[bi] = _fit_cond_logit_l2(Xs[idx_b], y[idx_b], l2=alpha_star)

        terms = []
        eq_parts = []
        for k_loc, j in enumerate(sel_full):
            fname = canonical_pool[j]
            w = float(beta_hat[k_loc])
            lo, hi = [float(x) for x in np.percentile(boot_betas[:, k_loc], [2.5, 97.5])]
            sign_stable = bool((lo > 0 and hi > 0) or (lo < 0 and hi < 0))
            terms.append(
                {
                    "feature": fname,
                    "weight": w,
                    "ci95": [lo, hi],
                    "sign_stable_95": sign_stable,
                    "feature_mean": float(mu[k_loc]),
                    "feature_std": float(sd[k_loc]),
                    "physics_description": describe_feature(fname),
                }
            )
            eq_parts.append(f"{w:+.3f} * z({fname})")

        entry = {
            "distilled_5term_equation": "R(x) = " + " ".join(eq_parts),
            "distilled_5term_alpha_l2": alpha_star,
            "distilled_5term_oof_5fold": {
                "top1": oof_m["top1"],
                "top1_ci95": oof_m["top1_ci95"],
                "top3": oof_m["top3"],
                "mrr": oof_m["mrr"],
                "log_loss": oof_m["log_loss"],
                "log_loss_reduction_pct": oof_m["log_loss_reduction_pct"],
            },
            "distilled_5term_terms": terms,
            "full_l2_raw_plus_ppn_oof_5fold": {
                "top1": core_res["per_trace_blocked_5fold"]["cond_logit_l2_raw_plus_ppn"][tid]["top1"],
                "log_loss": core_res["per_trace_blocked_5fold"]["cond_logit_l2_raw_plus_ppn"][tid]["log_loss"],
            },
            "full_l2_top6_weights": weights_full["by_trace"][tid]["raw_plus_ppn"]["top_10_by_abs_weight"][:6],
        }
        if tid in GPT_TRACE_IDS:
            eq_json["gpt_traces"][tid] = entry
        else:
            eq_json["simulated_traces"][tid] = entry

    (CORE_RESULTS_DIR / "explicit_reward_equations.json").write_text(json.dumps(eq_json, indent=2))

    # Render crisp researcher-ready Markdown document
    lines = [
        "# Explicit Inferred Reward Equations (Challenge 1.3: Decision-Making Forensics)",
        "",
        "**Author:** Ayush Kumar Pandey, Department of Physics, Indian Institute of Technology Roorkee, India",
        "",
        "For every decision trace $g$, candidate choice probabilities follow the conditional-logit (Plackett–Luce) law:",
        "$$P^{(g)}(j \\mid C_t) = \\frac{\\exp\\!\\left(R^{(g)}(x_{t,j})\\right)}{\\sum_{k=1}^{20} \\exp\\!\\left(R^{(g)}(x_{t,k})\\right)}, \\qquad R^{(g)}(x) = \\sum_{m} \\beta_m^{(g)} \\, \\tilde{\\phi}_m(x),$$",
        "where $\\tilde{\\phi}_m(x) = (\\phi_m(x) - \\mu_m)/\\sigma_m$ is standardized strictly inside training folds. Descriptors prefixed `raw:` are computed on globally min–max normalized `[0, 1]` `Amplitude2` patches (`19.61 nm/px`); descriptors prefixed `ppn:` are computed after independent per-patch `[0, 1]` min–max autoscaling (matching default `matplotlib.axes.Axes.imshow(patch, cmap='gray')` rendering, evaluated on full 20-candidate sets against the 5.0% random baseline).",
        "",
        "---",
        "",
        "## 1. Actual GPT Decision Traces (`gpt_0`, `gpt_1`, `gpt_2`)",
        "",
    ]
    for tid in GPT_TRACE_IDS:
        e = eq_json["gpt_traces"][tid]
        m = e["distilled_5term_oof_5fold"]
        mf = e["full_l2_raw_plus_ppn_oof_5fold"]
        lines.extend(
            [
                f"### Trace `{tid}`",
                "",
                f"- **Distilled 5-term Closed-Form Utility** ($\\lambda_2 = {e['distilled_5term_alpha_l2']:g}$):",
                f"  `{e['distilled_5term_equation']}`",
                f"- **Strict 5-Fold Blocked OOF Performance (5-term distilled):** Top-1 = **{m['top1']*100:.1f}%** (95% CI [{m['top1_ci95'][0]*100:.1f}%, {m['top1_ci95'][1]*100:.1f}%]), Top-3 = **{m['top3']*100:.1f}%**, MRR = **{m['mrr']:.3f}**, Choice Log-Loss = **{m['log_loss']:.3f}** (-{m['log_loss_reduction_pct']:.1f}% vs random 2.996). *(Full 128-feature L2 Raw+PPN OOF: Top-1 = {mf['top1']*100:.1f}%, LL = {mf['log_loss']:.3f}.)*",
                "",
                "| Term | Descriptor $\\phi_m$ | Weight $\\hat{\\beta}_m$ | 95% Bootstrap CI | Sign Stable? | Physical Meaning (DART-PFM `Amplitude2`) |",
                "|---|---|---:|---:|:---:|---|",
            ]
        )
        for idx_t, t in enumerate(e["distilled_5term_terms"], 1):
            st = "Yes" if t["sign_stable_95"] else "No"
            lines.append(
                f"| {idx_t} | `{t['feature']}` | `{t['weight']:+.3f}` | `[{t['ci95'][0]:+.3f}, {t['ci95'][1]:+.3f}]` | {st} | {t['physics_description']} |"
            )
        lines.append("")

    lines.extend(
        [
            "---",
            "",
            "## 2. Simulated Benchmark Traces (`sim_0`–`sim_6`; Undisclosed Official Objectives)",
            "",
            "| Trace | Distilled 5-Term OOF Top-1 | 5-Term OOF LL | Full L2 Raw+PPN Top-1 | Top-3 Dominant Terms in Distilled Utility |",
            "|---|---:|---:|---:|---|",
        ]
    )
    for tid in SIM_TRACE_IDS:
        e = eq_json["simulated_traces"][tid]
        m = e["distilled_5term_oof_5fold"]
        mf = e["full_l2_raw_plus_ppn_oof_5fold"]
        top3 = ", ".join(f"`{t['feature']}` ({t['weight']:+.2f})" for t in e["distilled_5term_terms"][:3])
        lines.append(
            f"| `{tid}` | **{m['top1']*100:.1f}%** | {m['log_loss']:.3f} | {mf['top1']*100:.1f}% | {top3} |"
        )
    lines.append("")

    md_path = CORE_RESULTS_DIR / "explicit_reward_equations.md"
    md_path.write_text("\n".join(lines))
    print(f"Wrote {md_path} and {CORE_RESULTS_DIR / 'explicit_reward_equations.json'}")
    for tid in GPT_TRACE_IDS:
        e = eq_json["gpt_traces"][tid]
        m = e["distilled_5term_oof_5fold"]
        print(f"  {tid} 5-term OOF: Top1={m['top1']*100:.1f}% Top3={m['top3']*100:.1f}% LL={m['log_loss']:.3f} | {e['distilled_5term_equation']}")


def main() -> None:
    export_metrics_csv()
    export_oof_predictions_csv()
    export_explicit_reward_equations()


if __name__ == "__main__":
    main()
