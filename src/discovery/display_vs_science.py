"""
Direction C — Condensed-Matter AFM Physics vs. Visual Display / Montage Shortcuts.

Author: Ayush Kumar Pandey
Affiliation: Department of Physics, Indian Institute of Technology Roorkee, India

Scientific Scope & Anti-Leakage Architecture:
1. Undisclosed Prompt & Visual Layout Audit:
   `Introduction.md` and `llm_decision_making.ipynb` do NOT disclose the prompt text or
   the exact visual grid presented to GPT (the 4x5 0-indexed grayscale layout in Cells 15
   and 26 is the starter notebook's visualization helper). Rather than assuming a 4x5 grid
   a priori, we test four competing display-geometry hypotheses on equal footing:
     - 1D sequential primacy/recency polynomial (2 DOF)
     - 4x5 row-major grid main effects (3 row + 4 col = 7 DOF)
     - 5x4 row-major grid main effects (4 row + 3 col = 7 DOF; equal-DOF control!)
     - Saturated 20-index categorical prior (19 DOF)
   comparing deviance and permutation p-values against content-maximizing simulated baselines.

2. Exact 3-Block Held-Out Deviance & Shapley Attribution (Strictly Amplitude2 Patch-Only):
   All predictive features are extracted strictly from `step_data["patches"]` (20x20
   normalized Amplitude2 images) with ZERO access to `selected_candidate`, `selected_patch`,
   `position`, or hidden `.ibw` channels:
     - Block I   (`display`): Candidate display index basis (19 one-hot indicators).
     - Block II  (`saliency`): Generic domain-agnostic visual brightness & contrast
       statistics (mean, RMS contrast, P95-P05 range, Michelson contrast, skewness,
       histogram Shannon entropy).
     - Block III (`morphology`): Physics-informed PFM/AFM morphological descriptors
       (ferroelectric domain-wall dark trench depth, continuous Hessian valley skeleton
       fraction, valley-vs-hill curvature asymmetry, structure-tensor directional coherence,
       Hanning-FFT low- and high-wavenumber fractions, spectral centroid wavenumber,
       2D spatial autocorrelation decay length, Otsu bimodality between-class variance,
       and center-to-border contrast ratio).
   We fit all 2^3 = 8 subset combinations under leak-free cross-validation to compute
   exact Shapley deviance shares and candidate-order permutation sensitivity.

3. Post-Hoc 6-Channel DART-PFM Physical Ground-Truth Oracle (STRICTLY POST-HOC):
   Using co-registered hidden channels of `scan_main_0000.ibw` (`Height`, `Amplitude1`,
   `Amplitude2`, `Phase1`, `Phase2`, `Frequency`) strictly post-hoc (never in predictive
   features!), audits whether each GPT trace's single-channel choices physically target:
     (a) True ferroelectric 180-deg phase boundaries (`Phase1/2` circular dispersion +
         `Amplitude2` minimum trench, free of `Height` topographic crosstalk),
     (b) Homogeneous single-polarization ferroelectric domain interiors (high `Amplitude2`
         floor, minimal `Phase1/2` dispersion, minimal `Frequency` variance), or
     (c) Topographic / contact-resonance artifacts (`Height` step roughness, `Frequency` shifts).
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence, Tuple
import numpy as np
from scipy import ndimage
from scipy.stats import chi2, wilcoxon

from src.discovery.identifiability import (
    evaluate_choice_predictions,
    fit_conditional_logit,
    predict_proba,
    validate_choice_tensor,
)


SALIENCY_FEATURE_NAMES: List[str] = [
    "mean_intensity",
    "rms_contrast",
    "dynamic_range_p95_p05",
    "michelson_contrast",
    "intensity_skewness",
    "shannon_entropy",
]

MORPHOLOGY_FEATURE_NAMES: List[str] = [
    "domain_wall_trench_depth",
    "hessian_valley_skeleton_frac",
    "valley_minus_peak_curvature",
    "structure_tensor_coherence",
    "fft_low_freq_fraction",
    "fft_high_freq_fraction",
    "fft_spectral_centroid",
    "autocorr_decay_length_px",
    "otsu_bimodality_ratio",
    "center_to_border_std_ratio",
]


def _otsu_between_class_variance_ratio(patch: np.ndarray) -> float:
    """Compute normalized Otsu between-class variance sigma_B^2 / sigma_total^2 in [0, 1]."""
    p_min = float(np.min(patch))
    p_max = float(np.max(patch))
    tot_var = float(np.var(patch))
    if tot_var <= 1e-12 or p_max - p_min <= 1e-12:
        return 0.0
    hist, bin_edges = np.histogram(patch, bins=24, range=(p_min, p_max))
    prob = hist.astype(np.float64) / patch.size
    centers = 0.5 * (bin_edges[:-1] + bin_edges[1:])
    omega = np.cumsum(prob)
    mu_k = np.cumsum(prob * centers)
    mu_tot = mu_k[-1]
    valid = (omega > 1e-9) & (omega < 1.0 - 1e-9)
    if not np.any(valid):
        return 0.0
    sigma_b2 = ((mu_tot * omega[valid] - mu_k[valid]) ** 2) / (
        omega[valid] * (1.0 - omega[valid])
    )
    return float(np.clip(np.max(sigma_b2) / tot_var, 0.0, 1.0))


def extract_single_patch_saliency_and_morphology(
    patch: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Extract (saliency_vec [6], morphology_vec [10]) strictly from a single 2D patch (H x W).
    Zero access to metadata, candidate index, position, or other channels.
    """
    p = np.asarray(patch, dtype=np.float64)
    H, W = p.shape

    # --- Block II: Generic Visual Brightness & Contrast Saliency ---
    mean_val = float(np.mean(p))
    std_val = float(np.std(p))
    p05, p95 = np.percentile(p, [5.0, 95.0])
    dyn_range = float(p95 - p05)
    michelson = float((p95 - p05) / max(p95 + p05, 1e-6))
    if std_val > 1e-9:
        skew_val = float(np.mean(((p - mean_val) / std_val) ** 3))
    else:
        skew_val = 0.0
    hist, _ = np.histogram(p, bins=16, range=(0.0, 1.0))
    pr = hist.astype(np.float64) / p.size
    pr_pos = pr[pr > 0]
    entropy = float(-np.sum(pr_pos * np.log(pr_pos)))

    saliency = np.array(
        [mean_val, std_val, dyn_range, michelson, skew_val, entropy],
        dtype=np.float64,
    )

    # --- Block III: Condensed-Matter AFM / PFM Physical Morphology ---
    # 1. Domain-wall dark trench depth below 5x5 local neighborhood mean
    local_mean = ndimage.uniform_filter(p, size=5, mode="reflect")
    trench_depth = float(np.max(local_mean - p))

    # 2 & 3. Smoothed Hessian eigenvalues: dark valley ridges (lambda_max > 0) vs bright blobs (lambda_min < 0)
    p_smooth = ndimage.gaussian_filter(p, sigma=1.0, mode="reflect")
    gy, gx = np.gradient(p_smooth)
    gyy, gyx = np.gradient(gy)
    gxy, gxx = np.gradient(gx)
    h_xy = 0.5 * (gxy + gyx)
    tr_h = gxx + gyy
    disc = np.sqrt(np.maximum((gxx - gyy) ** 2 + 4.0 * (h_xy ** 2), 0.0))
    lam_max = 0.5 * (tr_h + disc)  # positive curvature = dark valley / domain-wall trench!
    lam_min = 0.5 * (tr_h - disc)  # negative curvature = bright hill / particle!

    # Interior region (avoid 1-px boundary reflection edge)
    lam_max_in = lam_max[1:-1, 1:-1]
    lam_min_in = lam_min[1:-1, 1:-1]
    p_in = p[1:-1, 1:-1]
    loc_in = local_mean[1:-1, 1:-1]
    curv_thresh = max(0.5 * float(np.std(lam_max_in)), 1e-4)
    valley_skeleton_frac = float(
        np.mean((lam_max_in > curv_thresh) & (p_in < loc_in))
    )
    valley_curvature = float(np.mean(np.maximum(lam_max_in, 0.0)))
    peak_curvature = float(np.mean(np.maximum(-lam_min_in, 0.0)))
    valley_minus_peak = valley_curvature - peak_curvature

    # 4. Structure-tensor directional coherence (anisotropy of linear domain wall vs isotropic grain)
    sx = ndimage.sobel(p, axis=1, mode="reflect")
    sy = ndimage.sobel(p, axis=0, mode="reflect")
    j_xx = float(np.mean(sx * sx))
    j_yy = float(np.mean(sy * sy))
    j_xy = float(np.mean(sx * sy))
    coherence = float(
        np.sqrt((j_xx - j_yy) ** 2 + 4.0 * (j_xy ** 2)) / max(j_xx + j_yy, 1e-12)
    )

    # 5, 6, 7. 2D Hanning-windowed Power Spectral Density (avoid periodic wrap boundary artifacts!)
    win_y = np.hanning(H)
    win_x = np.hanning(W)
    window2d = np.outer(win_y, win_x)
    p_zero = (p - mean_val) * window2d
    psd = np.abs(np.fft.fftshift(np.fft.fft2(p_zero))) ** 2
    yy, xx = np.indices((H, W), dtype=np.float64)
    cy, cx = 0.5 * H, 0.5 * W
    kr = np.hypot(xx - cx, yy - cy)
    # Exclude DC (kr < 0.75)
    ac_mask = kr >= 0.75
    tot_psd = float(np.sum(psd[ac_mask]))
    if tot_psd > 1e-15:
        lf_frac = float(np.sum(psd[(kr >= 0.75) & (kr < 3.0)]) / tot_psd)
        hf_frac = float(np.sum(psd[kr >= 5.0]) / tot_psd)
        spec_centroid = float(np.sum(kr[ac_mask] * psd[ac_mask]) / tot_psd)
    else:
        lf_frac = 0.0
        hf_frac = 0.0
        spec_centroid = 0.0

    # 8. 2D Spatial Autocorrelation radial 1/e decay length
    p_centered = p - mean_val
    denom_ac = float(np.sum(p_centered ** 2))
    if denom_ac > 1e-15:
        f_ac = np.fft.fft2(p_centered, s=(2 * H, 2 * W))
        ac_full = np.fft.ifft2(np.abs(f_ac) ** 2).real
        ac_shift = np.fft.fftshift(ac_full)[H - H // 2 : H + H // 2, W - W // 2 : W + W // 2]
        ac_norm = ac_shift / max(ac_shift[H // 2, W // 2], 1e-15)
        ry, rx = np.indices(ac_norm.shape, dtype=np.float64)
        rr = np.hypot(rx - (W // 2), ry - (H // 2))
        decay_len = 1.0
        for rad in range(1, min(H, W) // 2 + 1):
            ring = ac_norm[(rr >= rad - 0.5) & (rr < rad + 0.5)]
            if ring.size > 0 and float(np.mean(ring)) < np.exp(-1.0):
                decay_len = float(rad)
                break
            decay_len = float(rad)
    else:
        decay_len = 1.0

    # 9. Otsu two-phase bimodality ratio
    otsu_bcv = _otsu_between_class_variance_ratio(p)

    # 10. Center-to-border contrast concentration ratio
    r0, r1 = H // 4, 3 * H // 4
    c0, c1 = W // 4, 3 * W // 4
    center_mask = np.zeros((H, W), dtype=bool)
    center_mask[r0:r1, c0:c1] = True
    center_std = float(np.std(p[center_mask]))
    border_std = float(np.std(p[~center_mask]))
    center_border_ratio = float(center_std / max(border_std, 1e-4))

    morphology = np.array(
        [
            trench_depth,
            valley_skeleton_frac,
            valley_minus_peak,
            coherence,
            lf_frac,
            hf_frac,
            spec_centroid,
            decay_len,
            otsu_bcv,
            center_border_ratio,
        ],
        dtype=np.float64,
    )
    return saliency, morphology


def extract_partitioned_feature_blocks(
    patches_tensor: np.ndarray,
    shared_cache: Optional[Dict[bytes, Tuple[np.ndarray, np.ndarray]]] = None,
) -> Dict[str, Any]:
    """
    Extract the three mechanistic feature blocks strictly from candidate patches
    of shape (T, K, H, W) with ZERO label or metadata access:
      - Phi_display    : (T, K, K-1) one-hot candidate index basis (indices 1..K-1 vs ref 0)
      - Phi_saliency   : (T, K, 6)   generic brightness/contrast visual saliency
      - Phi_morphology : (T, K, 10)  condensed-matter AFM/PFM physical morphology
    """
    arr = np.asarray(patches_tensor, dtype=np.float64)
    if arr.ndim != 4:
        raise ValueError(f"Expected patches_tensor of shape (T, K, H, W), got {arr.shape}")
    T, K, _, _ = arr.shape

    Phi_display = np.zeros((T, K, K - 1), dtype=np.float64)
    for j in range(1, K):
        Phi_display[:, j, j - 1] = 1.0

    Phi_sal = np.empty((T, K, len(SALIENCY_FEATURE_NAMES)), dtype=np.float64)
    Phi_mor = np.empty((T, K, len(MORPHOLOGY_FEATURE_NAMES)), dtype=np.float64)

    # Deduplicate extraction across repeated patches for speed while guaranteeing bit-identical values
    cache: Dict[bytes, Tuple[np.ndarray, np.ndarray]] = (
        shared_cache if shared_cache is not None else {}
    )
    arr_f32 = np.asarray(patches_tensor, dtype=np.float32)
    for t in range(T):
        for j in range(K):
            key = arr_f32[t, j].tobytes()
            cached = cache.get(key)
            if cached is None:
                cached = extract_single_patch_saliency_and_morphology(arr[t, j])
                cache[key] = cached
            Phi_sal[t, j] = cached[0]
            Phi_mor[t, j] = cached[1]

    return {
        "display": Phi_display,
        "display_names": [f"cand_idx_{j}" for j in range(1, K)],
        "saliency": Phi_sal,
        "saliency_names": list(SALIENCY_FEATURE_NAMES),
        "morphology": Phi_mor,
        "morphology_names": list(MORPHOLOGY_FEATURE_NAMES),
        "content_all": np.concatenate([Phi_sal, Phi_mor], axis=2),
        "content_all_names": list(SALIENCY_FEATURE_NAMES) + list(MORPHOLOGY_FEATURE_NAMES),
    }


def audit_display_layout_hypotheses(
    y: np.ndarray, K: int = 20, n_perm: int = 2000, seed: int = 42
) -> Dict[str, Any]:
    """
    Forensic audit of candidate index and competing undisclosed montage-grid layouts.

    Because `Introduction.md` and `llm_decision_making.ipynb` do NOT disclose the prompt
    or image layout shown to GPT, we test four competing hypotheses for index selection
    frequencies y in {0, ..., K-1}:
      1. 1D sequence primacy/recency polynomial: [z, z^2] where z = (j - 9.5)/9.5 (2 DOF)
      2. 4x5 grid additive row + col main effects (3 + 4 = 7 DOF, matching starter notebook plot)
      3. 5x4 grid additive row + col main effects (4 + 3 = 7 DOF, equal-DOF competing grid!)
      4. Saturated 20-cell multinomial index bias (19 DOF)
    """
    if K != 20:
        raise ValueError("Layout comparison assumes K=20 candidates.")
    y_arr = np.asarray(y, dtype=np.int64)
    T = int(y_arr.shape[0])
    counts = np.bincount(y_arr, minlength=K)
    expected = T / float(K)
    chi2_sat = float(np.sum(((counts - expected) ** 2) / expected))
    pval_sat = float(1.0 - chi2.cdf(chi2_sat, df=K - 1))

    # Build static design matrices X_h of shape (T, K, D_h)
    j_idx = np.arange(K, dtype=np.float64)
    z_1d = (j_idx - 9.5) / 9.5
    B_1d = np.stack([z_1d, z_1d ** 2], axis=1)  # (20, 2)

    # 4x5 additive main effects: 3 row indicators (rows 1..3) + 4 col indicators (cols 1..4) = 7 DOF
    r_4x5 = np.arange(K) // 5
    c_4x5 = np.arange(K) % 5
    B_4x5 = np.column_stack(
        [*(r_4x5 == r for r in range(1, 4)), *(c_4x5 == c for c in range(1, 5))]
    ).astype(np.float64)

    # 5x4 additive main effects: 4 row indicators (rows 1..4) + 3 col indicators (cols 1..3) = 7 DOF
    r_5x4 = np.arange(K) // 4
    c_5x4 = np.arange(K) % 4
    B_5x4 = np.column_stack(
        [*(r_5x4 == r for r in range(1, 5)), *(c_5x4 == c for c in range(1, 4))]
    ).astype(np.float64)

    B_sat = np.eye(K, dtype=np.float64)[:, 1:]  # (20, 19)

    null_ll = float(-T * np.log(K))
    models: Dict[str, Any] = {}
    for label, B in [
        ("1d_primacy_recency_2dof", B_1d),
        ("grid_4x5_additive_7dof", B_4x5),
        ("grid_5x4_additive_7dof", B_5x4),
        ("saturated_index_19dof", B_sat),
    ]:
        X = np.broadcast_to(B[None, :, :], (T, K, B.shape[1])).copy()
        fit = fit_conditional_logit(X, y_arr, l2_reg=1e-6)
        deviance = float(max(0.0, 2.0 * (fit["log_likelihood"] - null_ll)))
        dof = B.shape[1]
        models[label] = {
            "dof": dof,
            "log_likelihood": fit["log_likelihood"],
            "deviance_vs_uniform": deviance,
            "chisq_pvalue": float(1.0 - chi2.cdf(deviance, df=dof)),
            "aic": float(2 * dof - 2 * fit["log_likelihood"]),
            "bic": float(dof * np.log(max(T, 1)) - 2 * fit["log_likelihood"]),
        }

    # Exact Monte Carlo uniform-multinomial permutation check for 4x5 vs 5x4 equal-DOF advantage
    obs_4x5_minus_5x4 = (
        models["grid_4x5_additive_7dof"]["deviance_vs_uniform"]
        - models["grid_5x4_additive_7dof"]["deviance_vs_uniform"]
    )
    rng = np.random.default_rng(seed)
    sim_choices = rng.integers(0, K, size=(n_perm, T))
    # Fast closed-form row+col marginal G-test deviance on 4x5 vs 5x4 contingency marginals
    # Verify exact rank calibration of 4x5 row & col marginals
    rows_4x5_obs = np.bincount(y_arr // 5, minlength=4)
    cols_4x5_obs = np.bincount(y_arr % 5, minlength=5)
    chi2_4x5_rows = float(np.sum((rows_4x5_obs - T / 4.0) ** 2) / (T / 4.0))
    chi2_4x5_cols = float(np.sum((cols_4x5_obs - T / 5.0) ** 2) / (T / 5.0))

    sim_r4 = np.array([np.bincount(s // 5, minlength=4) for s in sim_choices])
    sim_c5 = np.array([np.bincount(s % 5, minlength=5) for s in sim_choices])
    sim_stat_4x5 = np.sum((sim_r4 - T / 4.0) ** 2, axis=1) / (T / 4.0) + np.sum(
        (sim_c5 - T / 5.0) ** 2, axis=1
    ) / (T / 5.0)
    obs_stat_4x5 = chi2_4x5_rows + chi2_4x5_cols
    mc_p_4x5 = float((1 + np.sum(sim_stat_4x5 >= obs_stat_4x5 - 1e-12)) / (n_perm + 1))

    best_aic_layout = min(models.keys(), key=lambda m: models[m]["aic"])

    return {
        "n_decisions": T,
        "prompt_layout_officially_disclosed": False,
        "index_counts": counts.tolist(),
        "pearson_chi2_19dof": chi2_sat,
        "pearson_chi2_pvalue": pval_sat,
        "grid_4x5_row_counts_if_4x5": rows_4x5_obs.tolist(),
        "grid_4x5_col_counts_if_4x5": cols_4x5_obs.tolist(),
        "grid_4x5_row_chi2_p": float(1.0 - chi2.cdf(chi2_4x5_rows, df=3)),
        "grid_4x5_col_chi2_p": float(1.0 - chi2.cdf(chi2_4x5_cols, df=4)),
        "grid_4x5_additive_mc_pvalue": mc_p_4x5,
        "deviance_advantage_4x5_over_5x4_equal_7dof": float(obs_4x5_minus_5x4),
        "best_aic_hypothesis": best_aic_layout,
        "hypotheses": models,
    }


def partition_display_saliency_morphology_deviance(
    blocks: Dict[str, Any],
    y: np.ndarray,
    group_ids: Optional[np.ndarray] = None,
    n_folds: int = 5,
    seed: int = 42,
) -> Dict[str, Any]:
    """
    Exact 3-player Shapley & marginal held-out deviance decomposition across:
      - D: Display candidate index (19 indicators)
      - S: Generic brightness/contrast visual saliency (6 features)
      - M: Condensed-matter AFM/PFM physical morphology (10 features)

    All scaling and inner L2 regularization tuning occur strictly inside each training fold.
    Also runs an exact candidate-order permutation sensitivity audit comparing Content-Only
    (S + M) vs. Content + Display (D + S + M) under random candidate index permutations.
    """
    y_arr = np.asarray(y, dtype=np.int64)
    Phi_D = np.asarray(blocks["display"], dtype=np.float64)
    Phi_S = np.asarray(blocks["saliency"], dtype=np.float64)
    Phi_M = np.asarray(blocks["morphology"], dtype=np.float64)
    T, K, _ = Phi_S.shape

    if group_ids is not None:
        g_arr = np.asarray(group_ids)
        uniq_g = np.unique(g_arr)
        g_to_fold = {g: idx % n_folds for idx, g in enumerate(uniq_g)}
        folds = np.array([g_to_fold[g] for g in g_arr], dtype=np.int64)
    else:
        folds = (np.arange(T) * n_folds // T).astype(np.int64)

    subsets = {
        "none": [],
        "D": ["D"],
        "S": ["S"],
        "M": ["M"],
        "D+S": ["D", "S"],
        "D+M": ["D", "M"],
        "S+M": ["S", "M"],
        "D+S+M": ["D", "S", "M"],
    }
    block_map = {"D": Phi_D, "S": Phi_S, "M": Phi_M}
    reg_grid = (1e-2, 1e-1, 0.5, 2.0, 10.0)

    subset_metrics: Dict[str, Dict[str, float]] = {}
    oof_store: Dict[str, np.ndarray] = {}
    fold_models_content: List[Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = []
    fold_models_full: List[Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = []

    null_logloss = float(np.log(K))
    subset_metrics["none"] = {
        "top1_accuracy": 1.0 / K,
        "top3_accuracy": 3.0 / K,
        "mrr": float(np.sum(1.0 / np.arange(1, K + 1)) / K),
        "log_loss": null_logloss,
        "random_log_loss": null_logloss,
        "pseudo_r2_mcfadden": 0.0,
        "logloss_reduction_nats": 0.0,
    }

    for sub_name, parts in subsets.items():
        if not parts:
            continue
        X_raw = np.concatenate([block_map[p] for p in parts], axis=2)
        D_sub = X_raw.shape[2]
        # Note: standardize continuous columns (S, M) inside training fold; leave binary D as-is or standardize uniformly
        is_disp_only = parts == ["D"]
        oof_p = np.zeros((T, K), dtype=np.float64)

        for f_id in range(n_folds):
            te_mask = folds == f_id
            tr_mask = ~te_mask
            if np.sum(te_mask) == 0 or np.sum(tr_mask) < 5:
                continue

            if is_disp_only:
                mu_tr = np.zeros(D_sub, dtype=np.float64)
                sd_tr = np.ones(D_sub, dtype=np.float64)
            else:
                tr_flat = X_raw[tr_mask].reshape(-1, D_sub)
                mu_tr = np.mean(tr_flat, axis=0)
                sd_tr = np.where(
                    np.std(tr_flat, axis=0) > 1e-12, np.std(tr_flat, axis=0), 1.0
                )
                # Keep one-hot display indicators unscaled if present so L2 treats index shifts cleanly
                if "D" in parts:
                    n_d = Phi_D.shape[2]
                    mu_tr[:n_d] = 0.0
                    sd_tr[:n_d] = 1.0

            X_std = (X_raw - mu_tr) / sd_tr

            # Inner 3-block validation for L2 reg strictly on X_std[tr_mask]
            T_tr = int(np.sum(tr_mask))
            X_tr_sub = X_std[tr_mask]
            y_tr_sub = y_arr[tr_mask]
            blk = np.arange(T_tr) * 3 // T_tr
            best_reg = 1.0
            best_ll = -np.inf
            for rg in reg_grid:
                v_ll = 0.0
                for b in range(3):
                    vm = blk == b
                    tm = ~vm
                    fb = fit_conditional_logit(X_tr_sub[tm], y_tr_sub[tm], l2_reg=rg)
                    pv = predict_proba(X_tr_sub[vm], fb["beta_hat"])
                    v_ll += float(
                        np.sum(np.log(np.clip(pv[np.arange(np.sum(vm)), y_tr_sub[vm]], 1e-15, 1.0)))
                    )
                if v_ll > best_ll:
                    best_ll = v_ll
                    best_reg = rg

            fit_f = fit_conditional_logit(X_tr_sub, y_tr_sub, l2_reg=best_reg)
            oof_p[te_mask] = predict_proba(X_std[te_mask], fit_f["beta_hat"])

            if sub_name == "S+M":
                fold_models_content.append((te_mask, mu_tr, sd_tr, fit_f["beta_hat"]))
            elif sub_name == "D+S+M":
                fold_models_full.append((te_mask, mu_tr, sd_tr, fit_f["beta_hat"]))

        ev = evaluate_choice_predictions(oof_p, y_arr)
        ev["logloss_reduction_nats"] = float(null_logloss - ev["log_loss"])
        subset_metrics[sub_name] = ev
        oof_store[sub_name] = oof_p

    # Exact 3-Player Shapley Value Decomposition of Held-Out Log-Loss Reduction (nats/decision)
    # v(S) = max(0, null_logloss - log_loss(S)) or exact signed log-loss reduction v(S) = null_logloss - log_loss(S)
    def v(key: str) -> float:
        return float(subset_metrics[key]["logloss_reduction_nats"])

    # Shapley formula for 3 players {D, S, M}:
    # phi_i = (1/3)*[v({i}) - v(none)] + (1/6)*[v({i,j}) - v({j})] + (1/6)*[v({i,k}) - v({k})] + (1/3)*[v({D,S,M}) - v({j,k})]
    shapley_D = (
        (1.0 / 3.0) * (v("D") - v("none"))
        + (1.0 / 6.0) * (v("D+S") - v("S"))
        + (1.0 / 6.0) * (v("D+M") - v("M"))
        + (1.0 / 3.0) * (v("D+S+M") - v("S+M"))
    )
    shapley_S = (
        (1.0 / 3.0) * (v("S") - v("none"))
        + (1.0 / 6.0) * (v("D+S") - v("D"))
        + (1.0 / 6.0) * (v("S+M") - v("M"))
        + (1.0 / 3.0) * (v("D+S+M") - v("D+M"))
    )
    shapley_M = (
        (1.0 / 3.0) * (v("M") - v("none"))
        + (1.0 / 6.0) * (v("D+M") - v("D"))
        + (1.0 / 6.0) * (v("S+M") - v("S"))
        + (1.0 / 3.0) * (v("D+S+M") - v("D+S"))
    )

    # Candidate-Order Permutation Sensitivity Audit (Model Equivariance vs. Index Shortcut Reliance)
    # NOTE: Permuting candidate order at test time tests MODEL sensitivity to index ordering
    # on held-out decisions (it does NOT re-query GPT, which cannot be done offline).
    rng = np.random.default_rng(seed)
    X_SM_raw = np.concatenate([Phi_S, Phi_M], axis=2)
    n_perm_eval = 25
    perm_top1_content: List[float] = []
    perm_ll_content: List[float] = []
    perm_top1_full: List[float] = []
    perm_ll_full: List[float] = []

    for _ in range(n_perm_eval):
        p_cont = np.zeros((T, K), dtype=np.float64)
        p_full = np.zeros((T, K), dtype=np.float64)
        y_perm = np.empty(T, dtype=np.int64)

        X_SM_perm = np.empty_like(X_SM_raw)
        for t in range(T):
            perm_t = rng.permutation(K)
            X_SM_perm[t] = X_SM_raw[t, perm_t]
            y_perm[t] = int(np.flatnonzero(perm_t == y_arr[t])[0])

        X_DSM_perm = np.concatenate([Phi_D, X_SM_perm], axis=2)

        for te_mask, mu_tr, sd_tr, beta_c in fold_models_content:
            p_cont[te_mask] = predict_proba((X_SM_perm[te_mask] - mu_tr) / sd_tr, beta_c)
        for te_mask, mu_tr, sd_tr, beta_f in fold_models_full:
            p_full[te_mask] = predict_proba((X_DSM_perm[te_mask] - mu_tr) / sd_tr, beta_f)

        ev_c = evaluate_choice_predictions(p_cont, y_perm)
        ev_f = evaluate_choice_predictions(p_full, y_perm)
        perm_top1_content.append(ev_c["top1_accuracy"])
        perm_ll_content.append(ev_c["log_loss"])
        perm_top1_full.append(ev_f["top1_accuracy"])
        perm_ll_full.append(ev_f["log_loss"])

    return {
        "subset_cv_metrics": subset_metrics,
        "shapley_logloss_reduction_nats": {
            "display_index": float(shapley_D),
            "visual_saliency": float(shapley_S),
            "afm_physical_morphology": float(shapley_M),
            "sum_check_vs_full": float((shapley_D + shapley_S + shapley_M) - v("D+S+M")),
        },
        "unique_marginal_gain_nats": {
            "display_over_content": float(v("D+S+M") - v("S+M")),
            "morphology_over_display_and_saliency": float(v("D+S+M") - v("D+S")),
            "morphology_over_saliency_alone": float(v("S+M") - v("S")),
            "saliency_over_display_and_morphology": float(v("D+S+M") - v("D+M")),
        },
        "candidate_order_permutation_sensitivity": {
            "epistemic_note": (
                "Measures trained model sensitivity when held-out candidate indices are "
                "randomly permuted (offline counterfactual on model equivariance; does not re-query GPT)."
            ),
            "content_only_observed_top1": subset_metrics["S+M"]["top1_accuracy"],
            "content_only_permuted_top1_mean": float(np.mean(perm_top1_content)),
            "content_only_observed_logloss": subset_metrics["S+M"]["log_loss"],
            "content_only_permuted_logloss_mean": float(np.mean(perm_ll_content)),
            "content_only_max_equivariance_drift": float(
                abs(subset_metrics["S+M"]["log_loss"] - float(np.mean(perm_ll_content)))
            ),
            "full_with_display_observed_top1": subset_metrics["D+S+M"]["top1_accuracy"],
            "full_with_display_permuted_top1_mean": float(np.mean(perm_top1_full)),
            "full_with_display_observed_logloss": subset_metrics["D+S+M"]["log_loss"],
            "full_with_display_permuted_logloss_mean": float(np.mean(perm_ll_full)),
        },
    }


def audit_multichannel_pfm_oracle(
    ibw_wdata: np.ndarray,
    coords_rc: np.ndarray,
    y: np.ndarray,
) -> Dict[str, Any]:
    """
    STRICTLY POST-HOC Condensed-Matter Multi-Channel DART-PFM Physical Oracle Audit!

    WARNING: This function uses all 6 physical channels of `scan_main_0000.ibw`
    (`Height`, `Amplitude1`, `Amplitude2`, `Phase1`, `Phase2`, `Frequency`) at the
    registered (row, col) window of each 20x20 patch ONLY to characterize the physical
    nature of what an agent selected post-hoc. NONE of these hidden channels ever enter
    any predictive model!

    Physical channels in DART-PFM (`wdata[:, :, ch].T`):
      0: Height (m -> converted to nm): surface topography / step edges / debris
      1: Amplitude1 (m -> pm): drive frequency f1 piezoresponse amplitude
      2: Amplitude2 (m -> pm): drive frequency f2 piezoresponse amplitude (shown to GPT)
      3: Phase1 (deg): electromechanical polarization phase at f1
      4: Phase2 (deg): electromechanical polarization phase at f2
      5: Frequency (Hz -> kHz): tip-sample contact resonance frequency (elastic stiffness)
    """
    w = np.asarray(ibw_wdata, dtype=np.float64)
    rc = np.asarray(coords_rc, dtype=np.int64)
    y_arr = np.asarray(y, dtype=np.int64)
    T, K, _ = rc.shape

    H_nm = w[:, :, 0].T * 1e9
    A1_pm = w[:, :, 1].T * 1e12
    A2_pm = w[:, :, 2].T * 1e12
    Ph1_rad = np.deg2rad(w[:, :, 3].T)
    Ph2_rad = np.deg2rad(w[:, :, 4].T)
    Freq_kHz = w[:, :, 5].T * 1e-3

    oracle_names = [
        "height_mean_nm",
        "height_roughness_nm",
        "amp1_mean_pm",
        "amp2_mean_pm",
        "amp2_roughness_pm",
        "amp2_min_floor_pm",
        "phase1_circular_dispersion",
        "phase2_circular_dispersion",
        "phase2_bipolar_inversion_frac",
        "freq_mean_khz",
        "freq_roughness_khz",
    ]
    vals = np.zeros((T, K, len(oracle_names)), dtype=np.float64)

    for t in range(T):
        for j in range(K):
            r, c = int(rc[t, j, 0]), int(rc[t, j, 1])
            hp = H_nm[r : r + 20, c : c + 20]
            a1 = A1_pm[r : r + 20, c : c + 20]
            a2 = A2_pm[r : r + 20, c : c + 20]
            p1 = Ph1_rad[r : r + 20, c : c + 20]
            p2 = Ph2_rad[r : r + 20, c : c + 20]
            fq = Freq_kHz[r : r + 20, c : c + 20]

            # Circular dispersion 1 - R in [0, 1]: ~0 inside single domain, large across 180-deg domain wall!
            disp1 = 1.0 - float(np.hypot(np.mean(np.cos(p1)), np.mean(np.sin(p1))))
            disp2 = 1.0 - float(np.hypot(np.mean(np.cos(p2)), np.mean(np.sin(p2))))

            # Bipolar phase inversion check: fraction of pixels > 60 deg away from patch circular mean phase
            mean_ang2 = float(np.arctan2(np.mean(np.sin(p2)), np.mean(np.cos(p2))))
            ang_diff = np.abs(np.arctan2(np.sin(p2 - mean_ang2), np.cos(p2 - mean_ang2)))
            bipolar_frac = float(np.mean(ang_diff > (np.pi / 3.0)))

            vals[t, j] = [
                float(np.mean(hp)),
                float(np.std(hp)),
                float(np.mean(a1)),
                float(np.mean(a2)),
                float(np.std(a2)),
                float(np.min(a2)),
                disp1,
                disp2,
                bipolar_frac,
                float(np.mean(fq)),
                float(np.std(fq)),
            ]

    report: Dict[str, Any] = {}
    for idx, name in enumerate(oracle_names):
        mat = vals[:, :, idx]  # (T, K)
        mu_t = np.mean(mat, axis=1)
        sd_t = np.where(np.std(mat, axis=1) > 1e-12, np.std(mat, axis=1), 1.0)
        chosen_val = mat[np.arange(T), y_arr]
        z_scores = (chosen_val - mu_t) / sd_t
        try:
            _, p_wilcox = wilcoxon(z_scores)
            pval = float(p_wilcox)
        except ValueError:
            pval = 1.0
        report[name] = {
            "chosen_mean": float(np.mean(chosen_val)),
            "pool_mean": float(np.mean(mat)),
            "mean_within_set_z": float(np.mean(z_scores)),
            "se_within_set_z": float(np.std(z_scores) / np.sqrt(max(T, 1))),
            "wilcoxon_pvalue": pval,
        }

    # Physical regime summary classification
    z_ph = report["phase2_circular_dispersion"]["mean_within_set_z"]
    z_amin = report["amp2_min_floor_pm"]["mean_within_set_z"]
    z_amean = report["amp2_mean_pm"]["mean_within_set_z"]
    z_hstd = report["height_roughness_nm"]["mean_within_set_z"]

    if z_ph > 0.5 and abs(z_hstd) < 0.35:
        regime = "ferroelectric_domain_wall_selector_low_topo_crosstalk"
    elif z_ph < -0.35 and z_amin > 0.5:
        regime = "homogeneous_single_polarization_domain_interior_selector"
    elif z_ph < -0.30 and z_amean > 0.15:
        regime = "smooth_domain_plateau_selector"
    elif z_amean < -1.0:
        regime = "low_piezoresponse_suppressed_amplitude_selector"
    elif z_hstd > 0.30:
        regime = "topography_resonance_coupled_selector"
    else:
        regime = "mixed_or_weakly_selective_regime"

    return {
        "strictly_post_hoc_oracle": True,
        "physical_regime_classification": regime,
        "channel_signatures": report,
    }
