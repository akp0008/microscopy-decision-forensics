#!/usr/bin/env python3
"""Physics-informed AFM patch feature extraction and collinearity audit.

Anti-leakage guarantee:
- Every descriptor in `extract_patch_features(patch)` is a pure deterministic function
  of a single 20x20 candidate patch (never using labels, selected_patch, position, or scores).
- Candidate-set-relative transforms (`compute_relative_features`) operate strictly within
  the K=20 candidates of a single step using only candidate descriptors.
- Also extracts a scale-invariant (`per_patch_norm`) feature suite after independent
  per-patch [0, 1] min-max scaling to forensically test whether GPT observed fixed
  global vmin/vmax rendering or matplotlib default per-subplot autoscaling.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.ndimage import gaussian_filter, label, sobel, uniform_filter
from scipy.spatial.distance import squareform
from scipy.stats import kurtosis, rankdata, skew
from skimage.feature import graycomatrix, graycoprops
from skimage.filters import threshold_otsu
from skimage.measure import euler_number

from src.forensics.io import ALL_TRACE_IDS, CORE_RESULTS_DIR, GPT_TRACE_IDS, load_all_traces, norm01

# Precompute static 20x20 spatial geometry masks & FFT grids
_PATCH_SIZE = 20
_YY, _XX = np.mgrid[0:_PATCH_SIZE, 0:_PATCH_SIZE]
_CY = (_PATCH_SIZE - 1) / 2.0
_CX = (_PATCH_SIZE - 1) / 2.0
_RR = np.sqrt((_YY - _CY) ** 2 + (_XX - _CX) ** 2)
_MAX_R = float(np.max(_RR))
_CENTER_MASK = _RR <= 5.0
_BORDER_MASK = _RR > 5.0

_HANN_1D = np.hanning(_PATCH_SIZE)
_HANN_2D = np.outer(_HANN_1D, _HANN_1D)
_FY = np.fft.fftfreq(_PATCH_SIZE)
_FX = np.fft.fftfreq(_PATCH_SIZE)
_KFY, _KFX = np.meshgrid(_FY, _FX, indexing="ij")
_KR = np.sqrt(_KFY ** 2 + _KFX ** 2)
_KR_NONZERO = _KR > 1e-12
_PSD_LOW_MASK = (_KR > 1e-12) & (_KR <= 0.12)
_PSD_MID_MASK = (_KR > 0.12) & (_KR <= 0.25)
_PSD_HIGH_MASK = (_KR > 0.25) & (_KR <= 0.50 + 1e-9)

# Radial integer-ish frequency bins for PSD power-law slope and peak wavelength
_RADIAL_EDGES = np.linspace(0.05, 0.50, 10)  # 9 radial annuli

# Autocorrelation radial grid (lags 0..9)
_LAG_Y = np.fft.fftfreq(_PATCH_SIZE) * _PATCH_SIZE
_LAG_X = np.fft.fftfreq(_PATCH_SIZE) * _PATCH_SIZE
_LY, _LX = np.meshgrid(_LAG_Y, _LAG_X, indexing="ij")
_LAG_R = np.sqrt(_LY ** 2 + _LX ** 2)
_LAG_BINS = np.arange(0, 11)  # r = 0, 1, ..., 9


FEATURE_GROUPS: dict[str, list[str]] = {
    "intensity": [
        "int_mean",
        "int_median",
        "int_p05",
        "int_p95",
        "int_min",
        "int_max",
        "int_iqr",
        "int_p95_p05",
        "int_skew",
        "int_kurt",
        "int_frac_dark",
        "int_frac_bright",
    ],
    "roughness_contrast": [
        "rough_rq",
        "rough_ra",
        "rough_rz",
        "contrast_michelson",
        "contrast_rms_norm",
    ],
    "gradient_edge": [
        "grad_mean",
        "grad_p90",
        "grad_max",
        "grad_std",
        "grad_edge_density_abs",
        "grad_edge_density_rel",
        "grad_to_std_ratio",
    ],
    "curvature_hessian": [
        "curv_laplacian_energy",
        "curv_laplacian_mean",
        "hess_ridge_index",
        "hess_valley_energy",
        "hess_ridge_energy",
        "hess_blob_index",
        "hess_mean_curv_abs",
        "hess_gauss_curv_abs",
        "hess_saddle_frac",
    ],
    "entropy_texture": [
        "tex_shannon_entropy_global",
        "tex_shannon_entropy_norm",
        "glcm_contrast",
        "glcm_homogeneity",
        "glcm_dissimilarity",
        "glcm_energy",
        "tex_local_var_mean",
        "tex_local_var_entropy",
    ],
    "frequency_psd": [
        "psd_low_frac",
        "psd_mid_frac",
        "psd_high_frac",
        "psd_spectral_centroid",
        "psd_powerlaw_slope",
        "psd_dominant_wavelength",
        "psd_log_ac_power",
    ],
    "morphology_scale": [
        "morph_otsu_thresh",
        "morph_otsu_sep",
        "morph_fg_frac",
        "morph_domain_count",
        "morph_euler",
        "morph_max_cc_frac",
        "morph_mean_cc_frac",
        "morph_perimeter_density",
        "morph_autocorr_len",
    ],
    "anisotropy": [
        "aniso_coherence",
        "aniso_orient_cos2",
        "aniso_orient_sin2",
    ],
    "spatial_arrangement": [
        "spat_center_minus_border_int",
        "spat_center_to_border_grad",
        "spat_center_to_border_std",
        "spat_radial_peak_conc",
        "spat_com_offset",
        "spat_dev_com_offset",
    ],
}

FEATURE_NAMES: list[str] = [f for grp in FEATURE_GROUPS.values() for f in grp]

# Simple generic saliency/contrast subset (used for ablation: Saliency vs Full AFM morphology)
SIMPLE_SALIENCY_FEATURES: list[str] = [
    "int_mean",
    "int_p05",
    "int_p95",
    "rough_rq",
    "rough_rz",
    "contrast_michelson",
    "contrast_rms_norm",
    "grad_mean",
]

# Scale-invariant subset (non-degenerate when computed on per-patch [0, 1] min-max scaled patches)
SCALE_INVARIANT_EXCLUSIONS = {"int_min", "int_max", "rough_rz", "contrast_michelson"}
SCALE_INVARIANT_FEATURE_NAMES: list[str] = [
    f for f in FEATURE_NAMES if f not in SCALE_INVARIANT_EXCLUSIONS
]


def _shannon_entropy(values: np.ndarray, bins: int, vrange: tuple[float, float]) -> float:
    hist, _ = np.histogram(values, bins=bins, range=vrange)
    total = hist.sum()
    if total == 0:
        return 0.0
    p = hist[hist > 0].astype(np.float64) / float(total)
    return float(-np.sum(p * np.log2(p)))


def extract_patch_features(patch: np.ndarray) -> np.ndarray:
    """Extract all 66 physics-informed AFM descriptors from a single 20x20 patch."""
    p = np.asarray(patch, dtype=np.float64)
    if p.shape != (_PATCH_SIZE, _PATCH_SIZE):
        raise ValueError(f"Expected patch shape ({_PATCH_SIZE}, {_PATCH_SIZE}), got {p.shape}")

    eps = 1e-8
    flat = p.ravel()

    # 1. Intensity & robust quantiles
    mu = float(np.mean(flat))
    p05, p25, med, p75, p95 = [float(x) for x in np.percentile(flat, [5, 25, 50, 75, 95])]
    pmin = float(np.min(flat))
    pmax = float(np.max(flat))
    iqr = p75 - p25
    p95_p05 = p95 - p05
    rq = float(np.std(flat))
    if rq > 1e-12:
        sk = float(skew(flat, bias=False))
        ku = float(kurtosis(flat, fisher=True, bias=False))
    else:
        sk = 0.0
        ku = 0.0
    frac_dark = float(np.mean(flat < 0.15))
    frac_bright = float(np.mean(flat > 0.55))

    # 2. Roughness & contrast
    ra = float(np.mean(np.abs(flat - mu)))
    rz = pmax - pmin
    michelson = rz / (pmax + pmin + eps)
    rms_norm = rq / (abs(mu) + eps)

    # 3. Gradient & edge content (Sobel normalized by 8 -> pixel-step derivative scale)
    gx = sobel(p, axis=1, mode="reflect") / 8.0
    gy = sobel(p, axis=0, mode="reflect") / 8.0
    gmag = np.hypot(gx, gy)
    gmag_int = gmag[1:-1, 1:-1]
    grad_mean = float(np.mean(gmag_int))
    grad_p90 = float(np.percentile(gmag_int, 90))
    grad_max = float(np.max(gmag_int))
    grad_std = float(np.std(gmag_int))
    grad_edge_abs = float(np.mean(gmag_int > 0.04))
    grad_edge_rel = float(np.mean(gmag_int > (grad_mean + grad_std)))
    grad_to_std = grad_mean / (rq + 1e-4)

    # 4. Curvature & 2nd derivatives (Laplacian + smoothed Hessian eigenvalues)
    lap = (
        p[:-2, 1:-1] + p[2:, 1:-1] + p[1:-1, :-2] + p[1:-1, 2:] - 4.0 * p[1:-1, 1:-1]
    )
    lap_energy = float(np.sqrt(np.mean(lap ** 2)))
    lap_mean = float(np.mean(lap))

    ps = gaussian_filter(p, sigma=1.0, mode="reflect")
    iy, ix = np.gradient(ps)
    iyy, iyx = np.gradient(iy)
    ixy, ixx = np.gradient(ix)
    # Interior only to eliminate boundary artifacts
    hxx = ixx[2:-2, 2:-2]
    hyy = iyy[2:-2, 2:-2]
    hxy = 0.5 * (ixy[2:-2, 2:-2] + iyx[2:-2, 2:-2])
    tr = hxx + hyy
    disc = np.sqrt(np.maximum((hxx - hyy) ** 2 + 4.0 * hxy ** 2, 0.0))
    ev_a = 0.5 * (tr + disc)
    ev_b = 0.5 * (tr - disc)
    # Order by magnitude |l1| >= |l2|
    swap = np.abs(ev_b) > np.abs(ev_a)
    l1 = np.where(swap, ev_b, ev_a)
    l2 = np.where(swap, ev_a, ev_b)
    abs_l1 = np.abs(l1)
    abs_l2 = np.abs(l2)
    hess_ridge_idx = float(np.mean((abs_l1 - abs_l2) / (abs_l1 + abs_l2 + 1e-6)))
    hess_valley_energy = float(np.mean(np.maximum(l1, 0.0)))
    hess_ridge_energy = float(np.mean(np.maximum(-l1, 0.0)))
    hess_blob_idx = float(np.mean(abs_l2 / (abs_l1 + 1e-6)))
    hess_mean_curv_abs = float(np.mean(0.5 * np.abs(l1 + l2)))
    hess_gauss_curv_abs = float(np.mean(np.sqrt(np.abs(l1 * l2))))
    hess_saddle_frac = float(np.mean((l1 * l2) < 0.0))

    # 5. Entropy & texture
    p_norm = norm01(p)
    ent_global = _shannon_entropy(np.clip(flat, 0.0, 1.0), bins=16, vrange=(0.0, 1.0))
    ent_norm = _shannon_entropy(p_norm.ravel(), bins=16, vrange=(0.0, 1.0))

    q16 = np.clip(np.floor(p * 16.0), 0, 15).astype(np.uint8)
    glcm = graycomatrix(
        q16,
        distances=[1],
        angles=[0.0, np.pi / 4.0, np.pi / 2.0, 3.0 * np.pi / 4.0],
        levels=16,
        symmetric=True,
        normed=True,
    )
    glcm_contrast = float(np.mean(graycoprops(glcm, "contrast")))
    glcm_homogeneity = float(np.mean(graycoprops(glcm, "homogeneity")))
    glcm_dissimilarity = float(np.mean(graycoprops(glcm, "dissimilarity")))
    glcm_energy = float(np.mean(graycoprops(glcm, "energy")))

    loc_mu = uniform_filter(p, size=3, mode="reflect")
    loc_mu2 = uniform_filter(p ** 2, size=3, mode="reflect")
    loc_var = np.maximum(loc_mu2 - loc_mu ** 2, 0.0)
    loc_var_mean = float(np.mean(loc_var))
    lv_max = float(np.max(loc_var))
    if lv_max > 1e-12:
        loc_var_ent = _shannon_entropy(loc_var.ravel() / lv_max, bins=16, vrange=(0.0, 1.0))
    else:
        loc_var_ent = 0.0

    # 6. Spatial frequency / 2D PSD
    p_win = (p - mu) * _HANN_2D
    fft2 = np.fft.fft2(p_win)
    psd = np.abs(fft2) ** 2
    ac_power = float(np.sum(psd[_KR_NONZERO]))
    if ac_power > 1e-15:
        psd_low = float(np.sum(psd[_PSD_LOW_MASK]) / ac_power)
        psd_mid = float(np.sum(psd[_PSD_MID_MASK]) / ac_power)
        psd_high = float(np.sum(psd[_PSD_HIGH_MASK]) / ac_power)
        spec_centroid = float(np.sum(_KR[_KR_NONZERO] * psd[_KR_NONZERO]) / ac_power)
        # Radially averaged spectrum for power-law slope and peak wavelength
        rad_k = []
        rad_p = []
        for b in range(len(_RADIAL_EDGES) - 1):
            mask = (_KR >= _RADIAL_EDGES[b]) & (_KR < _RADIAL_EDGES[b + 1])
            if np.any(mask):
                mp = float(np.mean(psd[mask]))
                if mp > 1e-18:
                    rad_k.append(0.5 * (_RADIAL_EDGES[b] + _RADIAL_EDGES[b + 1]))
                    rad_p.append(mp)
        if len(rad_k) >= 3:
            lk = np.log(np.array(rad_k))
            lp = np.log(np.array(rad_p))
            slope = float(np.polyfit(lk, lp, 1)[0])
            peak_k = float(rad_k[int(np.argmax(rad_p))])
            dom_wl = 1.0 / peak_k
        else:
            slope = 0.0
            dom_wl = float(_PATCH_SIZE)
    else:
        psd_low, psd_mid, psd_high = 0.0, 0.0, 0.0
        spec_centroid = 0.0
        slope = 0.0
        dom_wl = float(_PATCH_SIZE)
    psd_log_ac = float(np.log1p(ac_power))

    # 7. Morphological organization & scale
    if rz > 1e-10:
        otsu_t = float(threshold_otsu(p))
        bw = p >= otsu_t
        fg_frac = float(np.mean(bw))
        if 0.0 < fg_frac < 1.0:
            mu_fg = float(np.mean(p[bw]))
            mu_bg = float(np.mean(p[~bw]))
            var_between = fg_frac * (1.0 - fg_frac) * ((mu_fg - mu_bg) ** 2)
            otsu_sep = float(var_between / (rq ** 2 + 1e-12))
        else:
            otsu_sep = 0.0
        lbl_fg, n_fg = label(bw)
        _, n_bg = label(~bw)
        domain_count = float(n_fg + n_bg)
        euler_val = float(euler_number(bw, connectivity=1))
        if n_fg > 0:
            sizes = np.bincount(lbl_fg.ravel())[1:]
            max_cc_frac = float(np.max(sizes) / (_PATCH_SIZE * _PATCH_SIZE))
            mean_cc_frac = float(np.mean(sizes) / (_PATCH_SIZE * _PATCH_SIZE))
        else:
            max_cc_frac = 0.0
            mean_cc_frac = 0.0
        perim = float(
            np.sum(bw[:, 1:] != bw[:, :-1]) + np.sum(bw[1:, :] != bw[:-1, :])
        ) / (_PATCH_SIZE * _PATCH_SIZE)
    else:
        otsu_t = mu
        otsu_sep = 0.0
        fg_frac = 0.5
        domain_count = 1.0
        euler_val = 1.0
        max_cc_frac = 1.0
        mean_cc_frac = 1.0
        perim = 0.0

    # 2D autocorrelation decay length (1/e crossing)
    if rq > 1e-10:
        f0 = np.fft.fft2(p - mu)
        ac2d = np.real(np.fft.ifft2(np.abs(f0) ** 2))
        ac2d /= max(float(ac2d[0, 0]), 1e-15)
        r_vals = []
        c_vals = []
        for r_int in range(0, 10):
            m = (_LAG_R >= max(0.0, r_int - 0.5)) & (_LAG_R < r_int + 0.5)
            if np.any(m):
                r_vals.append(float(r_int))
                c_vals.append(float(np.mean(ac2d[m])))
        ac_len = 10.0
        thresh = 1.0 / np.e
        for idx in range(1, len(c_vals)):
            if c_vals[idx] <= thresh:
                c0, c1 = c_vals[idx - 1], c_vals[idx]
                frac = (c0 - thresh) / max(c0 - c1, 1e-12)
                ac_len = float(r_vals[idx - 1] + np.clip(frac, 0.0, 1.0))
                break
    else:
        ac_len = 10.0

    # 8. Anisotropy (Structure tensor on interior gradients)
    gx_i = gx[1:-1, 1:-1]
    gy_i = gy[1:-1, 1:-1]
    jxx = float(np.mean(gx_i * gx_i))
    jyy = float(np.mean(gy_i * gy_i))
    jxy = float(np.mean(gx_i * gy_i))
    j_tr = jxx + jyy
    j_diff = float(np.hypot(jxx - jyy, 2.0 * jxy))
    aniso_coh = j_diff / (j_tr + 1e-12)
    theta = 0.5 * float(np.arctan2(2.0 * jxy, jxx - jyy))
    aniso_cos2 = float(np.cos(2.0 * theta))
    aniso_sin2 = float(np.sin(2.0 * theta))

    # 9. Internal spatial arrangement
    c_int = float(np.mean(p[_CENTER_MASK]))
    b_int = float(np.mean(p[_BORDER_MASK]))
    c_minus_b_int = c_int - b_int
    c_grad = float(np.mean(gmag[_CENTER_MASK]))
    b_grad = float(np.mean(gmag[_BORDER_MASK]))
    c_to_b_grad = float(np.log((c_grad + 1e-4) / (b_grad + 1e-4)))
    c_std = float(np.std(p[_CENTER_MASK]))
    b_std = float(np.std(p[_BORDER_MASK]))
    c_to_b_std = float(np.log((c_std + 1e-4) / (b_std + 1e-4)))

    # Radial concentration of peak gradient magnitude
    peak_idx = int(np.argmax(gmag))
    pr, pc = divmod(peak_idx, _PATCH_SIZE)
    radial_peak_conc = 1.0 - float(_RR[pr, pc] / _MAX_R)  # 1 = peak at center, 0 = corner

    w_int = np.maximum(p - pmin, 0.0) + 1e-8
    w_int_sum = float(np.sum(w_int))
    com_y = float(np.sum(w_int * _YY) / w_int_sum)
    com_x = float(np.sum(w_int * _XX) / w_int_sum)
    com_offset = float(np.hypot(com_y - _CY, com_x - _CX) / _MAX_R)

    w_dev = np.abs(p - mu) + 1e-8
    w_dev_sum = float(np.sum(w_dev))
    dcom_y = float(np.sum(w_dev * _YY) / w_dev_sum)
    dcom_x = float(np.sum(w_dev * _XX) / w_dev_sum)
    dev_com_offset = float(np.hypot(dcom_y - _CY, dcom_x - _CX) / _MAX_R)

    return np.array(
        [
            # intensity (12)
            mu, med, p05, p95, pmin, pmax, iqr, p95_p05, sk, ku, frac_dark, frac_bright,
            # roughness_contrast (5)
            rq, ra, rz, michelson, rms_norm,
            # gradient_edge (7)
            grad_mean, grad_p90, grad_max, grad_std, grad_edge_abs, grad_edge_rel, grad_to_std,
            # curvature_hessian (9)
            lap_energy, lap_mean, hess_ridge_idx, hess_valley_energy, hess_ridge_energy,
            hess_blob_idx, hess_mean_curv_abs, hess_gauss_curv_abs, hess_saddle_frac,
            # entropy_texture (8)
            ent_global, ent_norm, glcm_contrast, glcm_homogeneity, glcm_dissimilarity,
            glcm_energy, loc_var_mean, loc_var_ent,
            # frequency_psd (7)
            psd_low, psd_mid, psd_high, spec_centroid, slope, dom_wl, psd_log_ac,
            # morphology_scale (9)
            otsu_t, otsu_sep, fg_frac, domain_count, euler_val, max_cc_frac, mean_cc_frac,
            perim, ac_len,
            # anisotropy (3)
            aniso_coh, aniso_cos2, aniso_sin2,
            # spatial_arrangement (6)
            c_minus_b_int, c_to_b_grad, c_to_b_std, radial_peak_conc, com_offset, dev_com_offset,
        ],
        dtype=np.float64,
    )


def compute_candidate_relative_features(X: np.ndarray, mode: str = "zscore") -> np.ndarray:
    """Transform (N, K, D) raw features into candidate-set-relative features within each step.

    Uses ONLY the K candidates within each step (zero label/cross-step leakage).
    Modes:
    - 'zscore': (x_{t,j} - mean_t) / (std_t + 1e-8)
    - 'rank': within-step fractional rank in [-1, 1]
    - 'outlier': |x_{t,j} - median_t| / (IQR_t + 1e-6)
    """
    X = np.asarray(X, dtype=np.float64)
    if mode == "zscore":
        mu = np.mean(X, axis=1, keepdims=True)
        sd = np.std(X, axis=1, keepdims=True)
        return (X - mu) / np.where(sd > 1e-8, sd, 1.0)
    elif mode == "rank":
        N, K, D = X.shape
        out = np.empty_like(X)
        denom = float(max(K - 1, 1))
        for t in range(N):
            for d in range(D):
                # Tie-averaged fractional ranks in [-1, 1]: strictly permutation-equivariant
                ranks = rankdata(X[t, :, d], method="average")
                out[t, :, d] = 2.0 * (ranks - 1.0) / denom - 1.0
        return out
    elif mode == "outlier":
        med = np.median(X, axis=1, keepdims=True)
        q75 = np.percentile(X, 75, axis=1, keepdims=True)
        q25 = np.percentile(X, 25, axis=1, keepdims=True)
        scale = np.maximum(q75 - q25, 1e-6)
        return np.abs(X - med) / scale
    else:
        raise ValueError(f"Unknown relative feature mode: {mode!r}")


def _patch_hash(p: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(p, dtype=np.float32).tobytes()).hexdigest()[:16]


def compute_vif_and_pruning(
    X_flat: np.ndarray,
    feature_names: list[str],
    corr_threshold: float = 0.85,
    vif_threshold: float = 10.0,
) -> dict[str, Any]:
    """Compute correlation matrix, hierarchical clusters, VIF, and greedy VIF-pruned feature basis.

    X_flat has shape (M, D) — e.g. unique patches (strictly unsupervised, zero label access!).
    """
    D = X_flat.shape[1]
    mu = X_flat.mean(axis=0)
    sd = X_flat.std(axis=0)
    valid = sd > 1e-10
    Z = np.zeros_like(X_flat)
    Z[:, valid] = (X_flat[:, valid] - mu[valid]) / sd[valid]

    corr = np.corrcoef(Z, rowvar=False)
    corr = np.nan_to_num(corr, nan=0.0)
    np.fill_diagonal(corr, 1.0)
    abs_corr = np.clip(np.abs(corr), 0.0, 1.0)

    # Hierarchical clustering on 1 - |r|
    dist = 1.0 - abs_corr
    np.fill_diagonal(dist, 0.0)
    Z_link = linkage(squareform(dist, checks=False), method="average")
    cluster_ids = fcluster(Z_link, t=1.0 - corr_threshold, criterion="distance")

    clusters: dict[int, list[str]] = {}
    for fname, cid in zip(feature_names, cluster_ids):
        clusters.setdefault(int(cid), []).append(fname)

    # Compute exact VIFs via diagonal of correlation matrix inverse: VIF_j = (R^{-1})_{jj}
    def calc_vifs(indices: list[int]) -> dict[str, float]:
        if len(indices) <= 1:
            return {feature_names[i]: 1.0 for i in indices}
        sub = corr[np.ix_(indices, indices)]
        # Regularize minimally only if singular
        try:
            inv_r = np.linalg.inv(sub + 1e-10 * np.eye(len(indices)))
            diag_v = np.diag(inv_r)
        except np.linalg.LinAlgError:
            diag_v = np.diag(np.linalg.pinv(sub, rcond=1e-8))
        return {
            feature_names[glob_i]: float(np.clip(diag_v[loc_i], 1.0, 1e6))
            for loc_i, glob_i in enumerate(indices)
        }

    valid_idx = [i for i in range(D) if valid[i]]
    initial_vifs = calc_vifs(valid_idx)

    # Step 1: Pick one canonical representative per correlation cluster (preferring most
    # physically interpretable / lowest mean within-cluster distance, deterministically)
    preferred_order = [
        "int_mean", "int_p05", "int_skew", "int_kurt", "int_frac_dark", "int_frac_bright",
        "rough_rq", "contrast_michelson", "contrast_rms_norm",
        "grad_mean", "grad_p90", "grad_edge_density_abs", "grad_edge_density_rel", "grad_to_std_ratio",
        "curv_laplacian_energy", "curv_laplacian_mean",
        "hess_ridge_index", "hess_valley_energy", "hess_ridge_energy", "hess_blob_index", "hess_saddle_frac",
        "tex_shannon_entropy_global", "tex_shannon_entropy_norm",
        "glcm_contrast", "glcm_homogeneity", "glcm_energy", "tex_local_var_entropy",
        "psd_low_frac", "psd_mid_frac", "psd_high_frac", "psd_spectral_centroid",
        "psd_powerlaw_slope", "psd_dominant_wavelength",
        "morph_otsu_sep", "morph_fg_frac", "morph_domain_count", "morph_euler",
        "morph_max_cc_frac", "morph_perimeter_density", "morph_autocorr_len",
        "aniso_coherence", "aniso_orient_cos2", "aniso_orient_sin2",
        "spat_center_minus_border_int", "spat_center_to_border_grad", "spat_center_to_border_std",
        "spat_radial_peak_conc", "spat_com_offset", "spat_dev_com_offset",
    ]
    pref_rank = {name: i for i, name in enumerate(preferred_order)}

    kept: list[int] = []
    for cid in sorted(clusters):
        members = [m for m in clusters[cid] if feature_names.index(m) in valid_idx]
        if not members:
            continue
        members.sort(key=lambda m: (pref_rank.get(m, 999), feature_names.index(m)))
        kept.append(feature_names.index(members[0]))
    kept.sort()

    # Step 2: Iterative VIF pruning until max VIF <= vif_threshold.
    # Among features currently exceeding vif_threshold, drop the lowest-priority
    # (secondary/composite) descriptor first so primary AFM observables
    # (int_mean, rough_rq, grad_mean, psd_spectral_centroid, etc.) are preserved.
    # This priority order is fixed a priori from AFM physics (zero label access).
    primary_keep = {
        "int_mean", "int_p05", "int_skew", "int_kurt",
        "rough_rq", "contrast_rms_norm",
        "grad_mean", "grad_p90", "grad_edge_density_rel", "grad_to_std_ratio",
        "curv_laplacian_mean", "hess_ridge_index", "hess_gauss_curv_abs", "hess_saddle_frac",
        "tex_shannon_entropy_global", "tex_shannon_entropy_norm", "tex_local_var_entropy",
        "psd_spectral_centroid", "psd_high_frac", "psd_dominant_wavelength",
        "morph_otsu_sep", "morph_domain_count", "morph_euler", "morph_max_cc_frac", "morph_autocorr_len",
        "aniso_coherence", "aniso_orient_cos2", "aniso_orient_sin2",
        "spat_center_minus_border_int", "spat_center_to_border_grad", "spat_radial_peak_conc", "spat_com_offset",
    }
    dropped_vif: list[tuple[str, float]] = []
    while len(kept) > 2:
        vifs = calc_vifs(kept)
        high_vif = [(name, val) for name, val in vifs.items() if val > vif_threshold]
        if not high_vif:
            break
        # Prefer dropping non-primary features with VIF > threshold first; break ties by highest VIF
        non_primary_high = [(n, v) for n, v in high_vif if n not in primary_keep]
        pool = non_primary_high if non_primary_high else high_vif
        worst_name, worst_val = max(pool, key=lambda kv: kv[1])
        dropped_vif.append((worst_name, float(worst_val)))
        kept.remove(feature_names.index(worst_name))

    final_vifs = calc_vifs(kept)
    pruned_names = [feature_names[i] for i in kept]
    sub_corr = abs_corr[np.ix_(kept, kept)]
    np.fill_diagonal(sub_corr, 0.0)

    return {
        "n_total_features": D,
        "n_clusters_at_r85": len(clusters),
        "clusters": {str(k): v for k, v in sorted(clusters.items())},
        "initial_vif_max": float(max(initial_vifs.values())),
        "initial_vif_median": float(np.median(list(initial_vifs.values()))),
        "initial_vifs": initial_vifs,
        "dropped_by_vif": [{"feature": n, "vif_at_drop": v} for n, v in dropped_vif],
        "pruned_feature_count": len(pruned_names),
        "pruned_feature_names": pruned_names,
        "pruned_vifs": final_vifs,
        "pruned_max_vif": float(max(final_vifs.values())),
        "pruned_max_abs_corr": float(np.max(sub_corr)),
    }


def build_and_cache_all_features() -> dict[str, Any]:
    CORE_RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    traces = load_all_traces()

    # Deduplicate unique patches across all 10 traces for fast exact extraction
    unique_raw: dict[str, np.ndarray] = {}
    for tid in ALL_TRACE_IDS:
        for rec in traces[tid]:
            for k in range(rec.patches.shape[0]):
                p = rec.patches[k]
                h = _patch_hash(p)
                if h not in unique_raw:
                    unique_raw[h] = p

    raw_feat_cache: dict[str, np.ndarray] = {}
    ppn_feat_cache: dict[str, np.ndarray] = {}
    scale_inv_idx = [FEATURE_NAMES.index(f) for f in SCALE_INVARIANT_FEATURE_NAMES]

    for h, p in unique_raw.items():
        raw_feat_cache[h] = extract_patch_features(p)
        ppn_feat_cache[h] = extract_patch_features(norm01(p))[scale_inv_idx]

    # Assemble per-trace tensors (100, 20, D)
    npz_payload: dict[str, np.ndarray] = {
        "feature_names": np.array(FEATURE_NAMES),
        "scale_invariant_feature_names": np.array(SCALE_INVARIANT_FEATURE_NAMES),
        "simple_saliency_features": np.array(SIMPLE_SALIENCY_FEATURES),
    }

    for tid in ALL_TRACE_IDS:
        recs = traces[tid]
        N = len(recs)
        K = recs[0].patches.shape[0]
        X_raw = np.zeros((N, K, len(FEATURE_NAMES)), dtype=np.float64)
        X_ppn = np.zeros((N, K, len(SCALE_INVARIANT_FEATURE_NAMES)), dtype=np.float64)
        y = np.zeros(N, dtype=np.int32)
        for i, rec in enumerate(recs):
            y[i] = rec.selected_candidate
            for k in range(K):
                h = _patch_hash(rec.patches[k])
                X_raw[i, k] = raw_feat_cache[h]
                X_ppn[i, k] = ppn_feat_cache[h]
        npz_payload[f"{tid}_X_raw"] = X_raw
        npz_payload[f"{tid}_X_ppn"] = X_ppn
        npz_payload[f"{tid}_y"] = y

    # Unsupervised collinearity / VIF audit on ALL unique patches (ZERO label use!)
    X_unique = np.stack(list(raw_feat_cache.values()), axis=0)
    collinearity_audit = compute_vif_and_pruning(
        X_unique, FEATURE_NAMES, corr_threshold=0.85, vif_threshold=10.0
    )
    npz_payload["pruned_feature_names"] = np.array(collinearity_audit["pruned_feature_names"])

    # Also compute per-trace univariate effect sizes (within-step standardized selection shift)
    # purely as a descriptive diagnostic table saved in feature_audit.json
    univariate_profile: dict[str, dict[str, float]] = {}
    for tid in ALL_TRACE_IDS:
        X_rel = compute_candidate_relative_features(npz_payload[f"{tid}_X_raw"], mode="zscore")
        y = npz_payload[f"{tid}_y"]
        sel_z = X_rel[np.arange(len(y)), y]  # (100, D)
        mean_z = sel_z.mean(axis=0)
        univariate_profile[tid] = {
            fname: float(mean_z[j]) for j, fname in enumerate(FEATURE_NAMES)
        }

    # Check NaNs / Infs across all arrays
    finite_ok = all(
        bool(np.all(np.isfinite(npz_payload[f"{tid}_X_raw"])))
        and bool(np.all(np.isfinite(npz_payload[f"{tid}_X_ppn"])))
        for tid in ALL_TRACE_IDS
    )

    audit = {
        "n_unique_patches_extracted": len(unique_raw),
        "n_raw_features": len(FEATURE_NAMES),
        "n_scale_invariant_features": len(SCALE_INVARIANT_FEATURE_NAMES),
        "all_values_finite": finite_ok,
        "feature_groups": FEATURE_GROUPS,
        "simple_saliency_features": SIMPLE_SALIENCY_FEATURES,
        "collinearity_and_vif_audit": collinearity_audit,
        "univariate_selected_within_step_z": univariate_profile,
    }

    np.savez_compressed(CORE_RESULTS_DIR / "features_cache.npz", **npz_payload)
    (CORE_RESULTS_DIR / "feature_audit.json").write_text(json.dumps(audit, indent=2))
    print(
        f"Extracted {len(FEATURE_NAMES)} raw features + {len(SCALE_INVARIANT_FEATURE_NAMES)} "
        f"per-patch-normalized features for {len(unique_raw)} unique patches across {len(ALL_TRACE_IDS)} traces."
    )
    print(
        f"All finite: {finite_ok} | Pruned basis: {collinearity_audit['pruned_feature_count']} features "
        f"(max VIF={collinearity_audit['pruned_max_vif']:.2f}, max |r|={collinearity_audit['pruned_max_abs_corr']:.2f})"
    )
    print("Pruned features:", collinearity_audit["pruned_feature_names"])
    return audit


if __name__ == "__main__":
    build_and_cache_all_features()
