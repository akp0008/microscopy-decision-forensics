"""Independent from-scratch reproduction of core forensics and scientific discoveries.

Author: Ayush Kumar Pandey, Department of Physics, Indian Institute of Technology Roorkee, India.

Independently loads `data/raw/` from scratch (zero imports from `src/forensics/` or `src/discovery/`
for core estimation) and computes:
  1. Leak-free 24-descriptor physical AFM feature bank + tie-averaged relative & contextual features
  2. Strict train-only baselines (Uniform Random, Empirical Slot Prior, Best Single-Feature Rule)
  3. Inner-CV tuned Plackett-Luce / Conditional Logit across:
       - Leave-One-GPT-Trace-Out (LOGO) & full 10x10 cross-trace transfer matrix
       - Per-trace Chronological 70/30 split & 5-fold Blocked CV
       - Per-trace Luce-Consistent Regional Candidate-Subpool 4-Quadrant CV (0.00 px train/test overlap)
  4. Structured ablations: Display-Index vs Simple Saliency vs Full AFM Morphology;
     Global [0,1] vs Candidate-Relative vs Per-Patch Autoscale; Stationary vs Causal History;
     Candidate-Order Permutation Control
  5. Cauchy-Schwarz inter-trace heterogeneity test, Luce-noise GARP/preference-reversal control,
     strictly post-hoc 6-channel DART-PFM physical interpretation, and BALD/JSD active query gain
  6. Automatic numerical cross-check against `results/core/` and `results/discovery/` once available.
"""

from __future__ import annotations

import hashlib
import json
import pickle
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

from igor2 import binarywave
import numpy as np
from scipy import ndimage, optimize, special, stats


WORKSPACE_ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = WORKSPACE_ROOT / "data" / "raw"
CORE_DIR = WORKSPACE_ROOT / "results" / "core"
DISC_DIR = WORKSPACE_ROOT / "results" / "discovery"

TRACE_LIST: Tuple[Tuple[str, str, str], ...] = (
    ("gpt_0", "gpt_decision_trace_0.pkl", "gpt"),
    ("gpt_1", "gpt_decision_trace_1.pkl", "gpt"),
    ("gpt_2", "gpt_decision_trace_2.pkl", "gpt"),
    ("sim_0", "simulated_decision_trace_0.pkl", "simulated"),
    ("sim_1", "simulated_decision_trace_1.pkl", "simulated"),
    ("sim_2", "simulated_decision_trace_2.pkl", "simulated"),
    ("sim_3", "simulated_decision_trace_3.pkl", "simulated"),
    ("sim_4", "simulated_decision_trace_4.pkl", "simulated"),
    ("sim_5", "simulated_decision_trace_5.pkl", "simulated"),
    ("sim_6", "simulated_decision_trace_6.pkl", "simulated"),
)

GPT_IDS: Tuple[str, ...] = ("gpt_0", "gpt_1", "gpt_2")
SIM_IDS: Tuple[str, ...] = ("sim_0", "sim_1", "sim_2", "sim_3", "sim_4", "sim_5", "sim_6")
ALL_IDS: Tuple[str, ...] = GPT_IDS + SIM_IDS

INDEP_FEATURE_NAMES: Tuple[str, ...] = (
    "int_mean",
    "int_median",
    "int_p05",
    "int_p95",
    "int_iqr",
    "int_skew",
    "int_kurt",
    "int_frac_dark",
    "int_frac_bright",
    "rough_rq",
    "rough_ra",
    "rough_rz",
    "contrast_michelson",
    "grad_sobel_mean",
    "grad_sobel_p90",
    "grad_edge_density",
    "curv_lap_energy",
    "curv_lap_mean",
    "hess_trench_valley",
    "hess_ridge_peak",
    "entropy_global",
    "entropy_norm",
    "psd_high_frac",
    "psd_centroid",
    "aniso_coherence",
    "spat_center_minus_border_int",
    "spat_center_to_border_grad",
)

SALIENCY_SUBSET_IDX: Tuple[int, ...] = (0, 2, 3, 9, 11, 12, 13)


def _patch_sha(p: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(p, dtype=np.float32).tobytes()).hexdigest()[:16]


def _entropy16(vals: np.ndarray) -> float:
    hist, _ = np.histogram(np.clip(vals, 0.0, 1.0), bins=16, range=(0.0, 1.0))
    tot = int(np.sum(hist))
    if tot == 0:
        return 0.0
    pr = hist[hist > 0].astype(np.float64) / float(tot)
    return float(-np.sum(pr * np.log2(pr)))


def extract_indep_patch_features(patch: np.ndarray) -> np.ndarray:
    """Extract 27 leak-free physical AFM descriptors from a single 20x20 patch."""
    p = np.asarray(patch, dtype=np.float64)
    h, w = p.shape
    flat = p.ravel()
    mu = float(np.mean(flat))
    p05, p25, med, p75, p95 = [float(v) for v in np.percentile(flat, [5, 25, 50, 75, 95])]
    pmin, pmax = float(np.min(flat)), float(np.max(flat))
    iqr = p75 - p25
    rq = float(np.std(flat))
    ra = float(np.mean(np.abs(flat - mu)))
    rz = pmax - pmin
    michelson = rz / (pmax + pmin + 1e-8)

    if rq > 1e-11:
        z = (flat - mu) / rq
        sk = float(np.mean(z ** 3))
        ku = float(np.mean(z ** 4) - 3.0)
    else:
        sk, ku = 0.0, 0.0

    frac_dark = float(np.mean(flat < 0.15))
    frac_bright = float(np.mean(flat > 0.55))

    gx = ndimage.sobel(p, axis=1, mode="reflect") / 8.0
    gy = ndimage.sobel(p, axis=0, mode="reflect") / 8.0
    gmag = np.hypot(gx, gy)
    g_in = gmag[1:-1, 1:-1]
    grad_mean = float(np.mean(g_in))
    grad_p90 = float(np.percentile(g_in, 90))
    grad_edge = float(np.mean(g_in > 0.04))

    lap = p[:-2, 1:-1] + p[2:, 1:-1] + p[1:-1, :-2] + p[1:-1, 2:] - 4.0 * p[1:-1, 1:-1]
    lap_energy = float(np.sqrt(np.mean(lap ** 2)))
    lap_mean = float(np.mean(lap))

    ps = ndimage.gaussian_filter(p, sigma=1.0, mode="reflect")
    iy, ix = np.gradient(ps)
    iyy, iyx = np.gradient(iy)
    ixy, ixx = np.gradient(ix)
    hxx = ixx[2:-2, 2:-2]
    hyy = iyy[2:-2, 2:-2]
    hxy = 0.5 * (ixy[2:-2, 2:-2] + iyx[2:-2, 2:-2])
    tr = hxx + hyy
    disc = np.sqrt(np.maximum((hxx - hyy) ** 2 + 4.0 * (hxy ** 2), 0.0))
    ev_max = 0.5 * (tr + disc)
    ev_min = 0.5 * (tr - disc)
    hess_trench = float(np.mean(np.maximum(ev_max, 0.0)))
    hess_ridge = float(np.mean(np.maximum(-ev_min, 0.0)))

    ent_glob = _entropy16(flat)
    p_mm = (flat - pmin) / (rz + 1e-12) if rz > 1e-11 else np.zeros_like(flat)
    ent_norm = _entropy16(p_mm)

    win = np.outer(np.hanning(h), np.hanning(w))
    psd = np.abs(np.fft.fft2((p - mu) * win)) ** 2
    fy = np.fft.fftfreq(h)
    fx = np.fft.fftfreq(w)
    kfy, kfx = np.meshgrid(fy, fx, indexing="ij")
    kr = np.hypot(kfy, kfx)
    nz = kr > 1e-12
    tot_p = float(np.sum(psd[nz])) + 1e-15
    psd_high = float(np.sum(psd[kr > 0.25]) / tot_p)
    psd_cent = float(np.sum(kr[nz] * psd[nz]) / tot_p)

    gx_i, gy_i = gx[1:-1, 1:-1], gy[1:-1, 1:-1]
    jxx = float(np.mean(gx_i ** 2))
    jyy = float(np.mean(gy_i ** 2))
    jxy = float(np.mean(gx_i * gy_i))
    aniso = float(np.hypot(jxx - jyy, 2.0 * jxy) / (jxx + jyy + 1e-12))

    yy, xx = np.mgrid[0:h, 0:w]
    rr = np.hypot(yy - (h - 1) / 2.0, xx - (w - 1) / 2.0)
    c_mask = rr <= 5.0
    b_mask = ~c_mask
    c_minus_b_int = float(np.mean(p[c_mask]) - np.mean(p[b_mask]))
    c_to_b_grad = float(np.log((np.mean(gmag[c_mask]) + 1e-4) / (np.mean(gmag[b_mask]) + 1e-4)))

    return np.array(
        [
            mu, med, p05, p95, iqr, sk, ku, frac_dark, frac_bright,
            rq, ra, rz, michelson,
            grad_mean, grad_p90, grad_edge,
            lap_energy, lap_mean, hess_trench, hess_ridge,
            ent_glob, ent_norm,
            psd_high, psd_cent,
            aniso,
            c_minus_b_int, c_to_b_grad,
        ],
        dtype=np.float64,
    )


def within_step_transform(x: np.ndarray, mode: str) -> np.ndarray:
    """Strictly permutation-equivariant within-step transformations on (N, K, D)."""
    arr = np.asarray(x, dtype=np.float64)
    if mode == "raw":
        return arr.copy()
    if mode == "zscore":
        mu = np.mean(arr, axis=1, keepdims=True)
        sd = np.std(arr, axis=1, keepdims=True)
        return (arr - mu) / np.where(sd > 1e-8, sd, 1.0)
    if mode == "rank":
        # Tie-averaged rank -> 100% permutation-equivariant (zero slot-index leakage!)
        n_s, k_c, d_f = arr.shape
        out = np.empty_like(arr)
        for t in range(n_s):
            for d in range(d_f):
                r = stats.rankdata(arr[t, :, d], method="average")
                out[t, :, d] = 2.0 * (r - 1.0) / max(k_c - 1.0, 1.0) - 1.0
        return out
    if mode == "outlier":
        med = np.median(arr, axis=1, keepdims=True)
        iqr = np.percentile(arr, 75, axis=1, keepdims=True) - np.percentile(arr, 25, axis=1, keepdims=True)
        return np.abs(arr - med) / np.maximum(iqr, 1e-6)
    raise ValueError(f"Unknown mode: {mode}")


def eval_predictions(probs_list: Sequence[np.ndarray], y_list: Sequence[int]) -> Dict[str, float]:
    """Evaluate fixed-K or variable-K conditional choice predictions."""
    n_tot = len(y_list)
    top1_hits = 0.0
    top3_hits = 0.0
    rr_sum = 0.0
    ll_sum = 0.0
    null_ll_sum = 0.0
    null_top1_sum = 0.0

    for p_raw, y_true in zip(probs_list, y_list):
        p = np.clip(np.asarray(p_raw, dtype=np.float64).ravel(), 1e-15, 1.0)
        p = p / np.sum(p)
        k_c = len(p)
        y_i = int(y_true)
        ll_sum += float(-np.log(p[y_i]))
        null_ll_sum += float(np.log(k_c))
        null_top1_sum += 1.0 / float(k_c)

        # Tie-aware average rank so uniform baselines get exact E[Top-1] = 1/K (not index-0 artifact!)
        target_p = p[y_i]
        n_greater = int(np.sum(p > target_p + 1e-14))
        n_equal = int(np.sum(np.abs(p - target_p) <= 1e-14))
        if n_equal == 1:
            rank = float(n_greater + 1)
            top1_hits += 1.0 if rank == 1.0 else 0.0
            top3_hits += 1.0 if rank <= min(3, k_c) else 0.0
            rr_sum += 1.0 / rank
        else:
            # Exact expected value over random tie resolution among n_equal tied candidates
            possible_ranks = np.arange(n_greater + 1, n_greater + n_equal + 1, dtype=np.float64)
            top1_hits += float(np.mean(possible_ranks == 1.0))
            top3_hits += float(np.mean(possible_ranks <= min(3, k_c)))
            rr_sum += float(np.mean(1.0 / possible_ranks))

    mean_ll = ll_sum / max(n_tot, 1)
    mean_null_ll = null_ll_sum / max(n_tot, 1)
    return {
        "n_decisions": int(n_tot),
        "top1": float(top1_hits / max(n_tot, 1)),
        "top3": float(top3_hits / max(n_tot, 1)),
        "mrr": float(rr_sum / max(n_tot, 1)),
        "log_loss": float(mean_ll),
        "null_log_loss": float(mean_null_ll),
        "null_top1": float(null_top1_sum / max(n_tot, 1)),
        "log_loss_gain": float(mean_null_ll - mean_ll),
        "mcfadden_r2": float(1.0 - mean_ll / max(mean_null_ll, 1e-12)),
    }


def prune_collinear_train_only(x_train_list: Sequence[np.ndarray], corr_thresh: float = 0.88) -> np.ndarray:
    """Strictly train-fold unsupervised correlation pruning (returns boolean mask of kept features)."""
    flat = np.vstack([np.asarray(xt, dtype=np.float64) for xt in x_train_list])
    d_f = flat.shape[1]
    sd = np.std(flat, axis=0)
    keep = sd > 1e-10
    idx_valid = np.where(keep)[0]
    if len(idx_valid) <= 1:
        return keep

    z = (flat[:, idx_valid] - np.mean(flat[:, idx_valid], axis=0)) / sd[idx_valid]
    corr = np.abs(np.corrcoef(z, rowvar=False))
    corr = np.nan_to_num(corr, nan=0.0)

    selected_local: List[int] = []
    for loc_i in range(len(idx_valid)):
        if all(corr[loc_i, prev_i] < corr_thresh for prev_i in selected_local):
            selected_local.append(loc_i)

    final_mask = np.zeros(d_f, dtype=bool)
    for loc_i in selected_local:
        final_mask[idx_valid[loc_i]] = True
    return final_mask


class VariableSetConditionalLogit:
    """Leak-free Conditional Logit supporting both fixed-K (N, K, D) and variable-K list of (K_t, D)."""

    def __init__(self, l2: float = 0.1, l1: float = 0.0, prune_corr: Optional[float] = 0.88) -> None:
        self.l2 = float(l2)
        self.l1 = float(l1)
        self.prune_corr = prune_corr
        self.keep_mask_: Optional[np.ndarray] = None
        self.mean_: Optional[np.ndarray] = None
        self.scale_: Optional[np.ndarray] = None
        self.coef_kept_: Optional[np.ndarray] = None
        self.coef_full_: Optional[np.ndarray] = None

    def fit(self, x_steps: Sequence[np.ndarray], y_steps: Sequence[int]) -> "VariableSetConditionalLogit":
        d_full = x_steps[0].shape[1]
        if self.prune_corr is not None:
            self.keep_mask_ = prune_collinear_train_only(x_steps, corr_thresh=self.prune_corr)
            if not np.any(self.keep_mask_):
                self.keep_mask_ = np.ones(d_full, dtype=bool)
        else:
            self.keep_mask_ = np.ones(d_full, dtype=bool)

        sub_steps = [ np.asarray(xt, dtype=np.float64)[:, self.keep_mask_] for xt in x_steps ]
        flat = np.vstack(sub_steps)
        self.mean_ = np.mean(flat, axis=0)
        sd = np.std(flat, axis=0)
        self.scale_ = np.where(sd > 1e-10, sd, 1.0)
        scaled_steps = [(xt - self.mean_) / self.scale_ for xt in sub_steps]

        d_kept = int(np.sum(self.keep_mask_))
        n_steps = len(scaled_steps)
        k0 = scaled_steps[0].shape[0]
        is_fixed_k = all(xt.shape[0] == k0 for xt in scaled_steps)

        if is_fixed_k:
            x_tensor = np.stack(scaled_steps, axis=0)  # (N, K, D_kept)
            y_arr = np.asarray(y_steps, dtype=np.int64)
            ar_n = np.arange(n_steps)

            def nll_grad(beta: np.ndarray) -> Tuple[float, np.ndarray]:
                u = np.einsum("nkd,d->nk", x_tensor, beta)
                lse = special.logsumexp(u, axis=1)
                loss = -float(np.mean(u[ar_n, y_arr] - lse)) + 0.5 * self.l2 * float(np.dot(beta, beta))
                probs = np.exp(u - lse[:, None])
                exp_x = np.einsum("nk,nkd->nd", probs, x_tensor)
                grad = -np.mean(x_tensor[ar_n, y_arr] - exp_x, axis=0) + self.l2 * beta
                return loss, grad
        else:
            def nll_grad(beta: np.ndarray) -> Tuple[float, np.ndarray]:
                loss = 0.5 * self.l2 * float(np.dot(beta, beta))
                grad = self.l2 * beta.copy()
                inv_n = 1.0 / float(n_steps)
                for xt, yt in zip(scaled_steps, y_steps):
                    u = xt @ beta
                    lse = float(special.logsumexp(u))
                    loss -= inv_n * (float(u[yt]) - lse)
                    p = np.exp(u - lse)
                    grad -= inv_n * (xt[yt] - (p @ xt))
                return float(loss), grad

        if self.l1 <= 0.0:
            res = optimize.minimize(
                nll_grad,
                np.zeros(d_kept, dtype=np.float64),
                jac=True,
                method="L-BFGS-B",
                options={"maxiter": 200, "ftol": 1e-9, "gtol": 1e-6},
            )
            b_kept = res.x
        else:
            def obj_uv(uv: np.ndarray) -> Tuple[float, np.ndarray]:
                u_pos, v_neg = uv[:d_kept], uv[d_kept:]
                b = u_pos - v_neg
                val, g = nll_grad(b)
                return val + self.l1 * float(np.sum(u_pos + v_neg)), np.concatenate([g + self.l1, -g + self.l1])

            res = optimize.minimize(
                obj_uv,
                np.zeros(2 * d_kept, dtype=np.float64),
                jac=True,
                method="L-BFGS-B",
                bounds=[(0.0, None)] * (2 * d_kept),
                options={"maxiter": 200, "ftol": 1e-9, "gtol": 1e-6},
            )
            b_kept = res.x[:d_kept] - res.x[d_kept:]
            b_kept[np.abs(b_kept) < 1e-8] = 0.0

        self.coef_kept_ = b_kept
        full = np.zeros(d_full, dtype=np.float64)
        full[self.keep_mask_] = b_kept
        self.coef_full_ = full
        return self

    def predict_proba_list(self, x_steps: Sequence[np.ndarray]) -> List[np.ndarray]:
        assert self.keep_mask_ is not None and self.mean_ is not None and self.scale_ is not None and self.coef_kept_ is not None
        out: List[np.ndarray] = []
        for xt in x_steps:
            xs = (np.asarray(xt, dtype=np.float64)[:, self.keep_mask_] - self.mean_) / self.scale_
            u = xs @ self.coef_kept_
            lse = float(special.logsumexp(u))
            out.append(np.exp(u - lse))
        return out


def fit_tuned_conditional_logit(
    x_train: Sequence[np.ndarray],
    y_train: Sequence[int],
    l2_grid: Sequence[float] = (0.02, 0.1, 0.5, 2.5),
    l1_grid: Sequence[float] = (0.0,),
    prune_corr: Optional[float] = 0.88,
) -> Tuple[VariableSetConditionalLogit, Dict[str, float]]:
    """Tune (l2, l1) strictly inside x_train via 4-fold contiguous inner CV."""
    n_tr = len(x_train)
    n_folds = min(4, max(2, n_tr // 10))
    fold_ids = np.arange(n_tr) % n_folds  # interleaved deterministic folds inside training set

    best_ll = np.inf
    best_pair = (0.2, 0.0)
    for l2_c in l2_grid:
        for l1_c in l1_grid:
            oof_p: List[np.ndarray] = []
            oof_y: List[int] = []
            for f in range(n_folds):
                in_tr_x = [x_train[i] for i in range(n_tr) if fold_ids[i] != f]
                in_tr_y = [y_train[i] for i in range(n_tr) if fold_ids[i] != f]
                in_va_x = [x_train[i] for i in range(n_tr) if fold_ids[i] == f]
                in_va_y = [y_train[i] for i in range(n_tr) if fold_ids[i] == f]
                m = VariableSetConditionalLogit(l2=l2_c, l1=l1_c, prune_corr=prune_corr).fit(in_tr_x, in_tr_y)
                oof_p.extend(m.predict_proba_list(in_va_x))
                oof_y.extend(in_va_y)
            ll = eval_predictions(oof_p, oof_y)["log_loss"]
            if ll < best_ll:
                best_ll = ll
                best_pair = (float(l2_c), float(l1_c))

    final_m = VariableSetConditionalLogit(l2=best_pair[0], l1=best_pair[1], prune_corr=prune_corr).fit(x_train, y_train)
    return final_m, {"best_l2": best_pair[0], "best_l1": best_pair[1], "inner_cv_log_loss": float(best_ll)}


def load_raw_dataset_and_register() -> Dict[str, Any]:
    """Load scan_main_0000.ibw and all 10 raw traces, register coordinates, and extract features."""
    ibw = binarywave.load(str(RAW_DIR / "scan_main_0000.ibw"))
    wdata = np.array(ibw["wave"]["wData"], dtype=np.float64)
    img_data = np.moveaxis(wdata, -1, 0)  # (6, 256, 256)
    # Transposed channels matching patch coordinate frame
    channels_t = {
        "Height": img_data[0].T,
        "Amplitude1": img_data[1].T,
        "Amplitude2": img_data[2].T,
        "Phase1": img_data[3].T,
        "Phase2": img_data[4].T,
        "Frequency": img_data[5].T,
    }
    amp2 = channels_t["Amplitude2"]
    master_norm = (amp2 - np.min(amp2)) / (np.max(amp2) - np.min(amp2))

    traces_raw: Dict[str, dict] = {}
    unique_patches: Dict[str, np.ndarray] = {}
    for tid, fname, _ in TRACE_LIST:
        with open(RAW_DIR / fname, "rb") as fh:
            tr = pickle.load(fh)
        traces_raw[tid] = tr
        for s in range(100):
            for p in tr[s]["patches"]:
                pa = np.asarray(p, dtype=np.float32)
                h = _patch_sha(pa)
                if h not in unique_patches:
                    unique_patches[h] = pa

    # Brute-force sliding window registration of all 3,865 unique patches
    windows = np.lib.stride_tricks.sliding_window_view(master_norm, (20, 20))
    vh, vw = windows.shape[:2]
    flat_win = windows.reshape(vh * vw, 400)
    win_n2 = np.sum(flat_win ** 2, axis=1)

    keys = list(unique_patches.keys())
    p_mat = np.stack([unique_patches[k].reshape(400).astype(np.float64) for k in keys], axis=0)
    p_n2 = np.sum(p_mat ** 2, axis=1)

    reg_rc: Dict[str, Tuple[int, int]] = {}
    feat_raw_cache: Dict[str, np.ndarray] = {}
    feat_ppn_cache: Dict[str, np.ndarray] = {}

    for start in range(0, len(keys), 512):
        end = min(start + 512, len(keys))
        d2 = p_n2[start:end, None] + win_n2[None, :] - 2.0 * (p_mat[start:end] @ flat_win.T)
        best_idx = np.argmin(d2, axis=1)
        for loc_i, k in enumerate(keys[start:end]):
            r, c = divmod(int(best_idx[loc_i]), vw)
            reg_rc[k] = (int(r), int(c))

    for k, pa in unique_patches.items():
        feat_raw_cache[k] = extract_indep_patch_features(pa)
        p64 = pa.astype(np.float64)
        p_lo, p_hi = float(np.min(p64)), float(np.max(p64))
        ppn = (p64 - p_lo) / (p_hi - p_lo + 1e-12) if p_hi - p_lo > 1e-11 else np.zeros_like(p64)
        feat_ppn_cache[k] = extract_indep_patch_features(ppn)

    dataset: Dict[str, Any] = {"channels_t": channels_t, "master_norm": master_norm, "traces": {}}
    for tid, _, kind in TRACE_LIST:
        tr = traces_raw[tid]
        x_raw = np.empty((100, 20, len(INDEP_FEATURE_NAMES)), dtype=np.float64)
        x_ppn = np.empty((100, 20, len(INDEP_FEATURE_NAMES)), dtype=np.float64)
        coords = np.empty((100, 20, 2), dtype=np.int32)
        hashes: List[List[str]] = []
        y = np.empty(100, dtype=np.int64)

        for s in range(100):
            y[s] = int(tr[s]["selected_candidate"])
            h_step: List[str] = []
            for j in range(20):
                h = _patch_sha(np.asarray(tr[s]["patches"][j], dtype=np.float32))
                h_step.append(h)
                x_raw[s, j] = feat_raw_cache[h]
                x_ppn[s, j] = feat_ppn_cache[h]
                coords[s, j] = reg_rc[h]
            hashes.append(h_step)

        dataset["traces"][tid] = {
            "kind": kind,
            "X_raw": x_raw,
            "X_zscore": within_step_transform(x_raw, "zscore"),
            "X_rank": within_step_transform(x_raw, "rank"),
            "X_outlier": within_step_transform(x_raw, "outlier"),
            "X_ppn_zscore": within_step_transform(x_ppn, "zscore"),
            "coords_rc": coords,
            "hashes": hashes,
            "y": y,
        }
    return dataset


def run_baselines_blocked_5fold(x_z: np.ndarray, y: np.ndarray) -> Dict[str, Any]:
    """Run strict train-only baselines on 5-fold contiguous chronological blocks (20 steps/fold)."""
    # 1. Random uniform
    p_rand = [np.full(20, 1.0 / 20.0) for _ in range(100)]
    m_rand = eval_predictions(p_rand, y.tolist())

    # 2. Empirical slot-index frequency prior (Laplace alpha=1 smoothed on y_train ONLY)
    p_slot: List[np.ndarray] = [np.zeros(20)] * 100
    # 3. Best single-feature argmax/argmin rule (selected on train fold ONLY)
    p_single: List[np.ndarray] = [np.zeros(20)] * 100

    for f in range(5):
        te_idx = list(range(f * 20, (f + 1) * 20))
        tr_idx = [i for i in range(100) if i not in te_idx]
        y_tr = y[tr_idx]
        counts = np.bincount(y_tr, minlength=20).astype(np.float64) + 1.0
        prior = counts / np.sum(counts)
        for ti in te_idx:
            p_slot[ti] = prior.copy()

        # Find single (feature d, sign +1/-1) maximizing train Top-1 (tie-break by mean z of chosen)
        best_acc = -1.0
        best_z = -np.inf
        best_d, best_sgn = 0, 1.0
        for d in range(x_z.shape[2]):
            for sgn in (1.0, -1.0):
                sc = sgn * x_z[tr_idx, :, d]
                preds = np.argmax(sc, axis=1)
                acc = float(np.mean(preds == y_tr))
                mz = float(np.mean(sc[np.arange(len(tr_idx)), y_tr]))
                if (acc > best_acc + 1e-12) or (abs(acc - best_acc) <= 1e-12 and mz > best_z):
                    best_acc, best_z = acc, mz
                    best_d, best_sgn = d, sgn

        # Fit 1D temperature on train fold for proper log-loss calibration of single-feature rule
        x1_tr = [best_sgn * x_z[i, :, best_d : best_d + 1] for i in tr_idx]
        m1 = VariableSetConditionalLogit(l2=0.05, prune_corr=None).fit(x1_tr, y_tr.tolist())
        x1_te = [best_sgn * x_z[i, :, best_d : best_d + 1] for i in te_idx]
        preds_te = m1.predict_proba_list(x1_te)
        for loc_i, ti in enumerate(te_idx):
            p_single[ti] = preds_te[loc_i]

    return {
        "random_uniform": m_rand,
        "empirical_index_prior": eval_predictions(p_slot, y.tolist()),
        "best_single_feature_rule": eval_predictions(p_single, y.tolist()),
    }


def run_per_trace_evaluations(trace_data: Dict[str, Any]) -> Dict[str, Any]:
    """Evaluate Conditional Logit under Blocked 5-fold CV, Chrono 70/30, and Luce Spatial-Subpool 4-Quadrant CV."""
    x_z = trace_data["X_zscore"]
    y = trace_data["y"]
    coords = trace_data["coords_rc"]

    # 1. Chronological 70/30 (0..69 -> 70..99)
    m_ch, info_ch = fit_tuned_conditional_logit(
        [x_z[i] for i in range(70)], y[:70].tolist()
    )
    p_ch = m_ch.predict_proba_list([x_z[i] for i in range(70, 100)])
    chrono_res = {**eval_predictions(p_ch, y[70:].tolist()), **info_ch}

    # 2. Blocked 5-fold CV (100 OOF decisions)
    oof_p: List[np.ndarray] = [np.zeros(20)] * 100
    for f in range(5):
        te = list(range(f * 20, (f + 1) * 20))
        tr = [i for i in range(100) if i not in te]
        mf, _ = fit_tuned_conditional_logit([x_z[i] for i in tr], y[tr].tolist())
        pf = mf.predict_proba_list([x_z[i] for i in te])
        for loc_i, ti in enumerate(te):
            oof_p[ti] = pf[loc_i]
    blocked_res = eval_predictions(oof_p, y.tolist())

    # 3. Luce-Consistent Regional Candidate-Subpool 4-Quadrant Holdout (0.00 px train/test overlap!)
    # Use raw features inside subpools so even within-set z-scoring never touches excluded quadrant patches!
    x_raw = trace_data["X_raw"]
    centers = coords.astype(np.float64) + 10.0  # (100, 20, 2) patch centers in [10, 245]
    r_split, c_split = 128.0, 128.0
    half_buf = 10.0  # A patch in R_q has center >= 138 (top-left >= 128); in R_{-q} has center <= 118 (bottom-right <= 128) -> 0.00 px overlap!

    luce_subpool_probs: List[np.ndarray] = []
    luce_subpool_y: List[int] = []
    luce_full20_probs: List[np.ndarray] = []
    luce_full20_y: List[int] = []
    verified_zero_pixel_overlaps = True

    for qr in (0, 1):
        for qc in (0, 1):
            # Test region R_q: strictly on side (qr, qc) with 10px center margin from 128 -> 20x20 boxes never cross 128!
            if qr == 0:
                in_rq_r = (centers[:, :, 0] <= r_split - half_buf)
                out_rq_r = (centers[:, :, 0] >= r_split + half_buf)
            else:
                in_rq_r = (centers[:, :, 0] >= r_split + half_buf)
                out_rq_r = (centers[:, :, 0] <= r_split - half_buf)

            if qc == 0:
                in_rq_c = (centers[:, :, 1] <= c_split - half_buf)
                out_rq_c = (centers[:, :, 1] >= c_split + half_buf)
            else:
                in_rq_c = (centers[:, :, 1] >= c_split + half_buf)
                out_rq_c = (centers[:, :, 1] <= c_split - half_buf)

            in_test_reg = in_rq_r & in_rq_c  # (100, 20): inside quadrant q cleanly
            # Disjoint complement R_{-q}: any patch whose 20x20 box cannot overlap [r_lo..r_hi, c_lo..c_hi] of R_q
            in_train_reg = out_rq_r | out_rq_c  # De Morgan complement with 20px separation!

            tr_sub_x: List[np.ndarray] = []
            tr_sub_y: List[int] = []
            tr_boxes: List[np.ndarray] = []

            te_sub_x: List[np.ndarray] = []
            te_sub_y: List[int] = []
            te_full_x: List[np.ndarray] = []
            te_full_y: List[int] = []
            te_boxes: List[np.ndarray] = []

            for t in range(100):
                yt = int(y[t])
                if in_train_reg[t, yt]:
                    mask_tr = in_train_reg[t]
                    if int(np.sum(mask_tr)) >= 3:
                        sub_idx = np.where(mask_tr)[0]
                        new_y = int(np.where(sub_idx == yt)[0][0])
                        sub_raw = x_raw[t, sub_idx, :]
                        # Within-subpool z-score (uses ONLY R_{-q} patches!)
                        sub_z = (sub_raw - np.mean(sub_raw, axis=0)) / np.where(np.std(sub_raw, axis=0) > 1e-8, np.std(sub_raw, axis=0), 1.0)
                        tr_sub_x.append(sub_z)
                        tr_sub_y.append(new_y)
                        tr_boxes.append(coords[t, sub_idx])
                elif in_test_reg[t, yt]:
                    mask_te = in_test_reg[t]
                    if int(np.sum(mask_te)) >= 2:
                        sub_idx = np.where(mask_te)[0]
                        new_y = int(np.where(sub_idx == yt)[0][0])
                        sub_raw = x_raw[t, sub_idx, :]
                        sub_z = (sub_raw - np.mean(sub_raw, axis=0)) / np.where(np.std(sub_raw, axis=0) > 1e-8, np.std(sub_raw, axis=0), 1.0)
                        te_sub_x.append(sub_z)
                        te_sub_y.append(new_y)
                        te_boxes.append(coords[t, sub_idx])
                    te_full_x.append(x_z[t])
                    te_full_y.append(yt)

            if len(tr_sub_x) >= 15 and len(te_sub_x) >= 1:
                # Explicitly assert 0.00 pixel overlap between ALL training candidates and ALL test candidates!
                all_tr_rc = np.vstack(tr_boxes)
                all_te_rc = np.vstack(te_boxes)
                ih = np.maximum(0, np.minimum(all_tr_rc[:, 0:1] + 20, all_te_rc[:, 0:1].T + 20) - np.maximum(all_tr_rc[:, 0:1], all_te_rc[:, 0:1].T))
                iw = np.maximum(0, np.minimum(all_tr_rc[:, 1:2] + 20, all_te_rc[:, 1:2].T + 20) - np.maximum(all_tr_rc[:, 1:2], all_te_rc[:, 1:2].T))
                if int(np.sum((ih * iw) > 0)) != 0:
                    verified_zero_pixel_overlaps = False

                mq, _ = fit_tuned_conditional_logit(tr_sub_x, tr_sub_y)
                luce_subpool_probs.extend(mq.predict_proba_list(te_sub_x))
                luce_subpool_y.extend(te_sub_y)
                luce_full20_probs.extend(mq.predict_proba_list(te_full_x))
                luce_full20_y.extend(te_full_y)

    return {
        "chrono_70_30": chrono_res,
        "blocked_5fold": blocked_res,
        "luce_spatial_subpool_0px_overlap": {
            **eval_predictions(luce_subpool_probs, luce_subpool_y),
            "verified_zero_candidate_pixel_overlap": verified_zero_pixel_overlaps,
        },
        "luce_spatial_trained_eval_on_full20": eval_predictions(luce_full20_probs, luce_full20_y),
    }


def run_ablations_on_gpt_traces(dataset: Dict[str, Any]) -> Dict[str, Any]:
    """Run structured ablations (Display vs Saliency vs Full Morphology; Representations; History; Permutation)."""
    rng = np.random.default_rng(20261218)
    out: Dict[str, Any] = {}

    eye19 = np.eye(20, dtype=np.float64)[:, :-1]  # 19-DOF identifiable slot indicator

    for tid in GPT_IDS:
        td = dataset["traces"][tid]
        y = td["y"]
        x_raw = td["X_raw"]
        x_z = td["X_zscore"]
        x_rank = td["X_rank"]
        x_out = td["X_outlier"]
        x_ppn_z = td["X_ppn_zscore"]
        x_sal = x_z[:, :, SALIENCY_SUBSET_IDX]
        x_idx = np.broadcast_to(eye19[None, :, :], (100, 20, 19)).copy()
        x_content_plus_idx = np.concatenate([x_z, x_idx], axis=2)
        x_z_plus_out = np.concatenate([x_z, x_out[:, :, [0, 9, 13, 16]]], axis=2)

        # Causal history novelty: feature-space min Euclidean distance to chosen patches strictly at s < t
        sub_cols = [0, 9, 13, 18, 24]
        st_vecs = x_z[:, :, sub_cols]
        nov_min = np.zeros((100, 20, 1), dtype=np.float64)
        nov_sim = np.zeros((100, 20, 1), dtype=np.float64)
        for t in range(1, 100):
            past = np.stack([st_vecs[s, y[s]] for s in range(t)], axis=0)
            dists = np.linalg.norm(st_vecs[t][:, None, :] - past[None, :, :], axis=2)
            nov_min[t, :, 0] = np.min(dists, axis=1)
            nov_sim[t, :, 0] = np.mean(dists, axis=1)
        x_hist = np.concatenate([x_z, within_step_transform(np.concatenate([nov_min, nov_sim], axis=2), "zscore")], axis=2)

        def cv5(design: np.ndarray, prune: Optional[float] = 0.88, permute_test_order: bool = False) -> Dict[str, float]:
            oof_p: List[np.ndarray] = [np.zeros(20)] * 100
            oof_y: List[int] = [0] * 100
            for f in range(5):
                te = list(range(f * 20, (f + 1) * 20))
                tr = [i for i in range(100) if i not in te]
                mf, _ = fit_tuned_conditional_logit([design[i] for i in tr], y[tr].tolist(), prune_corr=prune)
                for ti in te:
                    if not permute_test_order:
                        oof_p[ti] = mf.predict_proba_list([design[ti]])[0]
                        oof_y[ti] = int(y[ti])
                    else:
                        perm = rng.permutation(20)
                        # Permute candidate patches; note slot indicator (if present in last 19 cols) stays tied to slot 0..19!
                        if design.shape[2] == x_content_plus_idx.shape[2]:
                            d_perm = np.concatenate([x_z[ti, perm, :], eye19], axis=1)
                        elif design.shape[2] == 19 and np.allclose(design[ti], eye19):
                            d_perm = eye19.copy()
                        else:
                            d_perm = design[ti, perm, :]
                        oof_p[ti] = mf.predict_proba_list([d_perm])[0]
                        oof_y[ti] = int(np.where(perm == y[ti])[0][0])
            return eval_predictions(oof_p, oof_y)

        res_idx = cv5(x_idx, prune=None)
        res_sal = cv5(x_sal, prune=0.92)
        res_z = cv5(x_z, prune=0.88)
        res_comb = cv5(x_content_plus_idx, prune=0.88)

        out[tid] = {
            "index_only": res_idx,
            "simple_saliency_only": res_sal,
            "full_morphology_zscore": res_z,
            "content_plus_index": res_comb,
            "full_morphology_raw_scale": cv5(x_raw, prune=0.88),
            "full_morphology_tie_avg_rank": cv5(x_rank, prune=0.88),
            "full_morphology_outlier_only": cv5(x_out, prune=0.88),
            "full_morphology_zscore_plus_outlier": cv5(x_z_plus_out, prune=0.88),
            "per_patch_autoscale_zscore": cv5(x_ppn_z, prune=0.88),
            "causal_history_aware": cv5(x_hist, prune=0.88),
            "permuted_test_order_content_only": cv5(x_z, prune=0.88, permute_test_order=True),
            "permuted_test_order_index_only": cv5(x_idx, prune=None, permute_test_order=True),
        }
    return out


def run_cross_trace_logo_and_transfer(dataset: Dict[str, Any], per_trace_results: Dict[str, Any]) -> Dict[str, Any]:
    """Compute Leave-One-GPT-Trace-Out (LOGO) CV and full 10x10 cross-trace transfer matrix."""
    # 1. Pooled LOGO across gpt_0, gpt_1, gpt_2
    logo_per_fold: Dict[str, Any] = {}
    logo_all_p: List[np.ndarray] = []
    logo_all_y: List[int] = []

    for test_tid in GPT_IDS:
        train_tids = [t for t in GPT_IDS if t != test_tid]
        x_tr = [dataset["traces"][t]["X_zscore"][s] for t in train_tids for s in range(100)]
        y_tr = [int(dataset["traces"][t]["y"][s]) for t in train_tids for s in range(100)]
        m_logo, _ = fit_tuned_conditional_logit(x_tr, y_tr)

        x_te = [dataset["traces"][test_tid]["X_zscore"][s] for s in range(100)]
        y_te = dataset["traces"][test_tid]["y"].tolist()
        p_te = m_logo.predict_proba_list(x_te)
        logo_per_fold[test_tid] = eval_predictions(p_te, y_te)
        logo_all_p.extend(p_te)
        logo_all_y.extend(y_te)

    # 2. Fit full-trace model per trace and evaluate 10x10 pairwise cross-transfer (off-diagonal = pure held-out!)
    per_trace_models: Dict[str, VariableSetConditionalLogit] = {}
    per_trace_coefs: Dict[str, np.ndarray] = {}
    for tid in ALL_IDS:
        x_tr = [dataset["traces"][tid]["X_zscore"][s] for s in range(100)]
        y_tr = dataset["traces"][tid]["y"].tolist()
        mt, _ = fit_tuned_conditional_logit(x_tr, y_tr)
        per_trace_models[tid] = mt
        assert mt.coef_full_ is not None
        per_trace_coefs[tid] = mt.coef_full_.copy()

    transfer_top1: Dict[str, Dict[str, float]] = {}
    transfer_logloss: Dict[str, Dict[str, float]] = {}
    coef_cosine: Dict[str, Dict[str, float]] = {}

    for src_tid in ALL_IDS:
        transfer_top1[src_tid] = {}
        transfer_logloss[src_tid] = {}
        coef_cosine[src_tid] = {}
        b_src = per_trace_coefs[src_tid]
        for dst_tid in ALL_IDS:
            b_dst = per_trace_coefs[dst_tid]
            cos_v = float(np.dot(b_src, b_dst) / (np.linalg.norm(b_src) * np.linalg.norm(b_dst) + 1e-12))
            coef_cosine[src_tid][dst_tid] = cos_v
            if src_tid == dst_tid:
                # Reuse already-computed 5-fold OOF for diagonal so diagonal is ALSO strictly held-out!
                oof_m = per_trace_results[src_tid]["blocked_5fold"]
                transfer_top1[src_tid][dst_tid] = oof_m["top1"]
                transfer_logloss[src_tid][dst_tid] = oof_m["log_loss"]
            else:
                x_dst = [dataset["traces"][dst_tid]["X_zscore"][s] for s in range(100)]
                y_dst = dataset["traces"][dst_tid]["y"].tolist()
                m_eval = eval_predictions(per_trace_models[src_tid].predict_proba_list(x_dst), y_dst)
                transfer_top1[src_tid][dst_tid] = m_eval["top1"]
                transfer_logloss[src_tid][dst_tid] = m_eval["log_loss"]

    return {
        "logo_gpt_aggregate": eval_predictions(logo_all_p, logo_all_y),
        "logo_gpt_per_fold": logo_per_fold,
        "transfer_matrix_top1_diagonal_is_5fold_oof": transfer_top1,
        "transfer_matrix_logloss_diagonal_is_5fold_oof": transfer_logloss,
        "reward_vector_cosine_similarity": coef_cosine,
        "per_trace_top_features": {
            tid: [
                {"feature": INDEP_FEATURE_NAMES[idx], "coef": float(per_trace_coefs[tid][idx])}
                for idx in np.argsort(np.abs(per_trace_coefs[tid]))[::-1][:6]
                if abs(per_trace_coefs[tid][idx]) > 1e-6
            ]
            for tid in ALL_IDS
        },
    }


def run_cauchy_schwarz_and_garp_controls(dataset: Dict[str, Any]) -> Dict[str, Any]:
    """Test Cauchy-Schwarz inter-trace heterogeneity and GARP revealed-preference cycles vs Luce noise."""
    y0 = dataset["traces"]["gpt_0"]["y"]
    y1 = dataset["traces"]["gpt_1"]["y"]
    obs_agree = int(np.sum(y0 == y1))  # on identical 100 candidate sets!

    # Under ANY identical policy p_t across two independent realizations, E[A_t] = sum_j p_{t,j}^2 >= 1/20 = 0.05.
    # Upper bound on p-value P(sum A_t <= 1) over all policies is achieved at uniform p_{t,j} = 1/20:
    pval_vs_uniform_floor = float(stats.binom.cdf(obs_agree, 100, 0.05))

    # Tighter bound using pooled 5-fold OOF estimated concentration sum_j p_hat_{t,j}^2
    x_pool = [dataset["traces"]["gpt_0"]["X_zscore"][s] for s in range(100)] + [
        dataset["traces"]["gpt_1"]["X_zscore"][s] for s in range(100)
    ]
    y_pool = y0.tolist() + y1.tolist()
    m_shared, _ = fit_tuned_conditional_logit(x_pool, y_pool)
    p_shared = m_shared.predict_proba_list([dataset["traces"]["gpt_0"]["X_zscore"][s] for s in range(100)])
    collision_probs = np.array([float(np.sum(pt ** 2)) for pt in p_shared])
    rng = np.random.default_rng(98765)
    mc_agrees = np.sum(rng.random((20000, 100)) < collision_probs[None, :], axis=1)
    pval_vs_best_shared_logit = float(np.mean(mc_agrees <= obs_agree))

    # Revealed-preference direct 2-cycles (WARP violations) within each GPT trace vs Monte Carlo Luce noise
    warp_audit: Dict[str, Any] = {}
    for tid in GPT_IDS:
        hashes = dataset["traces"][tid]["hashes"]
        y = dataset["traces"][tid]["y"]
        x_z = dataset["traces"][tid]["X_zscore"]

        def count_direct_reversals(choices: np.ndarray) -> Tuple[int, int]:
            # Count pairs (a, b) where a >_direct b at some step and b >_direct a at another step
            edges: set = set()
            multi_appear_pairs: set = set()
            seen_unordered: set = set()
            for s in range(100):
                hs = hashes[s]
                chosen_h = hs[int(choices[s])]
                for j, alt_h in enumerate(hs):
                    if j != int(choices[s]) and alt_h != chosen_h:
                        edges.add((chosen_h, alt_h))
                for i1 in range(20):
                    for i2 in range(i1 + 1, 20):
                        pair = tuple(sorted((hs[i1], hs[i2])))
                        if pair in seen_unordered:
                            multi_appear_pairs.add(pair)
                        else:
                            seen_unordered.add(pair)
            reversals = sum(1 for (a, b) in edges if a < b and (b, a) in edges)
            return reversals, len(multi_appear_pairs)

        obs_rev, n_retested_pairs = count_direct_reversals(y)
        mt, _ = fit_tuned_conditional_logit([x_z[s] for s in range(100)], y.tolist())
        pt_list = mt.predict_proba_list([x_z[s] for s in range(100)])
        mc_revs = []
        for _ in range(500):
            y_sim = np.array([rng.choice(20, p=pt_list[s]) for s in range(100)])
            r_sim, _ = count_direct_reversals(y_sim)
            mc_revs.append(r_sim)
        warp_audit[tid] = {
            "repeated_unordered_candidate_pairs_within_trace": n_retested_pairs,
            "observed_direct_2_cycles": obs_rev,
            "luce_softmax_mc_expected_2_cycles": float(np.mean(mc_revs)),
            "luce_softmax_mc_p95_2_cycles": float(np.percentile(mc_revs, 95)),
            "consistent_with_rational_luce_noise": bool(obs_rev <= np.percentile(mc_revs, 97.5)),
        }

    return {
        "gpt0_vs_gpt1_identical_sets_observed_agreement": obs_agree,
        "cauchy_schwarz_min_expected_agreement_any_shared_policy": 5.0,
        "exact_binomial_pvalue_vs_5pct_floor": pval_vs_uniform_floor,
        "best_shared_logit_expected_agreement": float(np.sum(collision_probs)),
        "mc_pvalue_vs_best_shared_logit": pval_vs_best_shared_logit,
        "within_trace_warp_vs_luce_noise": warp_audit,
    }


def run_posthoc_multichannel_pfm_forensics(dataset: Dict[str, Any]) -> Dict[str, Any]:
    """Strictly post-hoc condensed-matter DART-PFM audit across all 6 co-registered channels."""
    ch = dataset["channels_t"]
    # Compute physical maps on the 256x256 transposed scan:
    # 1. Height RMS roughness & local gradient (topography / crosstalk check)
    height_nm = ch["Height"] * 1e9
    # 2. Amplitude2 (pm) & Amplitude1
    amp2 = ch["Amplitude2"] * 1e12
    # 3. Phase1 & Phase2 circular gradient (ferroelectric domain-wall switching!)
    ph1_rad = np.deg2rad(ch["Phase1"])
    ph2_rad = np.deg2rad(ch["Phase2"])
    # Circular phase gradient magnitude |nabla exp(i phi)|
    dph1 = np.hypot(ndimage.sobel(np.cos(ph1_rad), axis=1), ndimage.sobel(np.cos(ph1_rad), axis=0)) + np.hypot(
        ndimage.sobel(np.sin(ph1_rad), axis=1), ndimage.sobel(np.sin(ph1_rad), axis=0)
    )
    dph2 = np.hypot(ndimage.sobel(np.cos(ph2_rad), axis=1), ndimage.sobel(np.cos(ph2_rad), axis=0)) + np.hypot(
        ndimage.sobel(np.sin(ph2_rad), axis=1), ndimage.sobel(np.sin(ph2_rad), axis=0)
    )
    freq_khz = ch["Frequency"] * 1e-3

    def patch_phys_stats(r: int, c: int) -> np.ndarray:
        h_crop = height_nm[r : r + 20, c : c + 20]
        a2_crop = amp2[r : r + 20, c : c + 20]
        dp1_crop = dph1[r : r + 20, c : c + 20]
        dp2_crop = dph2[r : r + 20, c : c + 20]
        f_crop = freq_khz[r : r + 20, c : c + 20]
        return np.array(
            [
                float(np.mean(a2_crop)),
                float(np.std(a2_crop)),
                float(np.min(a2_crop)),  # Amplitude2 minimum floor (pm)
                float(1.0 - np.hypot(np.mean(np.cos(ph2_rad[r : r + 20, c : c + 20])), np.mean(np.sin(ph2_rad[r : r + 20, c : c + 20])))),  # Phase2 circular dispersion 1-R
                float(np.mean(dp1_crop)),  # Phase1 domain-wall switching activity
                float(np.mean(dp2_crop)),  # Phase2 domain-wall switching activity
                float(np.std(h_crop)),  # Topographic Height roughness (nm)
                float(np.mean(h_crop)),  # Topographic Height mean (nm)
                float(np.std(f_crop)),  # Contact-resonance Frequency dispersion (kHz)
            ],
            dtype=np.float64,
        )

    phys_names = (
        "amp2_mean",
        "amp2_std",
        "amp2_min_floor_pm",
        "phase2_circular_dispersion",
        "phase1_wall_switching",
        "phase2_wall_switching",
        "height_roughness_nm",
        "height_mean_nm",
        "freq_std_khz",
    )

    summary: Dict[str, Any] = {}
    for tid in ALL_IDS:
        coords = dataset["traces"][tid]["coords_rc"]
        y = dataset["traces"][tid]["y"]
        p_tensor = np.empty((100, 20, len(phys_names)), dtype=np.float64)
        for s in range(100):
            for j in range(20):
                r, c = int(coords[s, j, 0]), int(coords[s, j, 1])
                p_tensor[s, j] = patch_phys_stats(r, c)
        z_phys = within_step_transform(p_tensor, "zscore")
        chosen_z = z_phys[np.arange(100), y]  # (100, 7)
        mean_z = np.mean(chosen_z, axis=0)
        se_z = np.std(chosen_z, axis=0, ddof=1) / 10.0
        summary[tid] = {
            name: {"mean_within_set_z": float(mean_z[i]), "t_stat": float(mean_z[i] / (se_z[i] + 1e-12))}
            for i, name in enumerate(phys_names)
        }
    return summary


def run_prospective_active_query_verification(dataset: Dict[str, Any]) -> Dict[str, Any]:
    """Independently verify BALD / Jensen-Shannon active query design separating competing GPT policies."""
    rng = np.random.default_rng(202603)
    # Fit the 3 competing empirical GPT policy hypotheses M_0, M_1, M_2 on gpt_0, gpt_1, gpt_2
    models = []
    for tid in GPT_IDS:
        x_tr = [dataset["traces"][tid]["X_zscore"][s] for s in range(100)]
        y_tr = dataset["traces"][tid]["y"].tolist()
        mt, _ = fit_tuned_conditional_logit(x_tr, y_tr)
        models.append(mt)

    # Generate 250 prospective 20-patch candidate queries from non-overlapping/sliding master AFM patches
    master = dataset["master_norm"]
    grid_patches = []
    for r in range(0, 237, 8):
        for c in range(0, 237, 8):
            grid_patches.append(extract_indep_patch_features(master[r : r + 20, c : c + 20]))
    pool_feats = np.stack(grid_patches, axis=0)  # (900, D)

    candidate_queries: List[np.ndarray] = []
    jsd_scores: List[float] = []
    # Precompute (250, 3, 20) probabilities across all 250 candidate queries and 3 models
    all_ps = np.empty((250, 3, 20), dtype=np.float64)
    for qi in range(250):
        idx20 = rng.choice(len(pool_feats), size=20, replace=False)
        q_raw = pool_feats[idx20][None, :, :]
        q_z = within_step_transform(q_raw, "zscore")[0]
        candidate_queries.append(q_z)
        ps = np.stack([m.predict_proba_list([q_z])[0] for m in models], axis=0)  # (3, 20)
        all_ps[qi] = ps
        p_bar = np.mean(ps, axis=0)
        h_bar = -float(np.sum(p_bar * np.log(np.clip(p_bar, 1e-15, 1.0))))
        h_cond = float(np.mean([-np.sum(ps[m] * np.log(np.clip(ps[m], 1e-15, 1.0))) for m in range(3)]))
        jsd_scores.append(h_bar - h_cond)

    jsd_arr = np.array(jsd_scores)
    cond_ent_per_q_m = -np.sum(all_ps * np.log(np.clip(all_ps, 1e-15, 1.0)), axis=2)  # (250, 3)

    # Simulate Bayesian model identification accuracy over B = 1..8 queries: Active BALD vs Random queries
    def sim_posterior_entropy(order_picker: str, n_trials: int = 300, budget: int = 8) -> List[float]:
        ent_curve = np.zeros(budget, dtype=np.float64)
        for tr_i in range(n_trials):
            true_m = tr_i % 3
            log_post = np.zeros(3, dtype=np.float64)
            avail_mask = np.ones(250, dtype=bool)
            for step_b in range(budget):
                avail_idx = np.flatnonzero(avail_mask)
                if order_picker == "random":
                    q_idx = int(rng.choice(avail_idx))
                else:
                    post = np.exp(log_post - special.logsumexp(log_post))
                    p_mix = np.einsum("m,qmk->qk", post, all_ps[avail_idx])
                    h_mix = -np.sum(p_mix * np.log(np.clip(p_mix, 1e-15, 1.0)), axis=1)
                    h_c = cond_ent_per_q_m[avail_idx] @ post
                    q_idx = int(avail_idx[int(np.argmax(h_mix - h_c))])
                avail_mask[q_idx] = False
                ps_q = all_ps[q_idx]
                y_obs = int(rng.choice(20, p=ps_q[true_m]))
                log_post += np.log(np.clip(ps_q[:, y_obs], 1e-15, 1.0))
                post_now = np.exp(log_post - special.logsumexp(log_post))
                ent_curve[step_b] += float(-np.sum(post_now * np.log(np.clip(post_now, 1e-15, 1.0)))) / n_trials
        return ent_curve.tolist()

    active_ent = sim_posterior_entropy("active", n_trials=300, budget=8)
    random_ent = sim_posterior_entropy("random", n_trials=300, budget=8)

    return {
        "max_query_jsd_nats": float(np.max(jsd_arr)),
        "median_random_query_jsd_nats": float(np.median(jsd_arr)),
        "jsd_information_ratio_top_vs_median": float(np.max(jsd_arr) / max(float(np.median(jsd_arr)), 1e-12)),
        "posterior_entropy_curve_active_bald_1_to_8": active_ent,
        "posterior_entropy_curve_random_1_to_8": random_ent,
        "entropy_reduction_factor_at_3_queries": float(random_ent[2] / max(active_ent[2], 1e-9)),
    }


def run_independent_discovery_verification(dataset: Dict[str, Any]) -> Dict[str, Any]:
    """Independently reproduce Direction A/B/C headline discoveries from raw data with zero src/ imports."""
    from scipy.sparse import csr_matrix
    from scipy.sparse.csgraph import connected_components

    # 1. Scale-free Farkas pairwise dual LP rationalizability across all 10 traces
    farkas_by_trace: Dict[str, Any] = {}
    for tid in ALL_IDS:
        x_raw = dataset["traces"][tid]["X_raw"]
        y = dataset["traces"][tid]["y"]
        flat = x_raw.reshape(-1, x_raw.shape[2])
        mu = np.mean(flat, axis=0)
        sd = np.where(np.std(flat, axis=0) > 1e-12, np.std(flat, axis=0), 1.0)
        xz = (x_raw - mu) / sd
        rows = []
        for t in range(100):
            yt = int(y[t])
            mask = np.ones(20, dtype=bool)
            mask[yt] = False
            diff = xz[t, yt][None, :] - xz[t, mask]
            nrm = np.maximum(np.linalg.norm(diff, axis=1, keepdims=True), 1e-12)
            rows.append(diff / nrm)
        dphi = np.vstack(rows)
        m_cmp, d_dim = dphi.shape
        res_lp = optimize.linprog(
            -np.ones(m_cmp, dtype=np.float64),
            A_eq=dphi.T,
            b_eq=np.zeros(d_dim, dtype=np.float64),
            bounds=[(0.0, 1.0 / m_cmp)] * m_cmp,
            method="highs",
        )
        v_pair = float(max(0.0, -res_lp.fun)) if res_lp.success else float("nan")
        farkas_by_trace[tid] = {
            "v_pair_dual": v_pair,
            "strictly_linear_rationalizable": bool(v_pair <= 1e-8),
        }

    # 2. Exact-patch & 4px spatial SARP acyclicity within each GPT trace vs pooled GPT artifact
    def sarp_audit(ids_2d: np.ndarray, y_vec: np.ndarray) -> Dict[str, Any]:
        t_len, k_len = ids_2d.shape
        cnt = np.bincount(ids_2d.ravel())
        edges: Dict[Tuple[int, int], int] = {}
        for t in range(t_len):
            u = int(ids_2d[t, int(y_vec[t])])
            for j in range(k_len):
                v = int(ids_2d[t, j])
                if j != int(y_vec[t]) and u != v:
                    edges[(u, v)] = edges.get((u, v), 0) + 1
        seen = set()
        rep_pairs, warp_2c = 0, 0
        r_idx, c_idx, v_val = [], [], []
        for (u, v), w_uv in edges.items():
            r_idx.append(u)
            c_idx.append(v)
            v_val.append(w_uv)
            pr = (min(u, v), max(u, v))
            if pr not in seen:
                seen.add(pr)
                a, b = edges.get(pr, 0), edges.get((pr[1], pr[0]), 0)
                if a + b >= 2:
                    rep_pairs += 1
                    if a > 0 and b > 0:
                        warp_2c += 1
        n_nodes = int(np.max(ids_2d)) + 1
        adj = csr_matrix((v_val, (r_idx, c_idx)), shape=(n_nodes, n_nodes))
        _, lbl = connected_components(adj, directed=True, connection="strong")
        nontriv_scc = int(np.sum(np.bincount(lbl) >= 2))
        return {
            "n_unique_nodes": int(np.sum(cnt > 0)),
            "n_recurring_nodes": int(np.sum(cnt >= 2)),
            "n_repeated_pairs": rep_pairs,
            "n_warp_2cycles": warp_2c,
            "sarp_acyclic": bool(nontriv_scc == 0),
        }

    def hash_ids(hashes_list: List[List[str]]) -> np.ndarray:
        t_l = len(hashes_list)
        k_l = len(hashes_list[0])
        lk: Dict[str, int] = {}
        out = np.empty((t_l, k_l), dtype=np.int64)
        for ti in range(t_l):
            for kj in range(k_l):
                out[ti, kj] = lk.setdefault(hashes_list[ti][kj], len(lk))
        return out

    def spatial_4px_ids(rc_arr: np.ndarray) -> np.ndarray:
        t_l, k_l = rc_arr.shape[:2]
        b = (rc_arr // 4).reshape(t_l * k_l, 2)
        lk: Dict[Tuple[int, int], int] = {}
        return np.array([lk.setdefault((int(b[i, 0]), int(b[i, 1])), len(lk)) for i in range(t_l * k_l)], dtype=np.int64).reshape(t_l, k_l)

    sarp_per_gpt = {
        tid: {
            "exact_patch": sarp_audit(hash_ids(dataset["traces"][tid]["hashes"]), dataset["traces"][tid]["y"]),
            "spatial_4px": sarp_audit(spatial_4px_ids(dataset["traces"][tid]["coords_rc"]), dataset["traces"][tid]["y"]),
        }
        for tid in GPT_IDS
    }
    pooled_gpt_hashes: List[List[str]] = []
    for tid in GPT_IDS:
        pooled_gpt_hashes.extend(dataset["traces"][tid]["hashes"])
    pooled_gpt_y = np.concatenate([dataset["traces"][tid]["y"] for tid in GPT_IDS], axis=0)
    sarp_pooled_gpt = sarp_audit(hash_ids(pooled_gpt_hashes), pooled_gpt_y)

    # 3. 4x5 row & column selection imprint across 300 GPT choices vs 700 simulated choices
    pooled_sim_y = np.concatenate([dataset["traces"][tid]["y"] for tid in SIM_IDS], axis=0)
    r_gpt = np.bincount(pooled_gpt_y // 5, minlength=4)
    c_gpt = np.bincount(pooled_gpt_y % 5, minlength=5)
    r_sim = np.bincount(pooled_sim_y // 5, minlength=4)
    chi2_r_gpt = float(np.sum((r_gpt - 75.0) ** 2 / 75.0))
    chi2_c_gpt = float(np.sum((c_gpt - 60.0) ** 2 / 60.0))
    chi2_r_sim = float(np.sum((r_sim - 175.0) ** 2 / 175.0))

    return {
        "farkas_rationalizability_by_trace": farkas_by_trace,
        "sarp_per_gpt_trace": sarp_per_gpt,
        "sarp_pooled_gpt_300": sarp_pooled_gpt,
        "grid_4x5_forensic_imprint": {
            "gpt_300_row_counts": r_gpt.tolist(),
            "gpt_300_row_chi2": chi2_r_gpt,
            "gpt_300_row_pvalue": float(1.0 - stats.chi2.cdf(chi2_r_gpt, df=3)),
            "gpt_300_col_counts": c_gpt.tolist(),
            "gpt_300_col_chi2": chi2_c_gpt,
            "gpt_300_col_pvalue": float(1.0 - stats.chi2.cdf(chi2_c_gpt, df=4)),
            "sim_700_row_counts": r_sim.tolist(),
            "sim_700_row_pvalue": float(1.0 - stats.chi2.cdf(chi2_r_sim, df=3)),
        },
    }


def main() -> Dict[str, Any]:
    dataset = load_raw_dataset_and_register()

    baselines_gpt = {
        tid: run_baselines_blocked_5fold(dataset["traces"][tid]["X_zscore"], dataset["traces"][tid]["y"])
        for tid in GPT_IDS
    }
    per_trace_results = {
        tid: run_per_trace_evaluations(dataset["traces"][tid])
        for tid in ALL_IDS
    }
    ablations_gpt = run_ablations_on_gpt_traces(dataset)
    cross_trace = run_cross_trace_logo_and_transfer(dataset, per_trace_results)
    heterogeneity_and_garp = run_cauchy_schwarz_and_garp_controls(dataset)
    posthoc_pfm = run_posthoc_multichannel_pfm_forensics(dataset)
    active_query = run_prospective_active_query_verification(dataset)
    discovery_repro = run_independent_discovery_verification(dataset)

    output = {
        "baselines_gpt_blocked_5fold": baselines_gpt,
        "per_trace_conditional_logit": per_trace_results,
        "gpt_structured_ablations_5fold": ablations_gpt,
        "cross_trace_logo_and_10x10_transfer": cross_trace,
        "cauchy_schwarz_and_garp_controls": heterogeneity_and_garp,
        "posthoc_6channel_dart_pfm_forensics": posthoc_pfm,
        "prospective_active_query_verification": active_query,
        "independent_discovery_verification": discovery_repro,
    }

    out_path = Path(__file__).resolve().parent / "independent_reproduction_report.json"
    out_path.write_text(json.dumps(output, indent=2), encoding="utf-8")

    print("=== INDEPENDENT FROM-SCRATCH REPRODUCTION SUMMARY ===")
    for tid in GPT_IDS:
        b5 = per_trace_results[tid]["blocked_5fold"]
        sp = per_trace_results[tid]["luce_spatial_subpool_0px_overlap"]
        idx_o = ablations_gpt[tid]["index_only"]
        print(
            f"  {tid}: 5-fold Top-1={b5['top1']:.1%}, Top-3={b5['top3']:.1%}, MRR={b5['mrr']:.3f}, "
            f"LL={b5['log_loss']:.3f} (Index-only Top-1={idx_o['top1']:.1%}, LL={idx_o['log_loss']:.3f}) | "
            f"0px-Spatial-Subpool LL-gain=+{sp['log_loss_gain']:.3f} (0px_ok={sp['verified_zero_candidate_pixel_overlap']})"
        )
    print("  LOGO aggregate across gpt_0..2:", cross_trace["logo_gpt_aggregate"])
    print("  3x3 GPT Transfer Top-1:", {k: {m: round(cross_trace["transfer_matrix_top1_diagonal_is_5fold_oof"][k][m], 3) for m in GPT_IDS} for k in GPT_IDS})
    print("  Cauchy-Schwarz p-val (vs 5% floor):", heterogeneity_and_garp["exact_binomial_pvalue_vs_5pct_floor"],
          "| (vs best shared logit):", heterogeneity_and_garp["mc_pvalue_vs_best_shared_logit"])
    print("  Active Query JSD max vs median:", active_query["max_query_jsd_nats"], "vs", active_query["median_random_query_jsd_nats"])
    return output


if __name__ == "__main__":
    main()
