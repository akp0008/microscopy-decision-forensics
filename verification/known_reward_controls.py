"""Ground-truth synthetic control suite for Decision-Making Forensics (Challenge 1.3).

Author: Ayush Kumar Pandey, Department of Physics, Indian Institute of Technology Roorkee, India.

Constructs synthetic decision traces over real (when available in data/raw/) or synthetic
20-patch DART-AFM candidate sets under five known ground-truth mechanisms:
  (a) Sparse linear AFM morphology reward
  (b) Pure display-index bias (zero physical content dependence)
  (c) Contextual within-set outlier / Parducci rank reward
  (d) Causal history-dependent novelty-seeking policy
  (e) Collinear feature pair to test Fisher sloppy directions & identifiability bounds

Also provides independent, self-contained Conditional Logit (Plackett-Luce) and
Identifiability solvers to validate recovery and falsify overclaims without circularity.
"""

from __future__ import annotations

import glob
import json
import os
import pickle
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy import ndimage, optimize, special, stats


WORKSPACE_ROOT = Path(__file__).resolve().parents[1]
RAW_DATA_DIR = WORKSPACE_ROOT / "data" / "raw"

REFERENCE_FEATURE_NAMES: Tuple[str, ...] = (
    "mean_intensity",
    "rms_roughness_rq",
    "mean_abs_roughness_ra",
    "robust_iqr",
    "skewness",
    "sobel_grad_mean",
    "laplacian_energy",
    "shannon_entropy",
    "psd_high_ratio",
    "anisotropy_coherence",
    "center_border_contrast",
)


def _generate_synthetic_afm_patch(rng: np.random.Generator, size: int = 32) -> np.ndarray:
    """Synthesize a realistic 2D DART-AFM-like patch with domain walls, grains, pits, and noise."""
    yy, xx = np.mgrid[-1.0:1.0:complex(0, size), -1.0:1.0:complex(0, size)]
    patch = np.zeros((size, size), dtype=np.float64)

    regime = int(rng.integers(0, 5))
    theta = float(rng.uniform(0.0, np.pi))
    rot_x = xx * np.cos(theta) + yy * np.sin(theta)
    rot_y = -xx * np.sin(theta) + yy * np.cos(theta)

    if regime == 0:
        # Sharp curved domain wall
        bend = float(rng.uniform(-0.45, 0.45))
        offset = float(rng.uniform(-0.5, 0.5))
        width = float(rng.uniform(0.05, 0.18))
        amp = float(rng.uniform(0.25, 0.85))
        patch += amp * np.tanh((rot_x + bend * (rot_y ** 2) - offset) / width)
    elif regime == 1:
        # Periodic stripe domains (anisotropic)
        freq = float(rng.uniform(2.0, 6.5))
        amp = float(rng.uniform(0.2, 0.7))
        phase = float(rng.uniform(0.0, 2.0 * np.pi))
        patch += amp * np.sin(np.pi * freq * rot_x + phase)
    elif regime == 2:
        # Localized pits / blobs / defects
        n_blobs = int(rng.integers(1, 5))
        for _ in range(n_blobs):
            cx = float(rng.uniform(-0.7, 0.7))
            cy = float(rng.uniform(-0.7, 0.7))
            sigma = float(rng.uniform(0.10, 0.28))
            sign = float(rng.choice([-1.0, 1.0])) * float(rng.uniform(0.3, 0.9))
            patch += sign * np.exp(-((xx - cx) ** 2 + (yy - cy) ** 2) / (2.0 * sigma ** 2))
    elif regime == 3:
        # Smooth terrace + low-frequency background tilt
        slope_x = float(rng.uniform(-0.4, 0.4))
        slope_y = float(rng.uniform(-0.4, 0.4))
        patch += slope_x * xx + slope_y * yy
    else:
        # Multi-grain rough morphology via filtered random field
        raw = rng.normal(0.0, 1.0, size=(size, size))
        sigma_px = float(rng.uniform(1.0, 3.2))
        patch += float(rng.uniform(0.3, 1.0)) * ndimage.gaussian_filter(raw, sigma=sigma_px)

    # Add fine scan/thermal noise and baseline offset
    noise_level = float(rng.uniform(0.02, 0.14))
    patch += rng.normal(0.0, noise_level, size=(size, size))
    base_level = float(rng.uniform(0.15, 0.85))
    scale_level = float(rng.uniform(0.10, 0.45))

    p_std = float(np.std(patch)) + 1e-8
    patch = base_level + scale_level * (patch - float(np.mean(patch))) / (2.5 * p_std)
    return np.clip(patch, 0.0, 1.0)


def load_candidate_sets(
    n_steps: int = 240,
    n_candidates: int = 20,
    patch_size: int = 32,
    source: str = "auto",
    seed: int = 20261218,
    raw_dir: Optional[Path] = None,
) -> Tuple[np.ndarray, str]:
    """Load real 20-patch candidate sets (stripping all labels/scores) or synthesize AFM sets.

    CRITICAL ANTI-LEAKAGE GUARANTEE:
    Only `step_data["patches"]` is ever read from raw pickle files.
    `selected_candidate`, `selected_patch`, `position`, and `score` are NEVER accessed.

    Returns
    -------
    candidate_sets : np.ndarray of shape (n_steps, n_candidates, H, W)
    resolved_source : str ("real_raw" or "synthetic_afm")
    """
    rng = np.random.default_rng(seed)
    target_dir = Path(raw_dir) if raw_dir is not None else RAW_DATA_DIR

    if source in ("auto", "real"):
        pkl_paths = sorted(glob.glob(str(target_dir / "*decision_trace_*.pkl")))
        if pkl_paths:
            collected: List[np.ndarray] = []
            for pkl_path in pkl_paths:
                with open(pkl_path, "rb") as fh:
                    trace_obj = pickle.load(fh)
                if isinstance(trace_obj, dict):
                    ordered_steps = [trace_obj[k] for k in sorted(trace_obj.keys())]
                else:
                    ordered_steps = list(trace_obj)
                for step_record in ordered_steps:
                    # Strictly extract ONLY candidate patches
                    raw_patches = np.asarray(step_record["patches"], dtype=np.float64)
                    if raw_patches.ndim == 3 and raw_patches.shape[0] == n_candidates:
                        collected.append(raw_patches)
            if collected:
                bank = np.stack(collected, axis=0)
                if bank.shape[0] >= n_steps:
                    chosen_idx = rng.choice(bank.shape[0], size=n_steps, replace=False)
                else:
                    chosen_idx = rng.choice(bank.shape[0], size=n_steps, replace=True)
                return bank[chosen_idx].copy(), "real_raw"
        if source == "real":
            raise FileNotFoundError(f"Requested real candidate sets, none found in {target_dir}")

    synth = np.empty((n_steps, n_candidates, patch_size, patch_size), dtype=np.float64)
    for t in range(n_steps):
        for j in range(n_candidates):
            synth[t, j] = _generate_synthetic_afm_patch(rng, size=patch_size)
    return synth, "synthetic_afm"


def extract_single_patch_features(patch: np.ndarray) -> np.ndarray:
    """Extract 11 physically interpretable 2D AFM morphology descriptors from one patch."""
    p = np.asarray(patch, dtype=np.float64)
    h, w = p.shape
    mean_val = float(np.mean(p))
    centered = p - mean_val
    rq = float(np.sqrt(np.mean(centered ** 2)))
    ra = float(np.mean(np.abs(centered)))
    q75, q25 = np.percentile(p, [75.0, 25.0])
    iqr = float(q75 - q25)

    if rq > 1e-10:
        skew = float(np.mean((centered / rq) ** 3))
    else:
        skew = 0.0

    # Gradient & edge energy (Sobel)
    gx = ndimage.sobel(p, axis=1, mode="nearest") / 8.0
    gy = ndimage.sobel(p, axis=0, mode="nearest") / 8.0
    grad_mag = np.hypot(gx, gy)
    sobel_mean = float(np.mean(grad_mag))

    # Curvature / 2nd-derivative energy (Laplacian)
    lap = ndimage.laplace(p, mode="nearest")
    lap_energy = float(np.sqrt(np.mean(lap ** 2)))

    # Shannon histogram entropy (normalized per-patch min-max so pure texture is captured)
    p_min, p_max = float(np.min(p)), float(np.max(p))
    if p_max - p_min > 1e-10:
        p_norm = (p - p_min) / (p_max - p_min)
        hist, _ = np.histogram(p_norm, bins=16, range=(0.0, 1.0))
        probs = hist.astype(np.float64) / float(p.size)
        probs = probs[probs > 0]
        entropy = float(-np.sum(probs * np.log2(probs)))
    else:
        entropy = 0.0

    # 2D radially averaged high-frequency PSD fraction
    fft2 = np.fft.fftshift(np.fft.fft2(centered))
    psd = np.abs(fft2) ** 2
    cy, cx = h // 2, w // 2
    yy, xx = np.ogrid[:h, :w]
    rad = np.hypot(yy - cy, xx - cx)
    r_max = max(min(cy, cx), 1)
    total_power = float(np.sum(psd[rad > 0])) + 1e-12
    high_power = float(np.sum(psd[rad >= 0.45 * r_max]))
    psd_high_ratio = high_power / total_power

    # Structure tensor anisotropy coherence: (lambda1 - lambda2) / (lambda1 + lambda2)
    j_xx = float(np.mean(gx * gx))
    j_yy = float(np.mean(gy * gy))
    j_xy = float(np.mean(gx * gy))
    trace = j_xx + j_yy
    if trace > 1e-12:
        disc = np.sqrt(max((j_xx - j_yy) ** 2 + 4.0 * (j_xy ** 2), 0.0))
        coherence = float(disc / trace)
    else:
        coherence = 0.0

    # Internal spatial arrangement: center vs border gradient contrast
    bh = max(h // 4, 1)
    bw = max(w // 4, 1)
    center_mask = np.zeros((h, w), dtype=bool)
    center_mask[bh : h - bh, bw : w - bw] = True
    center_grad = float(np.mean(grad_mag[center_mask])) if np.any(center_mask) else sobel_mean
    border_grad = float(np.mean(grad_mag[~center_mask])) if np.any(~center_mask) else sobel_mean
    center_border_contrast = (center_grad - border_grad) / (sobel_mean + 1e-8)

    return np.array(
        [
            mean_val,
            rq,
            ra,
            iqr,
            skew,
            sobel_mean,
            lap_energy,
            entropy,
            psd_high_ratio,
            coherence,
            center_border_contrast,
        ],
        dtype=np.float64,
    )


def extract_reference_afm_features(candidate_sets: np.ndarray) -> np.ndarray:
    """Extract reference morphology features of shape (T, K, P) from candidate_sets (T, K, H, W)."""
    arr = np.asarray(candidate_sets, dtype=np.float64)
    if arr.ndim == 3:
        # Single step (K, H, W)
        return np.stack([extract_single_patch_features(arr[j]) for j in range(arr.shape[0])], axis=0)
    t_steps, k_cands = arr.shape[:2]
    p_dim = len(REFERENCE_FEATURE_NAMES)
    out = np.empty((t_steps, k_cands, p_dim), dtype=np.float64)
    for t in range(t_steps):
        for j in range(k_cands):
            out[t, j] = extract_single_patch_features(arr[t, j])
    return out


def compute_choice_metrics(probs: np.ndarray, y_true: np.ndarray) -> Dict[str, float]:
    """Compute Choice Log-Loss, Top-1 Accuracy, Top-3 Accuracy, and MRR."""
    p = np.asarray(probs, dtype=np.float64)
    y = np.asarray(y_true, dtype=np.int64)
    t_steps, k_cands = p.shape
    clipped = np.clip(p, 1e-15, 1.0)
    clipped = clipped / np.sum(clipped, axis=1, keepdims=True)

    chosen_p = clipped[np.arange(t_steps), y]
    log_loss = float(-np.mean(np.log(chosen_p)))

    # Deterministic tie-breaking via argsort descending
    order = np.argsort(-p, axis=1, kind="mergesort")
    top1 = float(np.mean(order[:, 0] == y))
    top_k = min(3, k_cands)
    top3 = float(np.mean(np.any(order[:, :top_k] == y[:, None], axis=1)))

    # Rank of true choice (1-based)
    ranks = np.empty(t_steps, dtype=np.float64)
    for t in range(t_steps):
        pos = np.where(order[t] == y[t])[0]
        ranks[t] = float(pos[0] + 1)
    mrr = float(np.mean(1.0 / ranks))

    return {
        "log_loss": log_loss,
        "top1_accuracy": top1,
        "top3_accuracy": top3,
        "mrr": mrr,
        "null_log_loss": float(np.log(k_cands)),
        "log_loss_gain_over_null": float(np.log(k_cands) - log_loss),
    }


class IndependentConditionalLogit:
    """Self-contained, leak-free Plackett-Luce / Conditional Logit estimator.

    Supports L2, L1, and ElasticNet penalties solved to high precision via L-BFGS-B
    (using exact split-variable orthant formulation beta = u - v, u >= 0, v >= 0 when l1 > 0),
    with feature scaling fit STRICTLY on training data.
    """

    def __init__(
        self,
        l2: float = 1e-2,
        l1: float = 0.0,
        standardize: bool = True,
        max_iter: int = 1000,
    ) -> None:
        self.l2 = float(l2)
        self.l1 = float(l1)
        self.standardize = bool(standardize)
        self.max_iter = int(max_iter)
        self.mean_: Optional[np.ndarray] = None
        self.scale_: Optional[np.ndarray] = None
        self.coef_: Optional[np.ndarray] = None
        self.coef_raw_: Optional[np.ndarray] = None

    def _fit_transform(self, phi: np.ndarray) -> np.ndarray:
        t_steps, k_cands, p_dim = phi.shape
        if self.standardize:
            flat = phi.reshape(t_steps * k_cands, p_dim)
            self.mean_ = np.mean(flat, axis=0)
            scale = np.std(flat, axis=0)
            self.scale_ = np.where(scale > 1e-10, scale, 1.0)
            return (phi - self.mean_) / self.scale_
        self.mean_ = np.zeros(p_dim, dtype=np.float64)
        self.scale_ = np.ones(p_dim, dtype=np.float64)
        return phi.copy()

    def _transform(self, phi: np.ndarray) -> np.ndarray:
        if self.mean_ is None or self.scale_ is None:
            raise RuntimeError("Model must be fit before calling transform/predict.")
        return (phi - self.mean_) / self.scale_

    @staticmethod
    def _nll_and_grad(
        beta: np.ndarray,
        x_scaled: np.ndarray,
        y: np.ndarray,
        l2: float,
    ) -> Tuple[float, np.ndarray]:
        t_steps = x_scaled.shape[0]
        utilities = np.einsum("tkp,p->tk", x_scaled, beta)
        lse = special.logsumexp(utilities, axis=1)
        chosen_u = utilities[np.arange(t_steps), y]
        nll = -np.mean(chosen_u - lse) + 0.5 * l2 * float(np.dot(beta, beta))

        probs = np.exp(utilities - lse[:, None])
        # Gradient: -(1/T) sum_t (x_{t, y_t} - sum_k p_{t,k} x_{t,k}) + l2 * beta
        expected_x = np.einsum("tk,tkp->tp", probs, x_scaled)
        chosen_x = x_scaled[np.arange(t_steps), y]
        grad = -np.mean(chosen_x - expected_x, axis=0) + l2 * beta
        return float(nll), grad

    def fit(self, phi_train: np.ndarray, y_train: np.ndarray) -> "IndependentConditionalLogit":
        phi = np.asarray(phi_train, dtype=np.float64)
        y = np.asarray(y_train, dtype=np.int64)
        x_scaled = self._fit_transform(phi)
        p_dim = x_scaled.shape[2]

        if self.l1 <= 0.0:
            res = optimize.minimize(
                fun=lambda b: self._nll_and_grad(b, x_scaled, y, self.l2),
                x0=np.zeros(p_dim, dtype=np.float64),
                jac=True,
                method="L-BFGS-B",
                options={"maxiter": self.max_iter, "ftol": 1e-12, "gtol": 1e-9},
            )
            beta_hat = res.x
        else:
            # Exact smooth constrained formulation: beta = u - v, u >= 0, v >= 0
            def obj_uv(uv: np.ndarray) -> Tuple[float, np.ndarray]:
                u = uv[:p_dim]
                v = uv[p_dim:]
                beta = u - v
                nll, grad_b = self._nll_and_grad(beta, x_scaled, y, self.l2)
                loss = nll + self.l1 * float(np.sum(u + v))
                grad_u = grad_b + self.l1
                grad_v = -grad_b + self.l1
                return loss, np.concatenate([grad_u, grad_v])

            bounds = [(0.0, None)] * (2 * p_dim)
            res = optimize.minimize(
                fun=obj_uv,
                x0=np.zeros(2 * p_dim, dtype=np.float64),
                jac=True,
                method="L-BFGS-B",
                bounds=bounds,
                options={"maxiter": self.max_iter, "ftol": 1e-12, "gtol": 1e-9},
            )
            beta_hat = res.x[:p_dim] - res.x[p_dim:]
            beta_hat[np.abs(beta_hat) < 1e-8] = 0.0

        self.coef_ = beta_hat
        self.coef_raw_ = beta_hat / self.scale_
        return self

    def predict_proba(self, phi_test: np.ndarray) -> np.ndarray:
        if self.coef_ is None:
            raise RuntimeError("Model must be fit before predict_proba.")
        x_scaled = self._transform(np.asarray(phi_test, dtype=np.float64))
        utilities = np.einsum("tkp,p->tk", x_scaled, self.coef_)
        lse = special.logsumexp(utilities, axis=1, keepdims=True)
        return np.exp(utilities - lse)

    def fisher_information(self, phi: np.ndarray, scaled: bool = True) -> np.ndarray:
        """Compute exact Fisher Information Matrix I(beta_hat) = sum_t Phi_t^T (diag(p_t) - p_t p_t^T) Phi_t."""
        if self.coef_ is None:
            raise RuntimeError("Model must be fit before fisher_information.")
        arr = np.asarray(phi, dtype=np.float64)
        x_mat = self._transform(arr) if scaled else arr
        beta = self.coef_ if scaled else self.coef_raw_
        assert beta is not None

        utilities = np.einsum("tkp,p->tk", x_mat, beta)
        lse = special.logsumexp(utilities, axis=1, keepdims=True)
        probs = np.exp(utilities - lse)

        p_dim = x_mat.shape[2]
        fim = np.zeros((p_dim, p_dim), dtype=np.float64)
        for t in range(x_mat.shape[0]):
            pt = probs[t]
            xt = x_mat[t]
            mean_xt = pt @ xt
            centered_xt = xt - mean_xt[None, :]
            fim += (centered_xt * pt[:, None]).T @ centered_xt
        return fim


class IndependentIdentifiabilityAnalyzer:
    """Independent polyhedral & Fisher/profile-likelihood identifiability verifier."""

    @staticmethod
    def chebyshev_polyhedral_rationalizability(
        phi: np.ndarray,
        y: np.ndarray,
    ) -> Dict[str, Any]:
        """Test deterministic linear rationalizability over [-1, 1]^P via Chebyshev max-margin LP.

        Solves:
            max_{beta, m}  m
            s.t. (phi_{t, y_t} - phi_{t, k})^T beta >= m   for all t, k != y_t
                 -1 <= beta_i <= 1,  m >= 0

        If m* > 0, all T choices are strictly rationalizable by a single deterministic linear
        utility with zero pairwise violations. Otherwise solves minimum hinge-violation LP
        under unit-margin normalization (phi_{t, y_t} - phi_{t, k})^T beta + xi_{t,k} >= 1.
        """
        arr = np.asarray(phi, dtype=np.float64)
        y_idx = np.asarray(y, dtype=np.int64)
        t_steps, k_cands, p_dim = arr.shape

        diffs: List[np.ndarray] = []
        for t in range(t_steps):
            chosen = arr[t, y_idx[t]]
            for k in range(k_cands):
                if k != y_idx[t]:
                    diffs.append(chosen - arr[t, k])
        d_mat = np.stack(diffs, axis=0)  # (M, P), M = T * (K - 1)
        m_ineq = d_mat.shape[0]

        # Variables: [beta_0..beta_{P-1}, m]
        c = np.zeros(p_dim + 1, dtype=np.float64)
        c[-1] = -1.0  # maximize m <=> minimize -m
        # Constraint: -d_mat @ beta + m <= 0
        a_ub = np.hstack([-d_mat, np.ones((m_ineq, 1), dtype=np.float64)])
        b_ub = np.zeros(m_ineq, dtype=np.float64)
        bounds = [(-1.0, 1.0)] * p_dim + [(0.0, None)]

        res = optimize.linprog(c, A_ub=a_ub, b_ub=b_ub, bounds=bounds, method="highs")
        max_margin = float(res.x[-1]) if res.success else 0.0
        strictly_rationalizable = bool(res.success and max_margin > 1e-7)

        if strictly_rationalizable:
            beta_cheb = res.x[:p_dim]
            return {
                "strictly_rationalizable": True,
                "chebyshev_margin": max_margin,
                "min_hinge_slack_sum": 0.0,
                "violated_inequality_fraction": 0.0,
                "beta_chebyshev": beta_cheb,
            }

        # Minimum hinge slack LP: min sum xi_m s.t. d_m^T beta + xi_m >= 1, xi_m >= 0
        c_slack = np.concatenate([np.zeros(p_dim), np.ones(m_ineq)])
        a_slack = np.hstack([-d_mat, -np.eye(m_ineq)])
        b_slack = -np.ones(m_ineq, dtype=np.float64)
        bounds_slack = [(None, None)] * p_dim + [(0.0, None)] * m_ineq
        res_s = optimize.linprog(
            c_slack, A_ub=a_slack, b_ub=b_slack, bounds=bounds_slack, method="highs"
        )
        slacks = res_s.x[p_dim:] if res_s.success else np.ones(m_ineq)
        return {
            "strictly_rationalizable": False,
            "chebyshev_margin": 0.0,
            "min_hinge_slack_sum": float(np.sum(slacks)),
            "violated_inequality_fraction": float(np.mean(slacks > 1e-6)),
            "beta_chebyshev": res_s.x[:p_dim] if res_s.success else np.zeros(p_dim),
        }

    @staticmethod
    def likelihood_region_bounds(
        phi: np.ndarray,
        y: np.ndarray,
        delta_ll: Optional[float] = None,
        confidence: float = 0.95,
        linear_functionals: Optional[Dict[str, np.ndarray]] = None,
    ) -> Dict[str, Any]:
        """Compute MLE, Fisher eigenspectrum, exact profile-likelihood bounds, and TV invariance.

        Optimizes min/max c^T beta over the exact log-likelihood superlevel set:
            K_Delta = { beta : ell(beta) >= ell(beta_hat) - Delta }
        where ell(beta) = sum_{t=1}^T log P(y_t | Phi_t; beta), and Delta defaults to
        0.5 * chi2_{1, confidence} (1.9207 for 95% profile CI) or user-supplied delta_ll.
        """
        arr = np.asarray(phi, dtype=np.float64)
        y_idx = np.asarray(y, dtype=np.int64)
        t_steps, _, p_dim = arr.shape

        # Fit nearly unregularized MLE (tiny ridge 1e-8 only for numerical guard against flat directions)
        mle_model = IndependentConditionalLogit(l2=1e-8 / t_steps, standardize=False, max_iter=1500)
        mle_model.fit(arr, y_idx)
        assert mle_model.coef_ is not None
        beta_hat = mle_model.coef_.copy()

        def total_loglik_and_grad(b: np.ndarray) -> Tuple[float, np.ndarray]:
            u = np.einsum("tkp,p->tk", arr, b)
            lse = special.logsumexp(u, axis=1)
            ll = float(np.sum(u[np.arange(t_steps), y_idx] - lse))
            probs = np.exp(u - lse[:, None])
            exp_x = np.einsum("tk,tkp->tp", probs, arr)
            grad = np.sum(arr[np.arange(t_steps), y_idx] - exp_x, axis=0)
            return ll, grad

        ll_max, _ = total_loglik_and_grad(beta_hat)
        fim = mle_model.fisher_information(arr, scaled=False)
        eigvals, eigvecs = np.linalg.eigh(fim)
        order = np.argsort(eigvals)[::-1]
        eigvals = np.maximum(eigvals[order], 0.0)
        eigvecs = eigvecs[:, order]

        delta = float(delta_ll) if delta_ll is not None else 0.5 * float(stats.chi2.ppf(confidence, df=1))

        # Regularized inverse Fisher for initial step along direction c
        fim_reg = fim + 1e-4 * np.eye(p_dim)
        fim_inv = np.linalg.inv(fim_reg)

        def extremize_direction(c_vec: np.ndarray, sign: float) -> Tuple[float, np.ndarray]:
            # Maximize sign * c_vec^T beta subject to ell(beta) >= ll_max - delta, ||beta - beta_hat||_2 <= 25
            step_dir = fim_inv @ c_vec
            denom = float(np.sqrt(max(c_vec @ step_dir, 1e-12)))
            b_init = beta_hat + sign * np.sqrt(2.0 * delta) * (step_dir / denom)
            diff_norm = float(np.linalg.norm(b_init - beta_hat))
            if diff_norm > 20.0:
                b_init = beta_hat + 20.0 * (b_init - beta_hat) / diff_norm

            nlc_ll = optimize.NonlinearConstraint(
                fun=lambda b: total_loglik_and_grad(b)[0] - (ll_max - delta),
                lb=0.0,
                ub=np.inf,
                jac=lambda b: total_loglik_and_grad(b)[1],
            )
            nlc_box = optimize.NonlinearConstraint(
                fun=lambda b: 400.0 - float(np.dot(b - beta_hat, b - beta_hat)),
                lb=0.0,
                ub=np.inf,
                jac=lambda b: -2.0 * (b - beta_hat),
            )
            res = optimize.minimize(
                fun=lambda b: (-sign * float(np.dot(c_vec, b)), -sign * c_vec),
                x0=b_init,
                jac=True,
                method="SLSQP",
                constraints=[nlc_ll, nlc_box],
                options={"maxiter": 300, "ftol": 1e-8},
            )
            b_best = res.x if (res.success or total_loglik_and_grad(res.x)[0] >= ll_max - delta - 1e-3) else beta_hat
            return float(np.dot(c_vec, b_best)), b_best

        coord_bounds: List[Tuple[float, float]] = []
        extremal_betas: List[np.ndarray] = []
        for i in range(p_dim):
            ei = np.zeros(p_dim, dtype=np.float64)
            ei[i] = 1.0
            lo_val, b_lo = extremize_direction(ei, sign=-1.0)
            hi_val, b_hi = extremize_direction(ei, sign=+1.0)
            coord_bounds.append((min(lo_val, hi_val), max(lo_val, hi_val)))
            extremal_betas.extend([b_lo, b_hi])

        functional_bounds: Dict[str, Tuple[float, float]] = {}
        if linear_functionals:
            for name, vec in linear_functionals.items():
                c_v = np.asarray(vec, dtype=np.float64)
                lo_v, b_lo = extremize_direction(c_v, sign=-1.0)
                hi_v, b_hi = extremize_direction(c_v, sign=+1.0)
                functional_bounds[name] = (min(lo_v, hi_v), max(lo_v, hi_v))
                extremal_betas.extend([b_lo, b_hi])

        # Compute choice probability TV distance across extremal compatible parameter vectors
        def probs_for(b: np.ndarray) -> np.ndarray:
            u = np.einsum("tkp,p->tk", arr, b)
            lse = special.logsumexp(u, axis=1, keepdims=True)
            return np.exp(u - lse)

        p_hat = probs_for(beta_hat)
        tv_distances = [
            float(0.5 * np.mean(np.sum(np.abs(probs_for(b) - p_hat), axis=1)))
            for b in extremal_betas
        ]

        return {
            "beta_hat": beta_hat,
            "ll_max": ll_max,
            "delta_ll": delta,
            "fisher_matrix": fim,
            "fisher_eigenvalues": eigvals,
            "fisher_eigenvectors": eigvecs,
            "condition_number": float(eigvals[0] / max(eigvals[-1], 1e-15)),
            "coordinate_bounds": coord_bounds,
            "functional_bounds": functional_bounds,
            "max_predictive_tv_from_mle": float(max(tv_distances)) if tv_distances else 0.0,
            "extremal_betas": extremal_betas,
        }


@dataclass
class SyntheticControlDataset:
    """Container for a synthetic decision trace with known ground-truth mechanism."""

    name: str
    candidate_sets: np.ndarray  # (T, K, H, W)
    features: np.ndarray  # (T, K, P)
    feature_names: Tuple[str, ...]
    true_utilities: np.ndarray  # (T, K)
    true_probs: np.ndarray  # (T, K)
    selected_indices: np.ndarray  # (T,)
    ground_truth_meta: Dict[str, Any]


def _sample_choices(utilities: np.ndarray, temperature: float, rng: np.random.Generator) -> Tuple[np.ndarray, np.ndarray]:
    """Sample choices from Plackett-Luce softmax (or argmax if temperature == np.inf)."""
    t_steps, k_cands = utilities.shape
    if np.isinf(temperature):
        chosen = np.argmax(utilities, axis=1).astype(np.int64)
        probs = np.zeros_like(utilities)
        probs[np.arange(t_steps), chosen] = 1.0
        return probs, chosen

    scaled = float(temperature) * utilities
    lse = special.logsumexp(scaled, axis=1, keepdims=True)
    probs = np.exp(scaled - lse)
    chosen = np.array([rng.choice(k_cands, p=probs[t]) for t in range(t_steps)], dtype=np.int64)
    return probs, chosen


def generate_sparse_linear_control(
    candidate_sets: np.ndarray,
    temperature: float = 2.5,
    seed: int = 101,
) -> SyntheticControlDataset:
    """Control (a): Sparse linear physical AFM morphology reward (zero display-index bias)."""
    rng = np.random.default_rng(seed)
    # Randomly permute candidate ordering per step so display index is guaranteed orthogonal to content
    cands = candidate_sets.copy()
    for t in range(cands.shape[0]):
        cands[t] = cands[t, rng.permutation(cands.shape[1])]

    raw_feats = extract_reference_afm_features(cands)
    flat = raw_feats.reshape(-1, raw_feats.shape[2])
    mu = np.mean(flat, axis=0)
    sd = np.where(np.std(flat, axis=0) > 1e-10, np.std(flat, axis=0), 1.0)
    z_feats = (raw_feats - mu) / sd

    # Sparse true beta: +1.8 sobel_grad_mean (idx 5), +1.2 laplacian_energy (idx 6), -1.0 anisotropy_coherence (idx 9)
    beta_true = np.zeros(len(REFERENCE_FEATURE_NAMES), dtype=np.float64)
    beta_true[5] = 1.8
    beta_true[6] = 1.2
    beta_true[9] = -1.0

    utilities = np.einsum("tkp,p->tk", z_feats, beta_true)
    probs, chosen = _sample_choices(utilities, temperature=temperature, rng=rng)
    return SyntheticControlDataset(
        name="sparse_linear_morphology",
        candidate_sets=cands,
        features=z_feats,
        feature_names=REFERENCE_FEATURE_NAMES,
        true_utilities=utilities,
        true_probs=probs,
        selected_indices=chosen,
        ground_truth_meta={
            "beta_true": beta_true,
            "active_indices": [5, 6, 9],
            "temperature": temperature,
            "display_bias_present": False,
        },
    )


def generate_display_bias_control(
    candidate_sets: np.ndarray,
    temperature: float = 2.0,
    seed: int = 202,
) -> SyntheticControlDataset:
    """Control (b): Pure display-index bias (reward depends ONLY on candidate slot j, zero morphology)."""
    rng = np.random.default_rng(seed)
    cands = candidate_sets.copy()
    t_steps, k_cands = cands.shape[:2]
    for t in range(t_steps):
        cands[t] = cands[t, rng.permutation(k_cands)]

    raw_feats = extract_reference_afm_features(cands)
    idx = np.arange(k_cands, dtype=np.float64)
    # Top-row (slots 0..4 in 4x5 layout) + early-index reading bias
    slot_bias = 1.35 * np.exp(-idx / 4.5) + 0.55 * (idx < 5).astype(np.float64)
    slot_bias = slot_bias - np.mean(slot_bias)

    utilities = np.tile(slot_bias[None, :], (t_steps, 1))
    probs, chosen = _sample_choices(utilities, temperature=temperature, rng=rng)
    return SyntheticControlDataset(
        name="pure_display_index_bias",
        candidate_sets=cands,
        features=raw_feats,
        feature_names=REFERENCE_FEATURE_NAMES,
        true_utilities=utilities,
        true_probs=probs,
        selected_indices=chosen,
        ground_truth_meta={
            "slot_bias_true": slot_bias,
            "temperature": temperature,
            "content_dependence": False,
        },
    )


def generate_contextual_outlier_control(
    candidate_sets: np.ndarray,
    temperature: float = 2.8,
    seed: int = 303,
) -> SyntheticControlDataset:
    """Control (c): Contextual within-set outlier & rank reward (violates context-free state utility).

    Applies strong step-to-step regime shifts so that an identical patch intensity/roughness value
    is average in one set and a strong positive/negative outlier in another set.
    """
    rng = np.random.default_rng(seed)
    cands = candidate_sets.copy()
    t_steps, k_cands = cands.shape[:2]

    # Induce realistic scan-region regime shifts across decision sets so absolute scale varies widely
    for t in range(t_steps):
        cands[t] = cands[t, rng.permutation(k_cands)]
        set_base = float(rng.uniform(0.15, 0.85))
        set_contrast = float(rng.uniform(0.12, 0.35))
        for j in range(k_cands):
            p = cands[t, j]
            p_centered = (p - np.mean(p)) / (np.std(p) + 1e-8)
            if j == int(rng.integers(0, k_cands)):
                # Inject a genuine contextual outlier (either unusually smooth/dark or unusually bright/rough)
                sign = float(rng.choice([-1.0, 1.0]))
                cands[t, j] = np.clip(set_base + sign * 0.38 + (set_contrast * (1.0 + 0.7 * sign)) * p_centered * 0.25, 0.0, 1.0)
            else:
                cands[t, j] = np.clip(set_base + rng.normal(0.0, 0.03) + set_contrast * p_centered * 0.25, 0.0, 1.0)

    abs_feats = extract_reference_afm_features(cands)
    # Build contextual outlier salience: |f_{t,j} - median_t(f)| / (IQR_t(f) + eps) on intensity (0) and roughness (1)
    utilities = np.zeros((t_steps, k_cands), dtype=np.float64)
    ctx_feats = np.zeros((t_steps, k_cands, 4), dtype=np.float64)
    for t in range(t_steps):
        for col_out, feat_idx in enumerate([0, 1]):
            vals = abs_feats[t, :, feat_idx]
            med = float(np.median(vals))
            iqr = float(np.percentile(vals, 75) - np.percentile(vals, 25)) + 1e-6
            ctx_feats[t, :, col_out] = np.abs(vals - med) / iqr
        # Also include Parducci within-set rank of gradient energy (idx 5) and entropy (idx 7)
        ctx_feats[t, :, 2] = (stats.rankdata(abs_feats[t, :, 5]) - 1.0) / (k_cands - 1.0)
        ctx_feats[t, :, 3] = (stats.rankdata(abs_feats[t, :, 7]) - 1.0) / (k_cands - 1.0)
        utilities[t] = 1.15 * ctx_feats[t, :, 0] + 0.85 * ctx_feats[t, :, 1] + 0.60 * ctx_feats[t, :, 2]

    probs, chosen = _sample_choices(utilities, temperature=temperature, rng=rng)
    return SyntheticControlDataset(
        name="contextual_outlier_rank",
        candidate_sets=cands,
        features=abs_feats,
        feature_names=REFERENCE_FEATURE_NAMES,
        true_utilities=utilities,
        true_probs=probs,
        selected_indices=chosen,
        ground_truth_meta={
            "contextual_features": ctx_feats,
            "contextual_feature_names": (
                "abs_outlier_intensity",
                "abs_outlier_rq",
                "within_set_rank_sobel",
                "within_set_rank_entropy",
            ),
            "weights_true": np.array([1.15, 0.85, 0.60, 0.0]),
            "temperature": temperature,
        },
    )


def generate_history_novelty_control(
    candidate_sets: np.ndarray,
    temperature: float = 3.0,
    novelty_weight: float = 2.4,
    seed: int = 404,
) -> SyntheticControlDataset:
    """Control (d): Causal history-dependent novelty-seeking sequential policy (uses strictly s < t)."""
    rng = np.random.default_rng(seed)
    cands = candidate_sets.copy()
    t_steps, k_cands = cands.shape[:2]
    for t in range(t_steps):
        cands[t] = cands[t, rng.permutation(k_cands)]

    raw_feats = extract_reference_afm_features(cands)
    flat = raw_feats.reshape(-1, raw_feats.shape[2])
    z_feats = (raw_feats - np.mean(flat, axis=0)) / np.where(np.std(flat, axis=0) > 1e-10, np.std(flat, axis=0), 1.0)

    # Low-dimensional physical state subspace (intensity, rq, sobel, anisotropy) so history fills space meaningfully
    sub_idx = [0, 1, 5, 9]
    state_vecs = z_feats[:, :, sub_idx]  # (T, K, 4)

    utilities = np.zeros((t_steps, k_cands), dtype=np.float64)
    probs = np.zeros((t_steps, k_cands), dtype=np.float64)
    chosen = np.zeros(t_steps, dtype=np.int64)
    novelty_min_dist = np.zeros((t_steps, k_cands), dtype=np.float64)

    history_vecs: List[np.ndarray] = []
    for t in range(t_steps):
        base_u = 0.45 * state_vecs[t, :, 2] + 0.25 * state_vecs[t, :, 1]
        if t == 0:
            nov_t = np.zeros(k_cands, dtype=np.float64)
        else:
            past_mat = np.stack(history_vecs[-15:], axis=0)  # recent memory window s < t
            # Euclidean distance from each candidate j to each past chosen patch s < t
            dists = np.linalg.norm(state_vecs[t][:, None, :] - past_mat[None, :, :], axis=2)
            nov_t = np.min(dists, axis=1)
        novelty_min_dist[t] = nov_t
        utilities[t] = base_u + float(novelty_weight) * nov_t
        p_t, y_t = _sample_choices(utilities[t : t + 1], temperature=temperature, rng=rng)
        probs[t] = p_t[0]
        chosen[t] = y_t[0]
        history_vecs.append(state_vecs[t, chosen[t]].copy())

    return SyntheticControlDataset(
        name="history_novelty_seeking",
        candidate_sets=cands,
        features=state_vecs,
        feature_names=("z_intensity", "z_rq", "z_sobel", "z_anisotropy"),
        true_utilities=utilities,
        true_probs=probs,
        selected_indices=chosen,
        ground_truth_meta={
            "base_weights": np.array([0.0, 0.25, 0.45, 0.0]),
            "novelty_weight": float(novelty_weight),
            "causal_novelty_feature": novelty_min_dist,
            "temperature": temperature,
        },
    )


def generate_collinear_identifiability_control(
    candidate_sets: np.ndarray,
    collinearity_noise: float = 0.008,
    temperature: float = 1.0,
    seed: int = 505,
) -> SyntheticControlDataset:
    """Control (e): Near-collinear feature pair (phi_2 = phi_1 + delta * noise) for identifiability bounds."""
    rng = np.random.default_rng(seed)
    raw_feats = extract_reference_afm_features(candidate_sets)
    t_steps, k_cands, _ = raw_feats.shape
    flat = raw_feats.reshape(-1, raw_feats.shape[2])
    z_feats = (raw_feats - np.mean(flat, axis=0)) / np.where(np.std(flat, axis=0) > 1e-10, np.std(flat, axis=0), 1.0)

    # Orthogonalized base columns + near-exact collinear twin
    phi_1 = z_feats[:, :, 5]  # sobel_grad_mean
    phi_2 = phi_1 + float(collinearity_noise) * rng.normal(0.0, 1.0, size=(t_steps, k_cands))
    phi_3 = z_feats[:, :, 9]  # anisotropy_coherence
    phi_4 = z_feats[:, :, 0]  # mean_intensity
    phi_5 = rng.normal(0.0, 1.0, size=(t_steps, k_cands))  # pure noise null feature

    design = np.stack([phi_1, phi_2, phi_3, phi_4, phi_5], axis=2)
    beta_true = np.array([2.0, 0.0, 1.2, -0.8, 0.0], dtype=np.float64)
    utilities = np.einsum("tkp,p->tk", design, beta_true)
    probs, chosen = _sample_choices(utilities, temperature=temperature, rng=rng)

    corr_12 = float(np.corrcoef(phi_1.ravel(), phi_2.ravel())[0, 1])
    return SyntheticControlDataset(
        name="collinear_identifiability",
        candidate_sets=candidate_sets.copy(),
        features=design,
        feature_names=("collinear_a", "collinear_b", "orth_anisotropy", "orth_intensity", "orth_null"),
        true_utilities=utilities,
        true_probs=probs,
        selected_indices=chosen,
        ground_truth_meta={
            "beta_true": beta_true,
            "collinear_pair": (0, 1),
            "true_sum_collinear": 2.0,
            "pairwise_correlation_12": corr_12,
            "collinearity_noise": float(collinearity_noise),
            "temperature": temperature,
        },
    )


def run_all_known_reward_verifications(
    n_steps: int = 240,
    seed: int = 20261218,
    external_fit_predict: Optional[Callable[[np.ndarray, np.ndarray, np.ndarray], Tuple[np.ndarray, np.ndarray]]] = None,
) -> Dict[str, Any]:
    """Execute all 5 ground-truth synthetic control experiments and assert recovery + anti-overclaim properties.

    Parameters
    ----------
    n_steps : int
        Number of 20-candidate decisions per synthetic control (split 70/30 train/test).
    seed : int
        Master RNG seed.
    external_fit_predict : optional callable (Phi_train, y_train, Phi_test) -> (probs_test, beta_hat)
        Optional hook to benchmark `@implementation` or `@discovery` conditional choice solvers
        directly on the exact same synthetic controls.
    """
    cands, data_source = load_candidate_sets(n_steps=n_steps, source="auto", seed=seed)
    n_train = int(0.7 * n_steps)
    report: Dict[str, Any] = {"data_source": data_source, "n_steps": n_steps, "controls": {}}

    # --- (a) Sparse Linear AFM Morphology Control ---
    ctrl_a = generate_sparse_linear_control(cands, temperature=2.5, seed=seed + 1)
    model_a = IndependentConditionalLogit(l2=0.005, l1=0.01, standardize=False)
    model_a.fit(ctrl_a.features[:n_train], ctrl_a.selected_indices[:n_train])
    assert model_a.coef_ is not None
    probs_a = model_a.predict_proba(ctrl_a.features[n_train:])
    metrics_a = compute_choice_metrics(probs_a, ctrl_a.selected_indices[n_train:])

    beta_true_a = ctrl_a.ground_truth_meta["beta_true"]
    cos_sim_a = float(
        np.dot(model_a.coef_, beta_true_a)
        / (np.linalg.norm(model_a.coef_) * np.linalg.norm(beta_true_a) + 1e-12)
    )
    # Check display-index false-positive rate on control (a)
    k_cands = cands.shape[1]
    eye_idx = np.broadcast_to(np.eye(k_cands)[None, :, :-1], (n_steps, k_cands, k_cands - 1)).copy()
    idx_model_a = IndependentConditionalLogit(l2=0.05, standardize=False).fit(
        eye_idx[:n_train], ctrl_a.selected_indices[:n_train]
    )
    idx_metrics_a = compute_choice_metrics(
        idx_model_a.predict_proba(eye_idx[n_train:]), ctrl_a.selected_indices[n_train:]
    )
    # Also check deterministic rationalizability when temperature = inf
    ctrl_a_det = generate_sparse_linear_control(cands[:80], temperature=np.inf, seed=seed + 11)
    poly_a_det = IndependentIdentifiabilityAnalyzer.chebyshev_polyhedral_rationalizability(
        ctrl_a_det.features, ctrl_a_det.selected_indices
    )

    ext_metrics_a = None
    if external_fit_predict is not None:
        ext_p_a, _ = external_fit_predict(
            ctrl_a.features[:n_train], ctrl_a.selected_indices[:n_train], ctrl_a.features[n_train:]
        )
        ext_metrics_a = compute_choice_metrics(ext_p_a, ctrl_a.selected_indices[n_train:])

    pass_a = bool(
        cos_sim_a > 0.92
        and metrics_a["top1_accuracy"] > 0.35
        and metrics_a["log_loss_gain_over_null"] > 0.80
        and abs(idx_metrics_a["log_loss_gain_over_null"]) < 0.12
        and poly_a_det["strictly_rationalizable"]
    )
    report["controls"]["a_sparse_linear_morphology"] = {
        "passed": pass_a,
        "cosine_similarity_to_truth": cos_sim_a,
        "held_out_metrics": metrics_a,
        "false_positive_display_gain": idx_metrics_a["log_loss_gain_over_null"],
        "deterministic_chebyshev_margin": poly_a_det["chebyshev_margin"],
        "deterministic_strictly_rationalizable": poly_a_det["strictly_rationalizable"],
        "external_solver_metrics": ext_metrics_a,
    }

    # --- (b) Pure Display-Index Bias Control ---
    ctrl_b = generate_display_bias_control(cands, temperature=2.0, seed=seed + 2)
    content_model_b = IndependentConditionalLogit(l2=0.05, l1=0.01, standardize=True).fit(
        ctrl_b.features[:n_train], ctrl_b.selected_indices[:n_train]
    )
    content_metrics_b = compute_choice_metrics(
        content_model_b.predict_proba(ctrl_b.features[n_train:]), ctrl_b.selected_indices[n_train:]
    )
    eye_full = np.broadcast_to(np.eye(k_cands)[None, :, :], (n_steps, k_cands, k_cands)).copy()
    index_model_b = IndependentConditionalLogit(l2=0.01, standardize=False).fit(
        eye_full[:n_train], ctrl_b.selected_indices[:n_train]
    )
    assert index_model_b.coef_ is not None
    index_metrics_b = compute_choice_metrics(
        index_model_b.predict_proba(eye_full[n_train:]), ctrl_b.selected_indices[n_train:]
    )
    est_bias = index_model_b.coef_ - np.mean(index_model_b.coef_)
    true_bias = ctrl_b.ground_truth_meta["slot_bias_true"]
    bias_corr = float(np.corrcoef(est_bias, true_bias)[0, 1])

    pass_b = bool(
        bias_corr > 0.90
        and index_metrics_b["log_loss_gain_over_null"] > 0.35
        and content_metrics_b["log_loss_gain_over_null"] < 0.08
    )
    report["controls"]["b_pure_display_index_bias"] = {
        "passed": pass_b,
        "slot_bias_correlation": bias_corr,
        "index_only_metrics": index_metrics_b,
        "content_only_false_positive_gain": content_metrics_b["log_loss_gain_over_null"],
        "content_only_top1": content_metrics_b["top1_accuracy"],
    }

    # --- (c) Contextual Within-Set Outlier / Rank Control ---
    ctrl_c = generate_contextual_outlier_control(cands, temperature=2.8, seed=seed + 3)
    abs_model_c = IndependentConditionalLogit(l2=0.02, standardize=True).fit(
        ctrl_c.features[:n_train], ctrl_c.selected_indices[:n_train]
    )
    abs_metrics_c = compute_choice_metrics(
        abs_model_c.predict_proba(ctrl_c.features[n_train:]), ctrl_c.selected_indices[n_train:]
    )
    ctx_feats_c = ctrl_c.ground_truth_meta["contextual_features"]
    ctx_model_c = IndependentConditionalLogit(l2=0.01, standardize=True).fit(
        ctx_feats_c[:n_train], ctrl_c.selected_indices[:n_train]
    )
    ctx_metrics_c = compute_choice_metrics(
        ctx_model_c.predict_proba(ctx_feats_c[n_train:]), ctrl_c.selected_indices[n_train:]
    )
    ctx_advantage_ll = float(abs_metrics_c["log_loss"] - ctx_metrics_c["log_loss"])
    pass_c = bool(ctx_advantage_ll > 0.45 and ctx_metrics_c["top1_accuracy"] > abs_metrics_c["top1_accuracy"] + 0.15)
    report["controls"]["c_contextual_outlier_rank"] = {
        "passed": pass_c,
        "context_free_linear_metrics": abs_metrics_c,
        "contextual_outlier_metrics": ctx_metrics_c,
        "contextual_log_loss_advantage": ctx_advantage_ll,
    }

    # --- (d) Causal History-Dependent Novelty-Seeking Control ---
    ctrl_d = generate_history_novelty_control(cands, temperature=3.0, novelty_weight=2.4, seed=seed + 4)
    static_model_d = IndependentConditionalLogit(l2=0.02, standardize=False).fit(
        ctrl_d.features[:n_train], ctrl_d.selected_indices[:n_train]
    )
    static_metrics_d = compute_choice_metrics(
        static_model_d.predict_proba(ctrl_d.features[n_train:]), ctrl_d.selected_indices[n_train:]
    )
    nov_feat_d = ctrl_d.ground_truth_meta["causal_novelty_feature"][:, :, None]
    hist_design_d = np.concatenate([ctrl_d.features, nov_feat_d], axis=2)
    hist_model_d = IndependentConditionalLogit(l2=0.01, standardize=False).fit(
        hist_design_d[:n_train], ctrl_d.selected_indices[:n_train]
    )
    assert hist_model_d.coef_ is not None
    hist_metrics_d = compute_choice_metrics(
        hist_model_d.predict_proba(hist_design_d[n_train:]), ctrl_d.selected_indices[n_train:]
    )
    hist_advantage_ll = float(static_metrics_d["log_loss"] - hist_metrics_d["log_loss"])
    est_novelty_coef = float(hist_model_d.coef_[-1])
    pass_d = bool(est_novelty_coef > 1.0 and hist_advantage_ll > 0.30)
    report["controls"]["d_history_novelty_seeking"] = {
        "passed": pass_d,
        "static_memoryless_metrics": static_metrics_d,
        "causal_history_metrics": hist_metrics_d,
        "estimated_novelty_coef": est_novelty_coef,
        "history_log_loss_advantage": hist_advantage_ll,
    }

    # --- (e) Collinear Feature Pair Identifiability Control ---
    ctrl_e = generate_collinear_identifiability_control(cands, collinearity_noise=0.008, temperature=1.0, seed=seed + 5)
    ident_e = IndependentIdentifiabilityAnalyzer.likelihood_region_bounds(
        ctrl_e.features,
        ctrl_e.selected_indices,
        confidence=0.95,
        linear_functionals={
            "collinear_sum_b0_plus_b1": np.array([1.0, 1.0, 0.0, 0.0, 0.0]),
            "collinear_diff_b0_minus_b1": np.array([1.0, -1.0, 0.0, 0.0, 0.0]),
        },
    )
    b0_lo, b0_hi = ident_e["coordinate_bounds"][0]
    b1_lo, b1_hi = ident_e["coordinate_bounds"][1]
    b2_lo, b2_hi = ident_e["coordinate_bounds"][2]
    sum_lo, sum_hi = ident_e["functional_bounds"]["collinear_sum_b0_plus_b1"]
    diff_lo, diff_hi = ident_e["functional_bounds"]["collinear_diff_b0_minus_b1"]

    width_b0 = b0_hi - b0_lo
    width_sum = sum_hi - sum_lo
    width_diff = diff_hi - diff_lo
    sloppy_vec = ident_e["fisher_eigenvectors"][:, -1]
    target_sloppy = np.array([1.0, -1.0, 0.0, 0.0, 0.0]) / np.sqrt(2.0)
    sloppy_alignment = float(abs(np.dot(sloppy_vec, target_sloppy)))

    # Key identifiability theorems verified empirically:
    # 1. Condition number is huge (> 1000) and sloppy eigenvector aligns with (e_1 - e_2)/sqrt(2)
    # 2. Individual collinear coordinate bounds are wide and cross 0, whereas their sum bound is tight & strictly > 0
    # 3. Orthogonal feature beta_2 bound is tight & strictly > 0
    # 4. Choice probabilities are nearly invariant across the sloppy likelihood set
    pass_e = bool(
        ident_e["condition_number"] > 1000.0
        and sloppy_alignment > 0.98
        and width_b0 > 4.0 * width_sum
        and width_diff > 6.0 * width_sum
        and (b0_lo < 0.0 < b0_hi or b1_lo < 0.0 < b1_hi)
        and sum_lo > 1.2
        and b2_lo > 0.5
        and ident_e["max_predictive_tv_from_mle"] < 0.06
    )
    report["controls"]["e_collinear_identifiability"] = {
        "passed": pass_e,
        "pairwise_correlation_12": ctrl_e.ground_truth_meta["pairwise_correlation_12"],
        "fisher_eigenvalues": ident_e["fisher_eigenvalues"].tolist(),
        "condition_number": ident_e["condition_number"],
        "sloppy_eigenvector_alignment": sloppy_alignment,
        "coord_bound_collinear_a": [b0_lo, b0_hi],
        "coord_bound_collinear_b": [b1_lo, b1_hi],
        "coord_bound_orth_anisotropy": [b2_lo, b2_hi],
        "functional_bound_sum": [sum_lo, sum_hi],
        "functional_bound_diff": [diff_lo, diff_hi],
        "max_predictive_tv_from_mle": ident_e["max_predictive_tv_from_mle"],
    }

    report["all_passed"] = all(c["passed"] for c in report["controls"].values())
    return report


if __name__ == "__main__":
    summary = run_all_known_reward_verifications()
    out_path = Path(__file__).resolve().parent / "known_reward_controls_report.json"
    with open(out_path, "w", encoding="utf-8") as fh:
        json.dump(summary, fh, indent=2)
    print(json.dumps(summary, indent=2))
    if not summary["all_passed"]:
        raise SystemExit(1)
