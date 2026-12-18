"""Leakage-free baseline decision models for Challenge 1.3 (supports full-K and masked subpools).

Baselines:
1. UniformRandomBaseline: P(j | C_t) = 1 / |C_t| (5% Top-1 for K=20).
2. EmpiricalIndexPriorBaseline: Laplace-smoothed candidate-index frequency prior tuned
   strictly inside training folds.
3. BestSingleFeatureBaseline: Selects the best single feature + sign (+max / -min) and
   temperature slope strictly inside training folds (never touching test folds).
"""

from __future__ import annotations

import numpy as np
from scipy.optimize import minimize_scalar

from src.forensics.evaluation import softmax_rows


class UniformRandomBaseline:
    """Predicts uniform 1/|C_t| probability across active candidates."""

    def fit(self, X: np.ndarray, y: np.ndarray, mask: np.ndarray | None = None) -> "UniformRandomBaseline":
        self.K_ = int(X.shape[1])
        return self

    def predict_proba(self, X: np.ndarray, mask: np.ndarray | None = None) -> np.ndarray:
        N, K = X.shape[0], X.shape[1]
        if mask is None:
            return np.full((N, K), 1.0 / float(K), dtype=np.float64)
        m = np.asarray(mask, dtype=bool)
        denom = np.maximum(np.sum(m, axis=1, keepdims=True).astype(np.float64), 1.0)
        return np.where(m, 1.0 / denom, 0.0)


class EmpiricalIndexPriorBaseline:
    """Dirichlet/Laplace-smoothed empirical candidate-index frequency prior."""

    def __init__(
        self,
        smooth_grid: tuple[float, ...] = (0.5, 1.0, 2.0, 5.0, 10.0, 25.0, 100.0),
        inner_folds: int = 4,
    ) -> None:
        self.smooth_grid = smooth_grid
        self.inner_folds = inner_folds
        self.probs_: np.ndarray | None = None
        self.best_smooth_: float | None = None

    def fit(self, X: np.ndarray, y: np.ndarray, mask: np.ndarray | None = None) -> "EmpiricalIndexPriorBaseline":
        y = np.asarray(y, dtype=np.int64)
        N, K = X.shape[0], X.shape[1]
        k_folds = min(self.inner_folds, max(2, N // 5))
        fold_ids = np.arange(N) % k_folds

        best_s = self.smooth_grid[0]
        best_ll = float("inf")
        for s in self.smooth_grid:
            ll_tot = 0.0
            for f in range(k_folds):
                tr = fold_ids != f
                va = fold_ids == f
                y_tr, y_va = y[tr], y[va]
                counts = np.bincount(y_tr, minlength=K).astype(np.float64)
                p = (counts + s) / (len(y_tr) + K * s)
                if mask is not None:
                    m_va = mask[va]
                    pv = np.where(m_va, p[None, :], 0.0)
                    pv = pv / np.maximum(pv.sum(axis=1, keepdims=True), 1e-30)
                    ll_tot += float(-np.sum(np.log(np.clip(pv[np.arange(len(y_va)), y_va], 1e-15, 1.0))))
                else:
                    ll_tot += float(-np.sum(np.log(np.clip(p[y_va], 1e-15, 1.0))))
            if ll_tot < best_ll:
                best_ll = ll_tot
                best_s = float(s)

        self.best_smooth_ = best_s
        counts = np.bincount(y, minlength=K).astype(np.float64)
        self.probs_ = (counts + best_s) / (N + K * best_s)
        return self

    def predict_proba(self, X: np.ndarray, mask: np.ndarray | None = None) -> np.ndarray:
        assert self.probs_ is not None
        N = X.shape[0]
        p = np.tile(self.probs_[None, :], (N, 1))
        if mask is not None:
            m = np.asarray(mask, dtype=bool)
            p = np.where(m, p, 0.0)
            p = p / np.maximum(p.sum(axis=1, keepdims=True), 1e-30)
        return p


class BestSingleFeatureBaseline:
    """Selects the single best feature + sign (+max / -min) strictly via training-fold loss."""

    def __init__(self, feature_names: list[str] | None = None) -> None:
        self.feature_names = feature_names
        self.best_feature_idx_: int = 0
        self.best_feature_name_: str = ""
        self.best_slope_: float = 0.0
        self.mu_: float = 0.0
        self.sd_: float = 1.0

    @staticmethod
    def _fit_1d_slope(
        z: np.ndarray, y: np.ndarray, mask: np.ndarray | None = None, l2: float = 1e-2
    ) -> tuple[float, float]:
        N = z.shape[0]

        def nll(b: float) -> float:
            logits = b * z
            if mask is not None:
                logits = np.where(mask, logits, -np.inf)
            ml = np.max(logits, axis=1, keepdims=True)
            ex = np.where(np.isfinite(logits), np.exp(logits - ml), 0.0)
            lse = ml[:, 0] + np.log(np.maximum(np.sum(ex, axis=1), 1e-30))
            return float(np.mean(lse - logits[np.arange(N), y])) + 0.5 * l2 * b * b

        res = minimize_scalar(nll, bounds=(-20.0, 20.0), method="bounded")
        return float(res.x), float(res.fun)

    def fit(self, X: np.ndarray, y: np.ndarray, mask: np.ndarray | None = None) -> "BestSingleFeatureBaseline":
        X = np.asarray(X, dtype=np.float64)
        y = np.asarray(y, dtype=np.int64)
        m = np.asarray(mask, dtype=bool) if mask is not None else None
        _, _, D = X.shape

        best_d = 0
        best_slope = 0.0
        best_loss = float("inf")
        best_mu = 0.0
        best_sd = 1.0

        for d in range(D):
            xd = X[:, :, d]
            vals = xd[m] if m is not None else xd.ravel()
            mu = float(np.mean(vals))
            sd = float(np.std(vals))
            if sd <= 1e-10:
                continue
            zd = (xd - mu) / sd
            slope, loss = self._fit_1d_slope(zd, y, mask=m)
            if loss < best_loss:
                best_loss = loss
                best_d = d
                best_slope = slope
                best_mu = mu
                best_sd = sd

        self.best_feature_idx_ = best_d
        self.best_feature_name_ = (
            self.feature_names[best_d] if self.feature_names is not None else f"f_{best_d}"
        )
        self.best_slope_ = best_slope
        self.mu_ = best_mu
        self.sd_ = best_sd
        return self

    def predict_proba(self, X: np.ndarray, mask: np.ndarray | None = None) -> np.ndarray:
        xd = np.asarray(X, dtype=np.float64)[:, :, self.best_feature_idx_]
        zd = (xd - self.mu_) / self.sd_
        return softmax_rows(self.best_slope_ * zd, mask=mask)
