"""
Direction A — Geometry of Reward Identifiability.

Author: Ayush Kumar Pandey
Affiliation: Department of Physics, Indian Institute of Technology Roorkee, India

Mathematical framework:
Given T observed decisions over candidate sets C_t of size K (here K = 20) with
feature representations phi(x_{t,j}) in R^D and selected index y_t in {0, ..., K-1},
each decision induces K-1 linear preference comparisons:
    Delta_phi_{t,k} = phi(x_{t, y_t}) - phi(x_{t, k}),   for all k != y_t.

This module solves four fundamental inverse-decision identifiability questions:
1. Strict Polyhedral Rationalizability & Chebyshev Cone Geometry:
   - Scale-free Farkas primal-dual slack LPs (pairwise V_pair* in [0, 1] and
     step-level V_step* in [0, 1]) certifying deterministic linear rationalizability
     (V* = 0 iff strictly separable) vs. irreducible stochastic/cyclic conflict (V* > 0)
     with zero arbitrary scale hyperparameters.
   - Exact Euclidean (L2-sphere) and Manhattan (L1-sphere) Chebyshev maximum-margin
     directions excluding beta = 0.
2. Conditional Logit (Plackett-Luce) Likelihood & Fisher Eigenspectrum:
   - Numerically stable log-sum-exp penalized MLE / MAP estimation.
   - Exact positive semi-definite Fisher Information Matrix
     I(beta) = sum_t sum_j p_{t,j} (phi_{t,j} - mu_t)(phi_{t,j} - mu_t)^T,
     decomposing parameter space into stiff (well-identified) and sloppy
     (collinear / poorly constrained) preference eigenmodes.
3. Exact Coordinate-Wise Identifiability Bounds [beta_i^min, beta_i^max]:
   - Global convex superlevel projection over {beta : ell_reg(beta) >= ell_reg(beta_hat) - Delta}
     via exact 1D concave profile-likelihood root finding (Brent's method), plus
     polyhedral near-minimal-slack LP bounds, classifying every feature preference
     into guaranteed_positive, guaranteed_negative, or sign_ambiguous (interchangeable).
4. Predictive Invariance vs. Parameter Non-Identifiability:
   - Quantifies choice distribution variation d_TV(P_beta, P_{beta_hat}) and Top-1
     flip rates across extremal boundary vectors of the compatible reward set (both
     coordinate-extremal and stiff/sloppy eigenvector boundary witnesses), separating
     benign collinearity from genuine out-of-distribution ambiguity.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence, Tuple
import numpy as np
from scipy.optimize import brentq, linprog, minimize
from scipy.special import logsumexp
from scipy.stats import chi2


def validate_choice_tensor(
    Phi: np.ndarray, y: Optional[np.ndarray] = None
) -> Tuple[np.ndarray, Optional[np.ndarray]]:
    """Validate candidate feature tensor Phi of shape (T, K, D) and optional labels y of shape (T,)."""
    Phi_arr = np.asarray(Phi, dtype=np.float64)
    if Phi_arr.ndim != 3:
        raise ValueError(f"Expected Phi of shape (T, K, D), got shape {Phi_arr.shape}")
    if not np.all(np.isfinite(Phi_arr)):
        raise ValueError("Phi contains NaN or infinite values.")
    if y is None:
        return Phi_arr, None
    y_arr = np.asarray(y, dtype=np.int64)
    if y_arr.ndim != 1 or y_arr.shape[0] != Phi_arr.shape[0]:
        raise ValueError(
            f"Expected y of shape ({Phi_arr.shape[0]},), got shape {y_arr.shape}"
        )
    K = Phi_arr.shape[1]
    if np.any((y_arr < 0) | (y_arr >= K)):
        raise ValueError(f"Choice indices y must lie in [0, {K - 1}].")
    return Phi_arr, y_arr


def build_comparison_matrix(
    Phi: np.ndarray, y: np.ndarray, normalize_rows: bool = False
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Construct the M x D preference difference matrix DeltaPhi where M = T * (K - 1)
    and each row is phi(x_{t, y_t}) - phi(x_{t, k}) for k != y_t.

    Returns
    -------
    DeltaPhi : ndarray of shape (T * (K - 1), D)
    step_ids : ndarray of shape (T * (K - 1),)
    alt_ids  : ndarray of shape (T * (K - 1),)
    """
    Phi_arr, y_arr = validate_choice_tensor(Phi, y)
    assert y_arr is not None
    T, K, D = Phi_arr.shape
    rows = []
    step_ids = np.empty(T * (K - 1), dtype=np.int64)
    alt_ids = np.empty(T * (K - 1), dtype=np.int64)
    cursor = 0
    for t in range(T):
        j_star = int(y_arr[t])
        mask = np.ones(K, dtype=bool)
        mask[j_star] = False
        diffs = Phi_arr[t, j_star, :][None, :] - Phi_arr[t, mask, :]  # (K-1, D)
        n_alt = K - 1
        rows.append(diffs)
        step_ids[cursor : cursor + n_alt] = t
        alt_ids[cursor : cursor + n_alt] = np.flatnonzero(mask)
        cursor += n_alt
    DeltaPhi = np.vstack(rows)
    if normalize_rows:
        norms = np.linalg.norm(DeltaPhi, axis=1, keepdims=True)
        safe_norms = np.where(norms > 1e-12, norms, 1.0)
        DeltaPhi = DeltaPhi / safe_norms
    return DeltaPhi, step_ids, alt_ids


def predict_proba(Phi: np.ndarray, beta: np.ndarray) -> np.ndarray:
    """
    Compute Plackett-Luce / conditional logit choice probabilities P(j | C_t, beta)
    using ONLY candidate features Phi (strictly zero access to labels y).
    """
    Phi_arr, _ = validate_choice_tensor(Phi, None)
    beta_arr = np.asarray(beta, dtype=np.float64).reshape(-1)
    if beta_arr.shape[0] != Phi_arr.shape[2]:
        raise ValueError(
            f"beta dimension {beta_arr.shape[0]} != Phi feature dimension {Phi_arr.shape[2]}"
        )
    utilities = np.einsum("tkd,d->tk", Phi_arr, beta_arr)
    log_Z = logsumexp(utilities, axis=1, keepdims=True)
    return np.exp(utilities - log_Z)


def evaluate_choice_predictions(
    probs: np.ndarray, y: np.ndarray
) -> Dict[str, float]:
    """
    Compute Top-1, Top-3, Mean Reciprocal Rank (MRR), and Mean Choice Log-Loss
    using exact candidate-order-invariant symmetric tie handling.
    """
    probs_arr = np.asarray(probs, dtype=np.float64)
    y_arr = np.asarray(y, dtype=np.int64)
    T, K = probs_arr.shape
    chosen_probs = np.clip(probs_arr[np.arange(T), y_arr], 1e-15, 1.0)
    log_loss = float(-np.mean(np.log(chosen_probs)))

    chosen_scores = probs_arr[np.arange(T), y_arr][:, None]
    greater = np.sum(probs_arr > chosen_scores + 1e-13, axis=1)
    tied_count = np.maximum(
        np.sum(np.abs(probs_arr - chosen_scores) <= 1e-13, axis=1), 1
    )

    # Exact symmetric expected Top-1, Top-3, and Reciprocal Rank under uniform tie resolution
    top1_vec = np.where(greater == 0, 1.0 / tied_count, 0.0)
    top3_vec = np.clip((3.0 - greater) / tied_count, 0.0, 1.0)
    rr_vec = np.empty(T, dtype=np.float64)
    for t in range(T):
        g = int(greater[t])
        m = int(tied_count[t])
        if m == 1:
            rr_vec[t] = 1.0 / (g + 1.0)
        else:
            rr_vec[t] = float(np.mean(1.0 / np.arange(g + 1, g + m + 1, dtype=np.float64)))

    return {
        "top1_accuracy": float(np.mean(top1_vec)),
        "top3_accuracy": float(np.mean(top3_vec)),
        "mrr": float(np.mean(rr_vec)),
        "log_loss": log_loss,
        "random_log_loss": float(np.log(K)),
        "pseudo_r2_mcfadden": float(1.0 - log_loss / np.log(K)),
    }


def solve_polyhedral_rationalizability(
    Phi: np.ndarray,
    y: np.ndarray,
    normalize_comparisons: bool = True,
) -> Dict[str, Any]:
    """
    Solve exact polyhedral feasibility, scale-free Farkas irreducibility index,
    and L1 / L2 Chebyshev maximum-margin cone geometry.

    Theory
    ------
    1. Pairwise Farkas Dual LP (always compact, hyperparameter-free):
           V_pair* = max_{alpha} 1^T alpha
                     s.t. DeltaPhi^T alpha = 0,  0 <= alpha_m <= 1/M.
       By strong LP duality, V_pair* in [0, 1] equals the infimum of (1/M) sum_m xi_m
       over beta in R^D, xi >= 0 subject to DeltaPhi beta + xi >= 1.
       Crucially, V_pair* = 0 iff the entire trace is strictly deterministically
       rationalizable by a linear scalar reward R(x) = beta^T phi(x).
    2. Decision-Step Farkas Dual LP:
           V_step* = max_{alpha >= 0} sum_{t,k} alpha_{t,k}
                     s.t. DeltaPhi^T alpha = 0,  sum_{k != y_t} alpha_{t,k} <= 1/T  forall t.
       Equals the minimum average per-decision slack (1/T) sum_t zeta_t.
    3. When strictly rationalizable (V_pair* == 0):
       - Exact L1-sphere Chebyshev margin gamma_L1* = 1 / min_{DeltaPhi w >= 1} ||w||_1.
       - Exact L2-sphere Chebyshev (hard-margin SVM) margin
         gamma_L2* = 1 / min_{DeltaPhi w >= 1} ||w||_2, yielding unique unit vector
         beta_chebyshev_l2 on S^{D-1}.
    4. When non-separable (V_pair* > 0):
       - Computes both the primal minimal-slack witness beta_min_slack (normalized to unit L2)
         and the L2-regularized soft-margin SVM vector maximizing pairwise & top-1 consistency.
    """
    DeltaPhi, step_ids, _ = build_comparison_matrix(
        Phi, y, normalize_rows=normalize_comparisons
    )
    T = int(Phi.shape[0])
    M, D = DeltaPhi.shape

    # 1. Solve Exact Pairwise Farkas Dual LP:
    # max 1^T alpha  <=>  min -1^T alpha  s.t. DeltaPhi^T alpha = 0, 0 <= alpha <= 1/M
    c_dual_pair = -np.ones(M, dtype=np.float64)
    bounds_pair = [(0.0, 1.0 / M)] * M
    res_dual_pair = linprog(
        c_dual_pair,
        A_eq=DeltaPhi.T,
        b_eq=np.zeros(D, dtype=np.float64),
        bounds=bounds_pair,
        method="highs",
    )
    if not res_dual_pair.success:
        raise RuntimeError(f"Pairwise Farkas dual LP failed: {res_dual_pair.message}")
    v_pair_dual = float(max(0.0, -res_dual_pair.fun))
    alpha_pair = np.asarray(res_dual_pair.x, dtype=np.float64)

    # Cross-check with Primal Pairwise Slack LP (with generous box [-1e5, 1e5] on beta)
    # Variables: [beta (D), xi (M)]
    c_prim_pair = np.concatenate([np.zeros(D), np.full(M, 1.0 / M)])
    # Constraint: -DeltaPhi beta - I xi <= -1
    # Use sparse construction for speed when M is large
    from scipy import sparse

    A_ub_pair = sparse.hstack(
        [-sparse.csr_matrix(DeltaPhi), -sparse.eye(M, format="csr")], format="csr"
    )
    b_ub_pair = -np.ones(M, dtype=np.float64)
    bounds_prim_pair = [(-1e5, 1e5)] * D + [(0.0, None)] * M
    res_prim_pair = linprog(
        c_prim_pair,
        A_ub=A_ub_pair,
        b_ub=b_ub_pair,
        bounds=bounds_prim_pair,
        method="highs",
    )
    v_pair_primal = (
        float(max(0.0, res_prim_pair.fun)) if res_prim_pair.success else v_pair_dual
    )
    primal_dual_gap = abs(v_pair_primal - v_pair_dual)

    # 2. Solve Exact Decision-Step Farkas Dual LP:
    # max 1^T alpha  s.t. DeltaPhi^T alpha = 0, sum_{m in step t} alpha_m <= 1/T, alpha >= 0
    row_idx = step_ids
    col_idx = np.arange(M)
    A_step_ub = sparse.csr_matrix(
        (np.ones(M, dtype=np.float64), (row_idx, col_idx)), shape=(T, M)
    )
    b_step_ub = np.full(T, 1.0 / T, dtype=np.float64)
    res_dual_step = linprog(
        -np.ones(M, dtype=np.float64),
        A_ub=A_step_ub,
        b_ub=b_step_ub,
        A_eq=sparse.csr_matrix(DeltaPhi.T),
        b_eq=np.zeros(D, dtype=np.float64),
        bounds=[(0.0, 1.0 / T)] * M,
        method="highs",
    )
    v_step_dual = (
        float(max(0.0, -res_dual_step.fun)) if res_dual_step.success else float("nan")
    )
    step_conflict_weights = (
        np.bincount(step_ids, weights=res_dual_step.x, minlength=T) * T
        if res_dual_step.success
        else np.zeros(T)
    )

    # Strict rationalizability criterion
    is_strictly_rationalizable = bool(v_pair_dual <= 1e-8)

    gamma_l1 = 0.0
    gamma_l2 = 0.0
    beta_chebyshev_l1 = np.zeros(D, dtype=np.float64)
    beta_chebyshev_l2 = np.zeros(D, dtype=np.float64)

    if is_strictly_rationalizable:
        # 3a. Exact L1 Chebyshev maximum-margin LP:
        # min 1^T (w+ + w-)  s.t. DeltaPhi (w+ - w-) >= 1, w+, w- >= 0
        c_l1 = np.ones(2 * D, dtype=np.float64)
        A_l1 = np.hstack([-DeltaPhi, DeltaPhi])
        b_l1 = -np.ones(M, dtype=np.float64)
        res_l1 = linprog(
            c_l1, A_ub=A_l1, b_ub=b_l1, bounds=[(0.0, None)] * (2 * D), method="highs"
        )
        if res_l1.success and res_l1.fun > 1e-12:
            w_l1 = res_l1.x[:D] - res_l1.x[D:]
            l1_norm = float(np.sum(np.abs(w_l1)))
            if l1_norm > 1e-12:
                gamma_l1 = float(1.0 / l1_norm)
                beta_chebyshev_l1 = w_l1 / l1_norm

        # 3b. Exact L2 Chebyshev maximum-margin QP (Hard-margin SVM):
        # min 0.5 ||w||_2^2  s.t. DeltaPhi w >= 1 via exact active-set cutting-plane SLSQP!
        w_curr = (
            beta_chebyshev_l1 / max(gamma_l1, 1e-6)
            if np.linalg.norm(beta_chebyshev_l1) > 0
            else res_prim_pair.x[:D]
        )
        init_margins = DeltaPhi @ w_curr
        active_set = set(np.argsort(init_margins)[: min(60, M)].tolist())
        w_l2 = w_curr.copy()
        for _ in range(12):
            idx_act = sorted(active_set)
            DP_sub = DeltaPhi[idx_act]
            res_qp = minimize(
                fun=lambda w: 0.5 * float(np.dot(w, w)),
                x0=w_l2,
                jac=lambda w: w,
                constraints={
                    "type": "ineq",
                    "fun": lambda w, A=DP_sub: A @ w - 1.0,
                    "jac": lambda w, A=DP_sub: A,
                },
                method="SLSQP",
                options={"ftol": 1e-11, "maxiter": 250},
            )
            if not res_qp.success:
                break
            w_cand = np.asarray(res_qp.x, dtype=np.float64)
            all_m = DeltaPhi @ w_cand
            viol_idx = np.flatnonzero(all_m < 1.0 - 1e-7)
            w_l2 = w_cand
            if viol_idx.size == 0:
                break
            for vi in viol_idx[:40]:
                active_set.add(int(vi))
        if np.min(DeltaPhi @ w_l2) < 1.0 - 1e-4:
            w_l2 = w_curr
        l2_norm = float(np.linalg.norm(w_l2))
        if l2_norm > 1e-12:
            beta_chebyshev_l2 = w_l2 / l2_norm
            gamma_l2 = float(np.min(DeltaPhi @ beta_chebyshev_l2))

        beta_witness = beta_chebyshev_l2.copy()
    else:
        # Non-separable trace: extract minimal-slack LP witness direction
        w_raw = (
            np.asarray(res_prim_pair.x[:D], dtype=np.float64)
            if res_prim_pair.success
            else np.zeros(D)
        )
        norm_raw = float(np.linalg.norm(w_raw))
        if norm_raw > 1e-12:
            beta_witness = w_raw / norm_raw
        else:
            # Smooth squared-hinge SVM fallback when primal LP hits beta=0 tie
            def sq_hinge(w: np.ndarray) -> Tuple[float, np.ndarray]:
                margins = DeltaPhi @ w
                viol = np.maximum(0.0, 1.0 - margins)
                loss = 0.5 * 1e-2 * float(np.dot(w, w)) + 0.5 * float(np.mean(viol ** 2))
                grad = 1e-2 * w - (DeltaPhi.T @ viol) / M
                return loss, grad

            res_sh = minimize(sq_hinge, np.zeros(D), jac=True, method="L-BFGS-B")
            norm_sh = float(np.linalg.norm(res_sh.x))
            beta_witness = res_sh.x / norm_sh if norm_sh > 1e-12 else np.zeros(D)
        gamma_l2 = float(np.min(DeltaPhi @ beta_witness))

    # Compute deterministic rationalizability metrics of witness direction
    margins_witness = DeltaPhi @ beta_witness
    pairwise_satisfied = float(np.mean(margins_witness > 1e-12))
    # Step-level deterministic accuracy: chosen candidate strictly beats all 19 alternatives
    step_min_margin = np.full(T, np.inf)
    np.minimum.at(step_min_margin, step_ids, margins_witness)
    steps_rationalized = float(np.mean(step_min_margin > 1e-12))

    return {
        "n_decisions": T,
        "n_comparisons": M,
        "n_features": D,
        "is_strictly_rationalizable": is_strictly_rationalizable,
        "farkas_pairwise_conflict_index": v_pair_dual,
        "farkas_pairwise_primal_check": v_pair_primal,
        "primal_dual_gap": primal_dual_gap,
        "farkas_step_conflict_index": v_step_dual,
        "n_conflicted_steps_farkas": int(np.sum(step_conflict_weights > 1e-6)),
        "step_conflict_weights": step_conflict_weights,
        "chebyshev_margin_l2": gamma_l2,
        "chebyshev_margin_l1": gamma_l1,
        "beta_chebyshev_l2": beta_chebyshev_l2,
        "beta_chebyshev_l1": beta_chebyshev_l1,
        "beta_witness": beta_witness,
        "witness_pairwise_consistency": pairwise_satisfied,
        "witness_step_accuracy": steps_rationalized,
        "farkas_dual_alpha": alpha_pair,
    }


def conditional_logit_neg_loglik(
    beta: np.ndarray,
    Phi: np.ndarray,
    y: np.ndarray,
    l2_reg: float = 0.0,
) -> Tuple[float, np.ndarray]:
    """
    Compute negative penalized log-likelihood and exact gradient for Plackett-Luce /
    conditional logit:
        L(beta) = -sum_{t=1}^T [ beta^T phi_{t, y_t} - log sum_k exp(beta^T phi_{t,k}) ]
                  + 0.5 * l2_reg * ||beta||_2^2.
    """
    T = Phi.shape[0]
    utilities = np.einsum("tkd,d->tk", Phi, beta)
    log_Z = logsumexp(utilities, axis=1)
    chosen_u = utilities[np.arange(T), y]
    nll = float(-np.sum(chosen_u - log_Z) + 0.5 * l2_reg * np.dot(beta, beta))

    probs = np.exp(utilities - log_Z[:, None])
    expected_phi = np.einsum("tk,tkd->td", probs, Phi)
    chosen_phi = Phi[np.arange(T), y, :]
    grad = -np.sum(chosen_phi - expected_phi, axis=0) + l2_reg * beta
    return nll, grad


def fit_conditional_logit(
    Phi: np.ndarray,
    y: np.ndarray,
    l2_reg: float = 1e-2,
    beta_init: Optional[np.ndarray] = None,
) -> Dict[str, Any]:
    """
    Fit penalized conditional logit (Plackett-Luce) choice model via L-BFGS-B
    with analytical gradients.
    """
    Phi_arr, y_arr = validate_choice_tensor(Phi, y)
    assert y_arr is not None
    T, K, D = Phi_arr.shape
    x0 = (
        np.zeros(D, dtype=np.float64)
        if beta_init is None
        else np.asarray(beta_init, dtype=np.float64).copy()
    )

    res = minimize(
        conditional_logit_neg_loglik,
        x0=x0,
        args=(Phi_arr, y_arr, float(l2_reg)),
        jac=True,
        method="L-BFGS-B",
        options={"ftol": 1e-13, "gtol": 1e-9, "maxiter": 1000},
    )
    beta_hat = np.asarray(res.x, dtype=np.float64)
    nll_pen, grad_hat = conditional_logit_neg_loglik(beta_hat, Phi_arr, y_arr, l2_reg)
    nll_unpen, _ = conditional_logit_neg_loglik(beta_hat, Phi_arr, y_arr, 0.0)
    ll_unpen = -nll_unpen
    ll_pen = -nll_pen
    null_ll = float(-T * np.log(K))

    probs = predict_proba(Phi_arr, beta_hat)
    metrics = evaluate_choice_predictions(probs, y_arr)

    return {
        "beta_hat": beta_hat,
        "log_likelihood": ll_unpen,
        "penalized_log_likelihood": ll_pen,
        "null_log_likelihood": null_ll,
        "l2_reg": float(l2_reg),
        "grad_norm": float(np.linalg.norm(grad_hat)),
        "converged": bool(res.success or np.linalg.norm(grad_hat) < 1e-5),
        "n_decisions": T,
        "n_candidates": K,
        "n_features": D,
        "aic": float(2 * D - 2 * ll_unpen),
        "bic": float(D * np.log(max(T, 1)) - 2 * ll_unpen),
        "probs": probs,
        **metrics,
    }


def compute_fisher_spectrum(
    Phi: np.ndarray,
    beta: np.ndarray,
    feature_names: Optional[Sequence[str]] = None,
) -> Dict[str, Any]:
    """
    Compute the exact positive semi-definite Fisher Information Matrix:
        I(beta) = sum_{t=1}^T sum_{j=1}^K p_{t,j}(beta) (phi_{t,j} - mu_t)(phi_{t,j} - mu_t)^T
    and decompose it into stiff vs. sloppy reward eigendirections.
    """
    Phi_arr, _ = validate_choice_tensor(Phi, None)
    T, K, D = Phi_arr.shape
    beta_arr = np.asarray(beta, dtype=np.float64).reshape(D)
    names = (
        list(feature_names)
        if feature_names is not None
        else [f"feature_{i}" for i in range(D)]
    )

    probs = predict_proba(Phi_arr, beta_arr)  # (T, K)
    mu = np.einsum("tk,tkd->td", probs, Phi_arr)  # (T, D)
    centered = Phi_arr - mu[:, None, :]  # (T, K, D)
    # Weighted outer products: manifestly symmetric PSD without catastrophic cancellation
    weighted = centered * np.sqrt(probs)[:, :, None]  # (T, K, D)
    flat_w = weighted.reshape(T * K, D)
    fim = flat_w.T @ flat_w  # (D, D)
    fim = 0.5 * (fim + fim.T)

    eigvals_asc, eigvecs_asc = np.linalg.eigh(fim)
    eigvals = np.maximum(eigvals_asc[::-1], 0.0)
    eigvecs = eigvecs_asc[:, ::-1]  # columns are eigenvectors u_1 (stiffest) .. u_D (sloppiest)

    # Canonical sign convention for eigenvectors: align positively with beta_hat (or largest-magnitude entry)
    for r in range(D):
        proj = float(np.dot(eigvecs[:, r], beta_arr))
        if abs(proj) > 1e-12:
            if proj < 0:
                eigvecs[:, r] *= -1.0
        else:
            idx_max = int(np.argmax(np.abs(eigvecs[:, r])))
            if eigvecs[idx_max, r] < 0:
                eigvecs[:, r] *= -1.0

    trace_fim = float(np.sum(eigvals))
    if trace_fim > 1e-15:
        participation_ratio = float((trace_fim ** 2) / np.sum(eigvals ** 2))
        p_spec = eigvals / trace_fim
        p_pos = p_spec[p_spec > 1e-15]
        shannon_effective_rank = float(np.exp(-np.sum(p_pos * np.log(p_pos))))
    else:
        participation_ratio = 0.0
        shannon_effective_rank = 0.0

    cond_number = float(eigvals[0] / max(eigvals[-1], 1e-15)) if D > 0 else 1.0

    def describe_mode(vec: np.ndarray, val: float, rank_idx: int) -> Dict[str, Any]:
        order = np.argsort(np.abs(vec))[::-1][: min(4, D)]
        top_loadings = [
            {"feature": names[int(k)], "index": int(k), "loading": float(vec[int(k)])}
            for k in order
        ]
        return {
            "mode_rank": rank_idx + 1,
            "eigenvalue": float(val),
            "relative_eigenvalue": float(val / max(eigvals[0], 1e-15)),
            "asymptotic_se": float(1.0 / np.sqrt(max(val, 1e-15))),
            "beta_projection": float(np.dot(vec, beta_arr)),
            "top_loadings": top_loadings,
        }

    stiff_modes = [describe_mode(eigvecs[:, r], eigvals[r], r) for r in range(min(5, D))]
    sloppy_modes = [
        describe_mode(eigvecs[:, r], eigvals[r], r)
        for r in range(max(0, D - 5), D)
    ]

    return {
        "fisher_matrix": fim,
        "fisher_per_decision": fim / max(T, 1),
        "eigenvalues": eigvals,
        "eigenvectors": eigvecs,
        "trace": trace_fim,
        "participation_ratio_dim": participation_ratio,
        "shannon_effective_rank": shannon_effective_rank,
        "condition_number": cond_number,
        "n_null_modes_1e6": int(np.sum(eigvals <= 1e-6 * max(eigvals[0], 1e-15))),
        "n_sloppy_modes_1e2": int(np.sum(eigvals <= 1e-2 * max(eigvals[0], 1e-15))),
        "stiff_modes": stiff_modes,
        "sloppy_modes": sloppy_modes,
    }


def _profile_penalized_loglik_fixed_coord(
    coord_idx: int,
    coord_val: float,
    Phi: np.ndarray,
    y: np.ndarray,
    l2_reg: float,
    warm_other: np.ndarray,
) -> Tuple[float, np.ndarray]:
    """
    Maximize penalized log-likelihood over beta_{-coord_idx} with beta[coord_idx] == coord_val.
    Returns (max_penalized_ll, full_beta_opt).
    """
    T, _, D = Phi.shape
    if D == 1:
        beta_full = np.array([coord_val], dtype=np.float64)
        nll, _ = conditional_logit_neg_loglik(beta_full, Phi, y, l2_reg)
        return -nll, beta_full

    mask = np.ones(D, dtype=bool)
    mask[coord_idx] = False
    Phi_other = Phi[:, :, mask]  # (T, K, D-1)
    offset_u = coord_val * Phi[:, :, coord_idx]  # (T, K)
    const_reg = 0.5 * l2_reg * (coord_val ** 2)

    def sub_obj(b_other: np.ndarray) -> Tuple[float, np.ndarray]:
        u = offset_u + np.einsum("tkd,d->tk", Phi_other, b_other)
        log_Z = logsumexp(u, axis=1)
        chosen_u = u[np.arange(T), y]
        nll = float(
            -np.sum(chosen_u - log_Z) + const_reg + 0.5 * l2_reg * np.dot(b_other, b_other)
        )
        probs = np.exp(u - log_Z[:, None])
        exp_phi = np.einsum("tk,tkd->td", probs, Phi_other)
        ch_phi = Phi_other[np.arange(T), y, :]
        grad = -np.sum(ch_phi - exp_phi, axis=0) + l2_reg * b_other
        return nll, grad

    res = minimize(
        sub_obj,
        x0=warm_other,
        jac=True,
        method="L-BFGS-B",
        options={"ftol": 1e-12, "gtol": 1e-8, "maxiter": 400},
    )
    b_full = np.empty(D, dtype=np.float64)
    b_full[coord_idx] = coord_val
    b_full[mask] = res.x
    return float(-res.fun), b_full


def compute_coordinate_identifiability_bounds(
    Phi: np.ndarray,
    y: np.ndarray,
    beta_hat: Optional[np.ndarray] = None,
    l2_reg: float = 1e-2,
    delta_ll: Optional[float] = None,
    confidence: float = 0.95,
    simultaneous: bool = False,
    feature_names: Optional[Sequence[str]] = None,
    max_abs_bound: float = 250.0,
) -> Dict[str, Any]:
    """
    Compute exact coordinate-wise identifiability bounds [beta_i^min, beta_i^max]
    by projecting the convex likelihood superlevel set:
        K_Delta = { beta in R^D : ell_lambda(beta) >= ell_lambda(beta_hat) - Delta }
    onto each coordinate axis via exact 1D concave profile optimization + Brent root finding.

    Parameters
    ----------
    delta_ll : float, optional
        Log-likelihood drop threshold Delta > 0. If None, uses 0.5 * chi2_{df, confidence}
        with df = D if simultaneous=True (joint Scheffe confidence set) else df = 1
        (profile likelihood confidence interval).
    """
    Phi_arr, y_arr = validate_choice_tensor(Phi, y)
    assert y_arr is not None
    T, K, D = Phi_arr.shape
    names = (
        list(feature_names)
        if feature_names is not None
        else [f"feature_{i}" for i in range(D)]
    )

    if beta_hat is None:
        fit = fit_conditional_logit(Phi_arr, y_arr, l2_reg=l2_reg)
        b_hat = fit["beta_hat"]
        ll_star = fit["penalized_log_likelihood"]
    else:
        b_hat = np.asarray(beta_hat, dtype=np.float64).reshape(D)
        nll_star, _ = conditional_logit_neg_loglik(b_hat, Phi_arr, y_arr, l2_reg)
        ll_star = -nll_star

    df = D if simultaneous else 1
    delta = (
        float(delta_ll)
        if delta_ll is not None
        else float(0.5 * chi2.ppf(confidence, df=df))
    )
    target_ll = ll_star - delta

    # Use regularized Hessian inverse diagonal for smart initial bracket step sizes
    fim_info = compute_fisher_spectrum(Phi_arr, b_hat, feature_names=names)
    hess_reg = fim_info["fisher_matrix"] + l2_reg * np.eye(D)
    try:
        cov_approx = np.linalg.inv(hess_reg)
        se_approx = np.sqrt(np.maximum(np.diag(cov_approx), 1e-8))
    except np.linalg.LinAlgError:
        se_approx = np.ones(D, dtype=np.float64)

    bounds_table: List[Dict[str, Any]] = []
    witness_vectors: Dict[str, np.ndarray] = {}

    for i in range(D):
        mask = np.ones(D, dtype=bool)
        mask[i] = False
        b_other_hat = b_hat[mask]
        step0 = max(float(se_approx[i]) * np.sqrt(2.0 * delta), 0.1)

        def find_side_bound(direction: float) -> Tuple[float, np.ndarray, bool]:
            # Expand bracket from b_hat[i] along direction (+1 or -1) until profile_ll < target_ll
            v_in = float(b_hat[i])
            b_in = b_hat.copy()
            warm = b_other_hat.copy()
            step = step0
            v_out = v_in + direction * step
            capped = False

            while True:
                if abs(v_out - b_hat[i]) > max_abs_bound:
                    v_out = float(b_hat[i] + direction * max_abs_bound)
                    ll_out, b_out = _profile_penalized_loglik_fixed_coord(
                        i, v_out, Phi_arr, y_arr, l2_reg, warm
                    )
                    if ll_out >= target_ll:
                        return v_out, b_out, True
                    capped = False
                    break

                ll_out, b_out = _profile_penalized_loglik_fixed_coord(
                    i, v_out, Phi_arr, y_arr, l2_reg, warm
                )
                if ll_out < target_ll:
                    break
                v_in = v_out
                b_in = b_out
                warm = b_out[mask]
                step *= 2.0
                v_out = float(b_hat[i] + direction * step)

            # Brent root-finding on [min(v_in, v_out), max(v_in, v_out)]
            last_beta = [b_in]

            def root_fn(v: float) -> float:
                ll_v, b_v = _profile_penalized_loglik_fixed_coord(
                    i, v, Phi_arr, y_arr, l2_reg, last_beta[0][mask]
                )
                last_beta[0] = b_v
                return ll_v - target_ll

            a_br, b_br = (v_out, v_in) if direction < 0 else (v_in, v_out)
            v_root = float(brentq(root_fn, a_br, b_br, xtol=1e-5, rtol=1e-5, maxiter=60))
            _, b_root = _profile_penalized_loglik_fixed_coord(
                i, v_root, Phi_arr, y_arr, l2_reg, last_beta[0][mask]
            )
            return v_root, b_root, capped

        b_min, vec_min, cap_min = find_side_bound(-1.0)
        b_max, vec_max, cap_max = find_side_bound(+1.0)

        if b_min > 1e-9:
            sign_status = "guaranteed_positive"
        elif b_max < -1e-9:
            sign_status = "guaranteed_negative"
        else:
            sign_status = "sign_ambiguous"

        witness_vectors[f"{names[i]}__min"] = vec_min
        witness_vectors[f"{names[i]}__max"] = vec_max

        bounds_table.append(
            {
                "index": i,
                "feature": names[i],
                "beta_hat": float(b_hat[i]),
                "beta_min": float(b_min),
                "beta_max": float(b_max),
                "interval_width": float(b_max - b_min),
                "wald_se": float(se_approx[i]),
                "sign_status": sign_status,
                "hit_cap": bool(cap_min or cap_max),
            }
        )

    n_pos = sum(1 for r in bounds_table if r["sign_status"] == "guaranteed_positive")
    n_neg = sum(1 for r in bounds_table if r["sign_status"] == "guaranteed_negative")
    n_amb = sum(1 for r in bounds_table if r["sign_status"] == "sign_ambiguous")

    return {
        "beta_hat": b_hat,
        "penalized_ll_star": ll_star,
        "delta_ll": delta,
        "confidence": confidence,
        "simultaneous": simultaneous,
        "l2_reg": l2_reg,
        "n_guaranteed_positive": n_pos,
        "n_guaranteed_negative": n_neg,
        "n_sign_ambiguous": n_amb,
        "bounds": bounds_table,
        "witness_vectors": witness_vectors,
    }


def compute_eigenvector_boundary_witnesses(
    Phi: np.ndarray,
    y: np.ndarray,
    beta_hat: np.ndarray,
    eigenvectors: np.ndarray,
    l2_reg: float = 1e-2,
    delta_ll: float = 1.920729,
    max_radius: float = 250.0,
) -> List[Dict[str, Any]]:
    """
    Find exact boundary points beta_hat +/- tau_r * u_r along each Fisher eigenvector u_r
    where ell_lambda(beta_hat +/- tau_r u_r) = ell_lambda(beta_hat) - delta_ll.
    """
    Phi_arr, y_arr = validate_choice_tensor(Phi, y)
    assert y_arr is not None
    D = Phi_arr.shape[2]
    nll_star, _ = conditional_logit_neg_loglik(beta_hat, Phi_arr, y_arr, l2_reg)
    ll_star = -nll_star
    target_ll = ll_star - delta_ll

    records: List[Dict[str, Any]] = []
    for r in range(D):
        u_r = eigenvectors[:, r]
        for sign_label, sgn in [("+", 1.0), ("-", -1.0)]:
            direction = sgn * u_r

            def ray_diff(tau: float) -> float:
                nll_t, _ = conditional_logit_neg_loglik(
                    beta_hat + tau * direction, Phi_arr, y_arr, l2_reg
                )
                return (-nll_t) - target_ll

            tau_hi = 0.1
            while tau_hi < max_radius and ray_diff(tau_hi) > 0.0:
                tau_hi *= 2.0
            if tau_hi >= max_radius and ray_diff(max_radius) >= 0.0:
                tau_star = max_radius
            else:
                tau_hi = min(tau_hi, max_radius)
                tau_star = float(brentq(ray_diff, 0.0, tau_hi, xtol=1e-6, maxiter=60))

            records.append(
                {
                    "mode_rank": r + 1,
                    "direction_sign": sign_label,
                    "radius_tau": tau_star,
                    "beta": beta_hat + tau_star * direction,
                }
            )
    return records


def quantify_predictive_invariance(
    Phi_eval: np.ndarray,
    beta_hat: np.ndarray,
    compatible_betas: Dict[str, np.ndarray],
    Phi_ood: Optional[np.ndarray] = None,
) -> Dict[str, Any]:
    """
    Compare parameter displacement against actual choice-distribution Total Variation (TV)
    distance and Top-1 disagreement across compatible reward vectors beta in K_Delta.

    Separates:
    - Benign parameter non-identifiability (large ||beta - beta_hat||_2 or large cosine
      angle, yet small d_TV(P_beta, P_{beta_hat}) on in-distribution candidate sets).
    - Actionable predictive ambiguity (large d_TV, especially on symmetry-breaking / OOD
      candidate sets Phi_ood).
    """
    Phi_in, _ = validate_choice_tensor(Phi_eval, None)
    b_ref = np.asarray(beta_hat, dtype=np.float64).reshape(-1)
    norm_ref = max(float(np.linalg.norm(b_ref)), 1e-12)
    p_ref_in = predict_proba(Phi_in, b_ref)
    top1_ref_in = np.argmax(p_ref_in, axis=1)

    p_ref_ood = predict_proba(Phi_ood, b_ref) if Phi_ood is not None else None
    top1_ref_ood = np.argmax(p_ref_ood, axis=1) if p_ref_ood is not None else None

    rows: List[Dict[str, Any]] = []
    for label, b_alt_raw in compatible_betas.items():
        b_alt = np.asarray(b_alt_raw, dtype=np.float64).reshape(-1)
        norm_alt = max(float(np.linalg.norm(b_alt)), 1e-12)
        cos_sim = float(np.clip(np.dot(b_ref, b_alt) / (norm_ref * norm_alt), -1.0, 1.0))
        rel_l2 = float(np.linalg.norm(b_alt - b_ref) / norm_ref)

        p_alt_in = predict_proba(Phi_in, b_alt)
        tv_per_step_in = 0.5 * np.sum(np.abs(p_alt_in - p_ref_in), axis=1)
        top1_flip_in = float(np.mean(np.argmax(p_alt_in, axis=1) != top1_ref_in))

        entry: Dict[str, Any] = {
            "witness": label,
            "cosine_similarity": cos_sim,
            "cosine_distance": 1.0 - cos_sim,
            "relative_l2_shift": rel_l2,
            "mean_tv_in": float(np.mean(tv_per_step_in)),
            "max_tv_in": float(np.max(tv_per_step_in)),
            "top1_flip_rate_in": top1_flip_in,
        }
        if Phi_ood is not None and p_ref_ood is not None and top1_ref_ood is not None:
            p_alt_ood = predict_proba(Phi_ood, b_alt)
            tv_ood = 0.5 * np.sum(np.abs(p_alt_ood - p_ref_ood), axis=1)
            entry["mean_tv_ood"] = float(np.mean(tv_ood))
            entry["max_tv_ood"] = float(np.max(tv_ood))
            entry["top1_flip_rate_ood"] = float(
                np.mean(np.argmax(p_alt_ood, axis=1) != top1_ref_ood)
            )
        rows.append(entry)

    mean_tvs = [r["mean_tv_in"] for r in rows] if rows else [0.0]
    max_tvs = [r["max_tv_in"] for r in rows] if rows else [0.0]
    rel_shifts = [r["relative_l2_shift"] for r in rows] if rows else [0.0]
    flips = [r["top1_flip_rate_in"] for r in rows] if rows else [0.0]

    summary: Dict[str, Any] = {
        "n_witnesses": len(rows),
        "max_relative_l2_shift": float(np.max(rel_shifts)),
        "max_cosine_distance": float(max((r["cosine_distance"] for r in rows), default=0.0)),
        "sup_mean_tv_in": float(np.max(mean_tvs)),
        "sup_pointwise_tv_in": float(np.max(max_tvs)),
        "sup_top1_flip_rate_in": float(np.max(flips)),
        "invariance_ratio_shift_over_tv": float(
            np.max(rel_shifts) / max(float(np.max(mean_tvs)), 1e-8)
        ),
        "witness_details": rows,
    }
    if Phi_ood is not None and rows:
        summary["sup_mean_tv_ood"] = float(max(r["mean_tv_ood"] for r in rows))
        summary["sup_top1_flip_rate_ood"] = float(
            max(r["top1_flip_rate_ood"] for r in rows)
        )
    return summary
