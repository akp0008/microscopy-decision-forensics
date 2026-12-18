"""
Direction D — Prospective Optimal Experiment Design: The Next Most Informative Query.

Author: Ayush Kumar Pandey
Affiliation: Department of Physics, Indian Institute of Technology Roorkee, India

Mathematical Framework:
Given an ensemble of H competing plausible policies/models M = {M_1, ..., M_H} with
prior/posterior probabilities pi in Delta^{H-1} (either boundary reward vectors
{beta^(m)} from the compatible confidence set K_Delta in Direction A, or distinct
mechanistic hypotheses from Directions B/C), a prospective K-patch candidate set
C_query induces model-conditional choice distributions p^(m)_j = P(Y = j | C_query, M_m)
and mixture marginal p_bar_j = sum_{m=1}^H pi_m p^(m)_j.

1. BALD / Generalized Jensen-Shannon Mutual Information:
       I(Y; M | C_query) = H(p_bar) - sum_{m=1}^H pi_m H(p^(m))
                         = sum_{m=1}^H pi_m D_KL(p^(m) || p_bar) >= 0.
   Maximizing I(Y; M | C_query) selects real AFM candidate sets where each plausible
   hypothesis makes a sharp, confident prediction (low H(p^(m))) while the hypotheses
   disagree maximally on which patch will be chosen (high H(p_bar)).

2. Pairwise Kemeny Rank Disagreement:
   Measures ordinal ranking divergence across all K*(K-1)/2 candidate pairs in C_query.

3. Master-Scan Prospective 20-Patch Montage Synthesis:
   Constructs non-overlapping 20-patch queries directly from `scan_main_0000.ibw`
   (`Amplitude2`) via greedy BALD maximization + 1-swap local coordinate exchange,
   clearly labeled as unperformed prospective experimental recommendations.

4. Quantitative Sequential Active-Learning Validation:
   Proves rapid collapse of posterior hypothesis entropy, reward-cone uncertainty,
   and held-out test regret compared against random candidate-set queries on both
   synthetic ground-truth policies and held-out simulated AFM policies.
"""

from __future__ import annotations

from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple
import numpy as np
from scipy.special import logsumexp


def _shannon_entropy_rows(P: np.ndarray) -> np.ndarray:
    """Compute Shannon entropy H(p) in nats along the last axis of probability array P."""
    P_safe = np.clip(P, 1e-15, 1.0)
    return -np.sum(P_safe * np.log(P_safe), axis=-1)


def score_candidate_set_informativeness(
    model_probs: np.ndarray,
    prior_weights: Optional[np.ndarray] = None,
) -> Dict[str, float]:
    """
    Compute BALD / Jensen-Shannon mutual information I(Y; M | C), mixture entropy,
    mean conditional entropy, pairwise Kemeny rank disagreement, and distinct Top-1
    winner count for a single candidate set C.

    Parameters
    ----------
    model_probs : ndarray of shape (H, K)
        p^(m)_j = P(Y = j | C, M_m) for m = 0..H-1, j = 0..K-1.
    prior_weights : ndarray of shape (H,), optional
        Prior/posterior weights pi_m >= 0 summing to 1. Defaults to uniform 1/H.
    """
    P = np.asarray(model_probs, dtype=np.float64)
    if P.ndim != 2:
        raise ValueError(f"Expected model_probs of shape (H, K), got {P.shape}")
    H, K = P.shape
    if prior_weights is None:
        pi = np.full(H, 1.0 / max(H, 1), dtype=np.float64)
    else:
        pi = np.asarray(prior_weights, dtype=np.float64).reshape(H)
        pi = pi / max(float(np.sum(pi)), 1e-15)

    p_bar = pi @ P  # (K,)
    h_mix = float(_shannon_entropy_rows(p_bar[None, :])[0])
    h_cond = float(np.dot(pi, _shannon_entropy_rows(P)))
    bald_mi = float(max(0.0, h_mix - h_cond))

    # Pairwise Kemeny rank disagreement across model pairs (m < m')
    if H >= 2 and K >= 2:
        # Compare all pairs (j < k) across models
        idx_j, idx_k = np.triu_indices(K, k=1)
        diff_signs = np.sign(P[:, idx_j] - P[:, idx_k])  # (H, K*(K-1)/2)
        m_a, m_b = np.triu_indices(H, k=1)
        discord = (diff_signs[m_a] * diff_signs[m_b]) < 0
        # Weight by pi_{m_a} * pi_{m_b}
        pair_w = pi[m_a] * pi[m_b]
        w_sum = float(np.sum(pair_w))
        if w_sum > 1e-15:
            kemeny = float(np.sum(pair_w[:, None] * discord) / (w_sum * len(idx_j)))
        else:
            kemeny = float(np.mean(discord))
    else:
        kemeny = 0.0

    top1_winners = np.argmax(P, axis=1)
    n_distinct_winners = int(len(np.unique(top1_winners)))

    # Maximum pairwise Total Variation distance across ensemble members
    if H >= 2:
        m_a, m_b = np.triu_indices(H, k=1)
        max_tv = float(0.5 * np.max(np.sum(np.abs(P[m_a] - P[m_b]), axis=1)))
    else:
        max_tv = 0.0

    return {
        "bald_mutual_information_nats": bald_mi,
        "bald_mutual_information_bits": float(bald_mi / np.log(2.0)),
        "mixture_entropy_nats": h_mix,
        "expected_conditional_entropy_nats": h_cond,
        "kemeny_rank_disagreement": kemeny,
        "n_distinct_top1_winners": n_distinct_winners,
        "max_pairwise_tv": max_tv,
    }


def rank_prospective_candidate_sets(
    Phi_pool: np.ndarray,
    ensemble_betas: np.ndarray,
    prior_weights: Optional[np.ndarray] = None,
    ensemble_names: Optional[Sequence[str]] = None,
) -> Dict[str, Any]:
    """
    Evaluate and rank a pool of S candidate sets Phi_pool (shape S x K x D) under an
    ensemble of H linear/logit reward models ensemble_betas (shape H x D).
    """
    Phi = np.asarray(Phi_pool, dtype=np.float64)
    B = np.asarray(ensemble_betas, dtype=np.float64)
    S, K, D = Phi.shape
    H = B.shape[0]
    names = (
        list(ensemble_names)
        if ensemble_names is not None
        else [f"model_{m}" for m in range(H)]
    )

    # Utilities: (S, H, K)
    logits = np.einsum("skd,hd->shk", Phi, B)
    log_Z = logsumexp(logits, axis=2, keepdims=True)
    probs_all = np.exp(logits - log_Z)  # (S, H, K)

    records: List[Dict[str, Any]] = []
    for s in range(S):
        sc = score_candidate_set_informativeness(probs_all[s], prior_weights)
        winners = {names[m]: int(np.argmax(probs_all[s, m])) for m in range(H)}
        records.append({"query_index": s, "model_top1_choices": winners, **sc})

    order = sorted(
        range(S),
        key=lambda idx: records[idx]["bald_mutual_information_nats"],
        reverse=True,
    )
    bald_vals = np.array([r["bald_mutual_information_nats"] for r in records])

    return {
        "n_pool_queries": S,
        "n_models": H,
        "mean_pool_bald_nats": float(np.mean(bald_vals)),
        "median_pool_bald_nats": float(np.median(bald_vals)),
        "max_pool_bald_nats": float(np.max(bald_vals)),
        "min_pool_bald_nats": float(np.min(bald_vals)),
        "active_over_random_info_gain_ratio": float(
            np.max(bald_vals) / max(float(np.mean(bald_vals)), 1e-12)
        ),
        "top_queries": [records[i] for i in order[: min(10, S)]],
        "least_informative_queries": [records[i] for i in order[-min(3, S) :]],
        "ranked_indices": order,
    }


def design_optimal_afm_montage_query(
    candidate_patch_features: np.ndarray,
    candidate_coords_rc: np.ndarray,
    ensemble_betas: np.ndarray,
    K: int = 20,
    min_spatial_separation_px: float = 20.0,
    prior_weights: Optional[np.ndarray] = None,
    ensemble_names: Optional[Sequence[str]] = None,
    n_random_baselines: int = 200,
    seed: int = 42,
) -> Dict[str, Any]:
    """
    Synthesize an optimal prospective K-patch query montage directly from a bank of real
    non-overlapping 20x20 windows on the master AFM scan (`Amplitude2`), maximizing
    BALD mutual information I(Y; M | C_query) subject to pairwise spatial separation
    >= `min_spatial_separation_px` on the scan.

    Algorithm:
    1. Seed with diverse per-model utility maximizers (respecting spatial non-overlap)
       so each competing model's preferred physical motif is represented.
    2. Sequentially add remaining patches greedily maximizing marginal BALD I(Y; M | C).
    3. Refine via 2 passes of 1-swap local exchange across the master-scan patch bank.

    NOTE: This produces an UNPERFORMED prospective experimental query recommendation
    designed to maximally adjudicate competing hypotheses in a future GPT query.
    """
    F_bank = np.asarray(candidate_patch_features, dtype=np.float64)  # (N_bank, D)
    rc_bank = np.asarray(candidate_coords_rc, dtype=np.float64)  # (N_bank, 2)
    B = np.asarray(ensemble_betas, dtype=np.float64)  # (H, D)
    N_bank, D = F_bank.shape
    H = B.shape[0]
    names = (
        list(ensemble_names)
        if ensemble_names is not None
        else [f"model_{m}" for m in range(H)]
    )
    pi = (
        np.full(H, 1.0 / H, dtype=np.float64)
        if prior_weights is None
        else np.asarray(prior_weights, dtype=np.float64) / np.sum(prior_weights)
    )

    # Precompute utility matrix U of shape (H, N_bank)
    U = B @ F_bank.T  # (H, N_bank)

    def spatially_compatible(idx_cand: int, chosen_list: List[int]) -> bool:
        if not chosen_list or min_spatial_separation_px <= 0:
            return True
        rc_c = rc_bank[idx_cand]
        rc_sel = rc_bank[chosen_list]
        dists = np.hypot(rc_sel[:, 0] - rc_c[0], rc_sel[:, 1] - rc_c[1])
        return bool(np.all(dists >= min_spatial_separation_px - 1e-9))

    def subset_bald(idxs: Sequence[int]) -> float:
        u_sub = U[:, idxs]  # (H, len(idxs))
        p_sub = np.exp(u_sub - logsumexp(u_sub, axis=1, keepdims=True))
        p_mix = pi @ p_sub
        h_mix = -float(np.sum(np.clip(p_mix, 1e-15, 1.0) * np.log(np.clip(p_mix, 1e-15, 1.0))))
        h_c = -float(
            np.dot(
                pi,
                np.sum(np.clip(p_sub, 1e-15, 1.0) * np.log(np.clip(p_sub, 1e-15, 1.0)), axis=1),
            )
        )
        return max(0.0, h_mix - h_c)

    selected: List[int] = []
    # Phase 1: Seed 1 top contrasting patch per hypothesis (up to min(H, K//2))
    for m in range(min(H, K // 2)):
        # Advantage of model m over average of other models
        other_mean = (np.sum(U, axis=0) - U[m]) / max(H - 1, 1)
        contrast = U[m] - other_mean
        for cand in np.argsort(contrast)[::-1]:
            c_int = int(cand)
            if c_int not in selected and spatially_compatible(c_int, selected):
                selected.append(c_int)
                break

    # Phase 2: Greedy forward BALD completion up to K patches
    while len(selected) < K:
        best_cand = -1
        best_val = -1.0
        for c_int in range(N_bank):
            if c_int in selected or not spatially_compatible(c_int, selected):
                continue
            val = subset_bald(selected + [c_int])
            if val > best_val:
                best_val = val
                best_cand = c_int
        if best_cand < 0:
            break
        selected.append(best_cand)

    # Phase 3: 1-swap coordinate exchange refinement (1 pass over K slots)
    cur_bald = subset_bald(selected)
    # Pre-filter candidate pool to top-scoring / high-variance items for fast exact swap
    u_var = np.var(U, axis=0)
    swap_pool = [int(i) for i in np.argsort(u_var)[::-1][: min(180, N_bank)]]
    for slot in range(len(selected)):
        others = selected[:slot] + selected[slot + 1 :]
        best_replacement = selected[slot]
        for cand in swap_pool:
            if cand in selected or not spatially_compatible(cand, others):
                continue
            trial = others + [cand]
            val = subset_bald(trial)
            if val > cur_bald + 1e-6:
                cur_bald = val
                best_replacement = cand
        selected[slot] = best_replacement

    u_opt = U[:, selected]
    p_opt = np.exp(u_opt - logsumexp(u_opt, axis=1, keepdims=True))
    opt_metrics = score_candidate_set_informativeness(p_opt, pi)

    # Compare against `n_random_baselines` spatially-valid random K-patch montages from the same scan
    rng = np.random.default_rng(seed)
    rand_balds: List[float] = []
    rand_kemeny: List[float] = []
    for _ in range(n_random_baselines):
        perm = rng.permutation(N_bank)
        r_sel: List[int] = []
        for idx_p in perm:
            ii = int(idx_p)
            if spatially_compatible(ii, r_sel):
                r_sel.append(ii)
                if len(r_sel) == K:
                    break
        if len(r_sel) == K:
            u_r = U[:, r_sel]
            p_r = np.exp(u_r - logsumexp(u_r, axis=1, keepdims=True))
            sc_r = score_candidate_set_informativeness(p_r, pi)
            rand_balds.append(sc_r["bald_mutual_information_nats"])
            rand_kemeny.append(sc_r["kemeny_rank_disagreement"])

    model_predictions = {
        names[m]: {
            "predicted_candidate_slot": int(np.argmax(p_opt[m])),
            "predicted_patch_bank_idx": int(selected[int(np.argmax(p_opt[m]))]),
            "predicted_coord_rc": [
                int(rc_bank[selected[int(np.argmax(p_opt[m]))], 0]),
                int(rc_bank[selected[int(np.argmax(p_opt[m]))], 1]),
            ],
            "win_probability": float(np.max(p_opt[m])),
        }
        for m in range(H)
    }

    return {
        "status": "prospective_unperformed_experimental_recommendation",
        "k_candidates": len(selected),
        "min_spatial_separation_px": min_spatial_separation_px,
        "selected_bank_indices": selected,
        "selected_coords_rc": [[int(rc_bank[i, 0]), int(rc_bank[i, 1])] for i in selected],
        "optimal_query_metrics": opt_metrics,
        "theoretical_upper_bound_nats": float(min(np.log(K), np.log(max(H, 1)))),
        "fraction_of_theoretical_max_achieved": float(
            opt_metrics["bald_mutual_information_nats"]
            / max(min(np.log(K), np.log(max(H, 1))), 1e-12)
        ),
        "random_montage_mean_bald_nats": float(np.mean(rand_balds)) if rand_balds else 0.0,
        "random_montage_std_bald_nats": float(np.std(rand_balds)) if rand_balds else 0.0,
        "random_montage_mean_kemeny": float(np.mean(rand_kemeny)) if rand_kemeny else 0.0,
        "information_gain_multiplier_vs_random": float(
            opt_metrics["bald_mutual_information_nats"]
            / max(float(np.mean(rand_balds)) if rand_balds else 1e-12, 1e-12)
        ),
        "per_hypothesis_predicted_winners": model_predictions,
    }


def run_sequential_active_learning_benchmark(
    Phi_query_pool: np.ndarray,
    Phi_eval_test: np.ndarray,
    hypothesis_betas: np.ndarray,
    true_model_idx: int = 0,
    max_queries: int = 25,
    n_trials: int = 50,
    deterministic_oracle: bool = False,
    seed: int = 42,
) -> Dict[str, Any]:
    """
    Quantitatively validate BALD Optimal Experiment Design vs. Random Query Selection
    for Bayesian inverse preference identification!

    At each trial:
    - True oracle chooses from C_q according to P(Y | C_q, beta_{true_model_idx})
      (or deterministic argmax with small temperature if deterministic_oracle=True).
    - Learner maintains exact Bayesian posterior pi_q over hypothesis_betas (H models;
      can be a fine grid/ensemble of 30-100 continuous reward vectors or discrete policies)
      and selects C_{q+1} without replacement from Phi_query_pool either by:
        (a) Active BALD mutual information maximization I(Y; M | C, pi_q)
        (b) Uniform random candidate-set selection.
    - Tracks at every query step q = 0..max_queries:
        1. Posterior entropy H(pi_q) in nats
        2. Posterior mass on true model pi_q[true_model_idx]
        3. Held-out test Top-1 prediction accuracy on Phi_eval_test against oracle Top-1
        4. Expected true-reward simple regret on Phi_eval_test:
               (1/S_test) sum_s [ max_j R_true(x_{s,j}) - R_true(x_{s, j_hat(s)}) ].
    """
    Phi_pool = np.asarray(Phi_query_pool, dtype=np.float64)
    Phi_test = np.asarray(Phi_eval_test, dtype=np.float64)
    B = np.asarray(hypothesis_betas, dtype=np.float64)
    S_pool, K, D = Phi_pool.shape
    H = B.shape[0]
    Q = min(int(max_queries), S_pool)

    # Precompute pool choice probabilities for all H models: (S_pool, H, K)
    logits_pool = np.einsum("skd,hd->shk", Phi_pool, B)
    probs_pool = np.exp(logits_pool - logsumexp(logits_pool, axis=2, keepdims=True))

    # Precompute test utilities & probabilities: (S_test, H, K)
    logits_test = np.einsum("skd,hd->shk", Phi_test, B)
    probs_test = np.exp(logits_test - logsumexp(logits_test, axis=2, keepdims=True))
    true_u_test = logits_test[:, true_model_idx, :]  # (S_test, K)
    true_max_u_test = np.max(true_u_test, axis=1)  # (S_test,)
    true_top1_test = np.argmax(true_u_test, axis=1)

    def eval_posterior(pi_vec: np.ndarray) -> Tuple[float, float, float, float]:
        pi_safe = np.clip(pi_vec, 1e-15, 1.0)
        ent = float(-np.sum(pi_safe * np.log(pi_safe)))
        true_mass = float(pi_vec[true_model_idx])
        # Bayes-optimal predictive distribution on test set: (S_test, K)
        p_pred = np.einsum("h,shk->sk", pi_vec, probs_test)
        pred_choices = np.argmax(p_pred, axis=1)
        top1_acc = float(np.mean(pred_choices == true_top1_test))
        chosen_true_u = true_u_test[np.arange(Phi_test.shape[0]), pred_choices]
        regret = float(np.mean(true_max_u_test - chosen_true_u))
        return ent, true_mass, top1_acc, regret

    strategies = ["active_bald", "random"]
    curves: Dict[str, Dict[str, np.ndarray]] = {
        st: {
            "posterior_entropy": np.zeros((n_trials, Q + 1)),
            "true_posterior_mass": np.zeros((n_trials, Q + 1)),
            "test_top1_agreement": np.zeros((n_trials, Q + 1)),
            "test_simple_regret": np.zeros((n_trials, Q + 1)),
        }
        for st in strategies
    }

    rng = np.random.default_rng(seed)
    for tr in range(n_trials):
        # Pre-draw oracle realization for each pool item for paired variance reduction!
        if deterministic_oracle:
            oracle_y = np.argmax(logits_pool[:, true_model_idx, :], axis=1)
        else:
            p_true_pool = probs_pool[:, true_model_idx, :]
            cdf = np.cumsum(p_true_pool, axis=1)
            cdf[:, -1] = 1.0
            u_rand = rng.random(S_pool)[:, None]
            oracle_y = np.argmax(u_rand <= cdf, axis=1)

        rand_order = rng.permutation(S_pool)

        for st in strategies:
            pi = np.full(H, 1.0 / H, dtype=np.float64)
            available = np.ones(S_pool, dtype=bool)

            e0, m0, a0, r0 = eval_posterior(pi)
            curves[st]["posterior_entropy"][tr, 0] = e0
            curves[st]["true_posterior_mass"][tr, 0] = m0
            curves[st]["test_top1_agreement"][tr, 0] = a0
            curves[st]["test_simple_regret"][tr, 0] = r0

            for q in range(1, Q + 1):
                if st == "active_bald":
                    avail_idx = np.flatnonzero(available)
                    P_av = probs_pool[avail_idx]  # (S_av, H, K)
                    p_mix = np.einsum("h,shk->sk", pi, P_av)
                    h_mix = _shannon_entropy_rows(p_mix)
                    h_cond = np.einsum("h,sh->s", pi, _shannon_entropy_rows(P_av))
                    bald_scores = h_mix - h_cond
                    chosen_pool_idx = int(avail_idx[int(np.argmax(bald_scores))])
                else:
                    chosen_pool_idx = int(rand_order[q - 1])

                available[chosen_pool_idx] = False
                y_obs = int(oracle_y[chosen_pool_idx])

                # Exact Bayesian posterior update: pi_new[m] propto pi[m] * P(y_obs | C_q, M_m)
                lik = np.clip(probs_pool[chosen_pool_idx, :, y_obs], 1e-15, 1.0)
                pi = pi * lik
                pi = pi / np.sum(pi)

                eq, mq, aq, rq = eval_posterior(pi)
                curves[st]["posterior_entropy"][tr, q] = eq
                curves[st]["true_posterior_mass"][tr, q] = mq
                curves[st]["test_top1_agreement"][tr, q] = aq
                curves[st]["test_simple_regret"][tr, q] = rq

    summary: Dict[str, Any] = {
        "n_hypotheses": H,
        "pool_size": S_pool,
        "max_queries": Q,
        "n_trials": n_trials,
    }
    for st in strategies:
        summary[st] = {
            metric: np.mean(arr, axis=0).tolist()
            for metric, arr in curves[st].items()
        }
        summary[f"{st}_se"] = {
            metric: (np.std(arr, axis=0) / np.sqrt(max(n_trials, 1))).tolist()
            for metric, arr in curves[st].items()
        }

    # Sample-efficiency speedup: queries needed to drop below 25% of initial entropy log(H)
    target_ent = 0.25 * float(np.log(max(H, 2)))
    act_ent = np.array(summary["active_bald"]["posterior_entropy"])
    rnd_ent = np.array(summary["random"]["posterior_entropy"])
    q_act = int(np.flatnonzero(act_ent <= target_ent)[0]) if np.any(act_ent <= target_ent) else Q
    q_rnd = int(np.flatnonzero(rnd_ent <= target_ent)[0]) if np.any(rnd_ent <= target_ent) else Q

    summary["target_entropy_25pct_threshold"] = target_ent
    summary["queries_to_75pct_entropy_reduction_active"] = q_act
    summary["queries_to_75pct_entropy_reduction_random"] = q_rnd
    summary["query_efficiency_speedup_factor"] = float(q_rnd / max(q_act, 1))
    return summary
