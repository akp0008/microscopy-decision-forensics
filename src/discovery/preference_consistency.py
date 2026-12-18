"""
Direction B — Revealed Preference Consistency, Inter-Trace Heterogeneity,
Context Effects & Policy Stationarity.

Author: Ayush Kumar Pandey
Affiliation: Department of Physics, Indian Institute of Technology Roorkee, India

Key Mathematical Components:
1. Cauchy-Schwarz Inter-Trace Identical-Policy Theorem & Exact Divergence Test:
   For any identical choice policy p_t applied independently twice to the same T
   candidate sets (each of size K), expected choice agreement satisfies:
       E[A] = (1/T) sum_{t=1}^T sum_{j=1}^K p_{t,j}^2 >= 1/K  (with equality iff uniform).
   Observing A << 1/K (or significantly below the concentrated self-collision rate
   sum_j p_{t,j}^2) mathematically refutes trace-invariant policy homogeneity.
   We also compute a formal Likelihood-Ratio Test (LRT) & label-swap permutation p-value
   for H_0: beta^(a) == beta^(b).

2. Empirical Revealed-Preference Graph & Cycle / SARP / Houtman-Maks Audit:
   Using ONLY actually observed choices (never inventing unobserved comparisons),
   constructs the directed preference multigraph W_{u,v} over recurring exact patches
   (or registered spatially overlapping AFM regions), detects 2-cycles (WARP reversals)
   and k-cycles (SCCs / SARP violations), computes the exact Houtman-Maks acyclic
   edge consistency fraction, and calibrates every statistic against a Monte Carlo
   Plackett-Luce softmax null so finite-temperature stochasticity is never misdiagnosed
   as cyclic irrationality.

3. Competing Decision-Law Model Comparison (Strictly Leak-Free Held-Out CV):
   (a) Stationary Absolute Scalar Utility R(x) = beta^T phi(x) (IIA-compliant)
   (b) Within-Trace Temporal Drift R(x, t) = (beta_0 + tau_t beta_1)^T phi(x)
   (c) Contextual Montage-Relative Policy (IIA-breaking Parducci range-frequency
       & within-montage median-deviation visual oddball/pop-out salience)
   (d) History-Dependent Policy (causal similarity/novelty to prior chosen patches
       x_{0..t-1}, paired with an exact chronological step-permutation null test to
       separate genuine causal memory from stationary manifold clustering!)
   (e) Two-Stage Soft Elimination-by-Aspects (Tversky gate + linear utility).
"""

from __future__ import annotations

from collections import deque
from typing import Any, Dict, List, Optional, Sequence, Tuple
import numpy as np
from scipy.optimize import LinearConstraint, Bounds, milp, minimize
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components
from scipy.special import expit, logsumexp
from scipy.stats import binom, chi2, rankdata

from src.discovery.identifiability import (
    evaluate_choice_predictions,
    fit_conditional_logit,
    predict_proba,
    validate_choice_tensor,
)


# ---------------------------------------------------------------------------
# 1. Inter-Trace Policy Homogeneity vs. Heterogeneity (Cauchy-Schwarz & LRT)
# ---------------------------------------------------------------------------


def test_identical_candidate_set_agreement(
    y_a: np.ndarray,
    y_b: np.ndarray,
    K: int = 20,
    probs_null: Optional[np.ndarray] = None,
    n_mc: int = 10000,
    seed: int = 42,
) -> Dict[str, Any]:
    """
    Test H_0: traces a and b were generated independently from the SAME choice policy
    p_t on identical candidate sets C_1, ..., C_T.

    Mathematical bound (Cauchy-Schwarz):
        For any probability vector p_t in Delta^{K-1},
            sum_{j=1}^K p_{t,j}^2 >= (sum_j p_{t,j})^2 / K = 1 / K.
        Hence ANY shared policy p_t has expected collision rate E[agree] >= 1/K,
        and any non-uniform policy (average Herfindahl concentration H_bar > 1/K)
        requires an even higher expected collision rate H_bar!
    """
    ya = np.asarray(y_a, dtype=np.int64).reshape(-1)
    yb = np.asarray(y_b, dtype=np.int64).reshape(-1)
    if ya.shape != yb.shape:
        raise ValueError("y_a and y_b must have identical length.")
    T = int(ya.shape[0])
    n_agree = int(np.sum(ya == yb))
    obs_rate = float(n_agree / max(T, 1))
    uniform_floor = 1.0 / K

    # Exact conservative lower-tail p-value even against the MINIMUM-collision uniform policy (p = 1/K)
    pval_vs_uniform_lower = float(binom.cdf(n_agree, T, uniform_floor))

    result: Dict[str, Any] = {
        "n_steps": T,
        "n_candidates": K,
        "observed_agreements": n_agree,
        "observed_agreement_rate": obs_rate,
        "cauchy_schwarz_min_expected_rate": uniform_floor,
        "cauchy_schwarz_min_expected_count": T * uniform_floor,
        "exact_binom_lower_tail_p_vs_min_floor": pval_vs_uniform_lower,
    }

    if probs_null is not None:
        P = np.asarray(probs_null, dtype=np.float64)
        collision_probs = np.sum(P ** 2, axis=1)  # (T,)
        expected_rate_pooled = float(np.mean(collision_probs))
        rng = np.random.default_rng(seed)
        draws = rng.binomial(1, collision_probs[None, :], size=(n_mc, T))
        sim_counts = np.sum(draws, axis=1)
        pval_pooled_lower = float(np.mean(sim_counts <= n_agree))
        result["pooled_policy_herfindahl_expected_rate"] = expected_rate_pooled
        result["pooled_policy_expected_count"] = T * expected_rate_pooled
        result["mc_lower_tail_p_vs_pooled_policy"] = pval_pooled_lower

    return result


def test_cross_trace_reward_homogeneity(
    traces_Phi: Sequence[np.ndarray],
    traces_y: Sequence[np.ndarray],
    trace_names: Optional[Sequence[str]] = None,
    l2_reg: float = 1e-2,
    n_perm: int = 200,
    seed: int = 42,
) -> Dict[str, Any]:
    """
    Test H_0: beta^(1) == beta^(2) == ... == beta^(G) across G traces via:
    1. Penalized & unpenalized Likelihood-Ratio Test (Wilks chi-square + trace-label
       permutation p-value).
    2. Pairwise reward cosine similarity matrix and cross-trace transfer accuracy/log-loss.
    """
    G = len(traces_Phi)
    names = (
        list(trace_names)
        if trace_names is not None
        else [f"trace_{g}" for g in range(G)]
    )
    Phi_list = [validate_choice_tensor(P, y)[0] for P, y in zip(traces_Phi, traces_y)]
    y_list = [np.asarray(y, dtype=np.int64) for y in traces_y]
    D = Phi_list[0].shape[2]

    # Standardize pooled features globally (no label access!) so beta comparison is scale-consistent
    all_flat = np.concatenate([P.reshape(-1, D) for P in Phi_list], axis=0)
    mu = np.mean(all_flat, axis=0)
    sd = np.where(np.std(all_flat, axis=0) > 1e-12, np.std(all_flat, axis=0), 1.0)
    Phi_std = [(P - mu) / sd for P in Phi_list]

    # Pooled fit
    Phi_pool = np.concatenate(Phi_std, axis=0)
    y_pool = np.concatenate(y_list, axis=0)
    fit_pool = fit_conditional_logit(Phi_pool, y_pool, l2_reg=l2_reg)

    # Individual fits
    indiv_fits = [fit_conditional_logit(Phi_std[g], y_list[g], l2_reg=l2_reg) for g in range(G)]
    ll_sep = float(sum(f["log_likelihood"] for f in indiv_fits))
    ll_pool = float(fit_pool["log_likelihood"])
    lrt_stat = float(max(0.0, 2.0 * (ll_sep - ll_pool)))
    df_lrt = (G - 1) * D
    pval_asymp = float(1.0 - chi2.cdf(lrt_stat, df=max(df_lrt, 1)))

    # Non-parametric decision-to-trace permutation test for LRT statistic
    rng = np.random.default_rng(seed)
    sizes = [P.shape[0] for P in Phi_std]
    total_T = sum(sizes)
    perm_stats = np.empty(n_perm, dtype=np.float64)
    for b in range(n_perm):
        perm = rng.permutation(total_T)
        ll_b = 0.0
        offset = 0
        for sz in sizes:
            idx = perm[offset : offset + sz]
            fb = fit_conditional_logit(Phi_pool[idx], y_pool[idx], l2_reg=l2_reg)
            ll_b += fb["log_likelihood"]
            offset += sz
        perm_stats[b] = max(0.0, 2.0 * (ll_b - ll_pool))
    pval_perm = float((1 + np.sum(perm_stats >= lrt_stat - 1e-12)) / (n_perm + 1))

    # Pairwise cosine similarity and cross-trace transfer matrix
    betas = np.vstack([f["beta_hat"] for f in indiv_fits])  # (G, D)
    norms = np.maximum(np.linalg.norm(betas, axis=1, keepdims=True), 1e-12)
    cos_matrix = (betas / norms) @ (betas / norms).T

    transfer_top1 = np.zeros((G, G), dtype=np.float64)
    transfer_logloss = np.zeros((G, G), dtype=np.float64)
    for i in range(G):
        for j in range(G):
            pr_ij = predict_proba(Phi_std[j], indiv_fits[i]["beta_hat"])
            ev_ij = evaluate_choice_predictions(pr_ij, y_list[j])
            transfer_top1[i, j] = ev_ij["top1_accuracy"]
            transfer_logloss[i, j] = ev_ij["log_loss"]

    return {
        "trace_names": names,
        "n_traces": G,
        "n_features": D,
        "pooled_log_likelihood": ll_pool,
        "separate_log_likelihood": ll_sep,
        "lrt_statistic": lrt_stat,
        "lrt_df": df_lrt,
        "lrt_chisq_pvalue": pval_asymp,
        "lrt_permutation_pvalue": pval_perm,
        "lrt_perm_null_mean": float(np.mean(perm_stats)),
        "beta_cosine_matrix": cos_matrix.tolist(),
        "transfer_top1_matrix": transfer_top1.tolist(),
        "transfer_logloss_matrix": transfer_logloss.tolist(),
        "per_trace_betas": {names[g]: indiv_fits[g]["beta_hat"].tolist() for g in range(G)},
    }


# ---------------------------------------------------------------------------
# 2. Empirical Revealed-Preference Graph & Monte Carlo Luce-Noise Calibration
# ---------------------------------------------------------------------------


def assign_exact_patch_ids(patches_tensor: np.ndarray, decimals: int = 5) -> np.ndarray:
    """
    Assign deterministic integer equivalence IDs to 2D candidate patches based ONLY on
    exact (quantized to 10^-decimals) pixel equality. Never uses labels.
    patches_tensor: shape (T, K, H, W).
    Returns patch_ids of shape (T, K).
    """
    arr = np.asarray(patches_tensor, dtype=np.float32)
    T, K = arr.shape[:2]
    quant = np.round(arr.reshape(T * K, -1), decimals=decimals)
    lookup: Dict[bytes, int] = {}
    ids = np.empty(T * K, dtype=np.int64)
    for idx in range(T * K):
        key = quant[idx].tobytes()
        uid = lookup.get(key)
        if uid is None:
            uid = len(lookup)
            lookup[key] = uid
        ids[idx] = uid
    return ids.reshape(T, K)


def assign_spatial_cluster_ids(
    coords_rc: np.ndarray, grid_bin_px: int = 4
) -> np.ndarray:
    """
    Group patches whose top-left AFM registration coordinates (r, c) fall within the
    same spatial cell of size grid_bin_px x grid_bin_px (for testing near-identical
    overlapping physical regions; e.g. grid_bin_px=4 corresponds to >=67% bbox IoU on 20x20).
    """
    rc = np.asarray(coords_rc, dtype=np.int64)
    T, K, _ = rc.shape
    binned = rc // max(int(grid_bin_px), 1)
    lookup: Dict[Tuple[int, int], int] = {}
    ids = np.empty((T, K), dtype=np.int64)
    for t in range(T):
        for j in range(K):
            key = (int(binned[t, j, 0]), int(binned[t, j, 1]))
            uid = lookup.get(key)
            if uid is None:
                uid = len(lookup)
                lookup[key] = uid
            ids[t, j] = uid
    return ids


def _exact_minimum_feedback_arc_weight_on_scc(
    W_sub: np.ndarray, max_exact_nodes: int = 9
) -> Tuple[int, str]:
    """
    Compute minimum number of observed preference edges that must be removed to make
    strongly connected component adjacency matrix W_sub (V x V counts) strictly acyclic
    (exact Houtman-Maks / Slater feedback arc set problem).
    Uses exact MILP topological ordering formulation when V <= max_exact_nodes,
    and greedy multi-start ordering heuristic when V > max_exact_nodes.
    """
    V = W_sub.shape[0]
    if V <= 1:
        return 0, "trivial"

    if V <= max_exact_nodes:
        # Exact linear ordering MILP: binary x_{i,j} in {0, 1} for i < j (1 if i precedes j)
        # Triangle transitivity: 0 <= x_{i,j} + x_{j,k} - x_{i,k} <= 1 for all i < j < k.
        pair_map: Dict[Tuple[int, int], int] = {}
        c_vec: List[float] = []
        idx = 0
        const_backward = 0
        for i in range(V):
            for j in range(i + 1, V):
                pair_map[(i, j)] = idx
                # If x_{i,j} = 1 (i precedes j), violating arcs are j -> i (weight W_sub[j, i]).
                # If x_{i,j} = 0 (j precedes i), violating arcs are i -> j (weight W_sub[i, j]).
                # Cost = W[i,j]*(1 - x_{i,j}) + W[j,i]*x_{i,j} = W[i,j] + (W[j,i] - W[i,j])*x_{i,j}
                const_backward += int(W_sub[i, j])
                c_vec.append(float(W_sub[j, i] - W_sub[i, j]))
                idx += 1

        n_vars = idx
        rows_r: List[int] = []
        rows_c: List[int] = []
        rows_v: List[float] = []
        row_count = 0
        for i in range(V):
            for j in range(i + 1, V):
                for k in range(j + 1, V):
                    rows_r.extend([row_count, row_count, row_count])
                    rows_c.extend([pair_map[(i, j)], pair_map[(j, k)], pair_map[(i, k)]])
                    rows_v.extend([1.0, 1.0, -1.0])
                    row_count += 1

        if row_count > 0:
            A_mat = csr_matrix((rows_v, (rows_r, rows_c)), shape=(row_count, n_vars))
            constraints = LinearConstraint(A_mat, np.zeros(row_count), np.ones(row_count))
            res = milp(
                c=np.array(c_vec, dtype=np.float64),
                integrality=np.ones(n_vars),
                bounds=Bounds(np.zeros(n_vars), np.ones(n_vars)),
                constraints=constraints,
            )
        else:
            res = milp(
                c=np.array(c_vec, dtype=np.float64),
                integrality=np.ones(n_vars),
                bounds=Bounds(np.zeros(n_vars), np.ones(n_vars)),
            )
        if res.success and res.x is not None:
            min_viol = int(round(const_backward + float(np.dot(c_vec, res.x))))
            return max(0, min_viol), "exact_milp"

    # Greedy net-outdegree ordering heuristic + local adjacent-swap refinement
    order = list(np.argsort((W_sub.sum(axis=1) - W_sub.sum(axis=0)))[::-1])
    improved = True
    while improved:
        improved = False
        for p in range(V - 1):
            u, v = order[p], order[p + 1]
            if W_sub[v, u] > W_sub[u, v]:
                order[p], order[p + 1] = v, u
                improved = True
    rank = np.empty(V, dtype=np.int64)
    for pos, node in enumerate(order):
        rank[node] = pos
    viol = 0
    for i in range(V):
        for j in range(V):
            if i != j and rank[i] > rank[j]:
                viol += int(W_sub[i, j])
    return viol, "greedy_local_search"


def analyze_revealed_preference_graph(
    patch_ids: np.ndarray,
    y: np.ndarray,
    find_cycle_witness: bool = True,
    max_exact_nodes: int = 9,
) -> Dict[str, Any]:
    """
    Build the empirical revealed-preference graph strictly from observed decisions:
    At step t, chosen node u = patch_ids[t, y[t]] is revealed strictly preferred over
    every distinct alternative node v = patch_ids[t, k] (k != y[t], v != u) present in C_t.

    Computes:
    - Number of recurring nodes and repeated pairwise co-occurrences (W_{uv} + W_{vu} >= 2)
    - Direct pairwise reversal (WARP / 2-cycle) count & repeated-pair consistency rate
    - Transitive SARP cycle detection via Strongly Connected Components (SCCs)
    - Shortest directed preference cycle witness (length >= 2 or >= 3)
    - Exact Houtman-Maks acyclic edge rationalizability index in [0, 1]
    """
    pids = np.asarray(patch_ids, dtype=np.int64)
    y_arr = np.asarray(y, dtype=np.int64)
    T, K = pids.shape

    edge_counts: Dict[Tuple[int, int], int] = {}
    node_appearances: Dict[int, int] = {}
    total_obs_edges = 0

    for t in range(T):
        for j in range(K):
            nid = int(pids[t, j])
            node_appearances[nid] = node_appearances.get(nid, 0) + 1
        u = int(pids[t, int(y_arr[t])])
        for k in range(K):
            if k == int(y_arr[t]):
                continue
            v = int(pids[t, k])
            if u == v:
                continue
            edge_counts[(u, v)] = edge_counts.get((u, v), 0) + 1
            total_obs_edges += 1

    active_nodes = sorted(node_appearances.keys())
    n_unique_nodes = len(active_nodes)
    n_recurring_nodes = sum(1 for c in node_appearances.values() if c >= 2)
    node_to_idx = {nid: idx for idx, nid in enumerate(active_nodes)}

    # Pairwise co-occurrence and WARP 2-cycle analysis
    seen_unordered = set()
    n_repeated_pairs = 0
    n_warp_2cycles = 0
    repeated_obs_total = 0
    repeated_obs_majority = 0

    rows_sp: List[int] = []
    cols_sp: List[int] = []
    vals_sp: List[int] = []

    for (u, v), w_uv in edge_counts.items():
        rows_sp.append(node_to_idx[u])
        cols_sp.append(node_to_idx[v])
        vals_sp.append(w_uv)

        pair = (min(u, v), max(u, v))
        if pair in seen_unordered:
            continue
        seen_unordered.add(pair)
        w_ab = edge_counts.get(pair, 0)
        w_ba = edge_counts.get((pair[1], pair[0]), 0)
        tot = w_ab + w_ba
        if tot >= 2:
            n_repeated_pairs += 1
            repeated_obs_total += tot
            repeated_obs_majority += max(w_ab, w_ba)
            if w_ab > 0 and w_ba > 0:
                n_warp_2cycles += 1

    pairwise_consistency = (
        float(repeated_obs_majority / repeated_obs_total)
        if repeated_obs_total > 0
        else 1.0
    )

    adj = csr_matrix(
        (vals_sp, (rows_sp, cols_sp)), shape=(n_unique_nodes, n_unique_nodes)
    )
    n_scc, scc_labels = connected_components(adj, directed=True, connection="strong")
    scc_sizes = np.bincount(scc_labels, minlength=n_scc)
    nontrivial_sccs = np.flatnonzero(scc_sizes >= 2)
    n_nodes_in_cycles = int(np.sum(scc_sizes[nontrivial_sccs]))

    # Compute minimum feedback arc weight (exact Houtman-Maks acyclic rationalizability)
    total_feedback_violations = 0
    solver_modes: List[str] = []
    shortest_cycle_3plus: Optional[List[int]] = None

    for scc_id in nontrivial_sccs:
        members = np.flatnonzero(scc_labels == scc_id)
        W_sub = adj[members][:, members].toarray()
        viol_sub, mode_sub = _exact_minimum_feedback_arc_weight_on_scc(
            W_sub, max_exact_nodes=max_exact_nodes
        )
        total_feedback_violations += viol_sub
        solver_modes.append(mode_sub)

        if not find_cycle_witness:
            continue

        # Also search for a genuine transitive cycle of length >= 3 (excluding direct 2-cycles if possible)
        V_sub = len(members)
        for src in range(min(V_sub, 25)):
            # BFS avoiding direct return edge v -> src of length 2 to check pure >=3 cycles
            parent = {src: -1}
            depth = {src: 0}
            q = deque([src])
            while q:
                cur = q.popleft()
                for nxt in np.flatnonzero(W_sub[cur] > 0):
                    nxt_i = int(nxt)
                    if nxt_i == src and depth[cur] >= 2:
                        # Reconstruct >=3 cycle
                        cyc = [int(active_nodes[int(members[src])])]
                        ptr = cur
                        rev = []
                        while ptr != src:
                            rev.append(int(active_nodes[int(members[ptr])]))
                            ptr = parent[ptr]
                        cyc.extend(rev[::-1])
                        cyc.append(int(active_nodes[int(members[src])]))
                        if shortest_cycle_3plus is None or len(cyc) < len(shortest_cycle_3plus):
                            shortest_cycle_3plus = cyc
                        break
                    if nxt_i not in parent:
                        parent[nxt_i] = cur
                        depth[nxt_i] = depth[cur] + 1
                        if shortest_cycle_3plus is None or depth[nxt_i] < len(shortest_cycle_3plus):
                            q.append(nxt_i)

    houtman_maks_efficiency = (
        float(1.0 - total_feedback_violations / total_obs_edges)
        if total_obs_edges > 0
        else 1.0
    )

    return {
        "n_decisions": T,
        "n_total_appearances": T * K,
        "n_unique_nodes": n_unique_nodes,
        "n_recurring_nodes": n_recurring_nodes,
        "patch_recurrence_rate": float(1.0 - n_unique_nodes / max(T * K, 1)),
        "n_observed_preference_edges": total_obs_edges,
        "n_distinct_directed_edges": len(edge_counts),
        "n_repeated_pairs": n_repeated_pairs,
        "n_warp_2cycles": n_warp_2cycles,
        "repeated_pair_consistency": pairwise_consistency,
        "sarp_acyclic": bool(len(nontrivial_sccs) == 0),
        "n_nontrivial_sccs": int(len(nontrivial_sccs)),
        "n_nodes_in_cycles": n_nodes_in_cycles,
        "has_strict_3plus_cycle": bool(shortest_cycle_3plus is not None),
        "shortest_3plus_cycle": shortest_cycle_3plus,
        "min_feedback_arc_violations": int(total_feedback_violations),
        "houtman_maks_acyclic_efficiency": houtman_maks_efficiency,
        "feedback_arc_solver": ",".join(sorted(set(solver_modes))) if solver_modes else "acyclic",
    }


def calibrate_cycles_against_luce_null(
    probs_stationary: np.ndarray,
    patch_ids: np.ndarray,
    y_obs: np.ndarray,
    n_mc: int = 300,
    seed: int = 42,
) -> Dict[str, Any]:
    """
    Calibrate observed revealed-preference reversals/cycles against a stationary rational
    Plackett-Luce softmax null distribution p_t = probs_stationary[t] on the EXACT same
    candidate-set sequence and patch_ids.

    Prevents finite-temperature softmax stochasticity from being misdiagnosed as
    cyclic irrationality!
    """
    obs_graph = analyze_revealed_preference_graph(
        patch_ids, y_obs, find_cycle_witness=True, max_exact_nodes=0
    )
    obs_exact_check = analyze_revealed_preference_graph(
        patch_ids, y_obs, find_cycle_witness=True, max_exact_nodes=9
    )
    P = np.asarray(probs_stationary, dtype=np.float64)
    T, K = P.shape
    rng = np.random.default_rng(seed)

    mc_2cycles = np.empty(n_mc, dtype=np.float64)
    mc_cycle_nodes = np.empty(n_mc, dtype=np.float64)
    mc_violations = np.empty(n_mc, dtype=np.float64)

    # Vectorized categorical sampling across steps (identical fast solver on obs & MC!)
    cdf = np.cumsum(P, axis=1)
    cdf[:, -1] = 1.0
    for m in range(n_mc):
        u = rng.random(T)[:, None]
        y_sim = np.argmax(u <= cdf, axis=1)
        g_sim = analyze_revealed_preference_graph(
            patch_ids, y_sim, find_cycle_witness=False, max_exact_nodes=0
        )
        mc_2cycles[m] = g_sim["n_warp_2cycles"]
        mc_cycle_nodes[m] = g_sim["n_nodes_in_cycles"]
        mc_violations[m] = g_sim["min_feedback_arc_violations"]

    obs_viol = obs_graph["min_feedback_arc_violations"]
    obs_2c = obs_graph["n_warp_2cycles"]
    obs_cn = obs_graph["n_nodes_in_cycles"]

    p_excess_viol = float((1 + np.sum(mc_violations >= obs_viol)) / (n_mc + 1))
    p_excess_2c = float((1 + np.sum(mc_2cycles >= obs_2c)) / (n_mc + 1))
    p_excess_cn = float((1 + np.sum(mc_cycle_nodes >= obs_cn)) / (n_mc + 1))

    return {
        "observed": obs_exact_check,
        "observed_fast_stat_for_mc": obs_graph["min_feedback_arc_violations"],
        "luce_null_n_mc": n_mc,
        "luce_null_mean_2cycles": float(np.mean(mc_2cycles)),
        "luce_null_std_2cycles": float(np.std(mc_2cycles)),
        "luce_null_mean_cycle_nodes": float(np.mean(mc_cycle_nodes)),
        "luce_null_mean_feedback_violations": float(np.mean(mc_violations)),
        "luce_null_std_feedback_violations": float(np.std(mc_violations)),
        "p_value_excess_feedback_violations": p_excess_viol,
        "p_value_excess_2cycles": p_excess_2c,
        "p_value_excess_cycle_nodes": p_excess_cn,
        "consistent_with_stationary_luce_noise": bool(p_excess_viol >= 0.05),
    }


# ---------------------------------------------------------------------------
# 3. Competing Decision-Law Feature Builders & Strictly Leak-Free CV Evaluation
# ---------------------------------------------------------------------------


def compute_contextual_montage_features(Phi_abs: np.ndarray) -> np.ndarray:
    """
    Construct IIA-breaking candidate-set-relative features strictly from within each
    20-patch candidate set C_t (zero access to labels y!):
      1. Parducci range-frequency value in [0, 1]:
             0.5 * (phi - min_t)/(max_t - min_t + eps) + 0.5 * rank_t/(K - 1)
      2. Within-montage visual oddball / pop-out outlier salience:
             |phi_{t,j} - median_k(phi_{t,k})| / (MAD_k(phi_{t,k}) + eps)
    Notice neither transformation is a linear shift of phi_{t,j}: both depend nonlinearly
    on the empirical distribution of the 19 rival alternatives in C_t, violating Luce IIA!
    Returns tensor of shape (T, K, 2 * D).
    """
    Phi = np.asarray(Phi_abs, dtype=np.float64)
    T, K, D = Phi.shape

    f_min = np.min(Phi, axis=1, keepdims=True)
    f_max = np.max(Phi, axis=1, keepdims=True)
    rng_val = (Phi - f_min) / np.maximum(f_max - f_min, 1e-12)

    # Tie-averaged rank within each set along axis=1 (100% permutation-equivariant under ties!)
    ranks = (rankdata(Phi, method="average", axis=1) - 1.0) / max(K - 1, 1)
    parducci = 0.5 * rng_val + 0.5 * ranks

    med = np.median(Phi, axis=1, keepdims=True)
    abs_dev = np.abs(Phi - med)
    mad = np.median(abs_dev, axis=1, keepdims=True)
    fallback_scale = np.maximum(np.std(Phi, axis=1, keepdims=True), 1e-9)
    scale = np.where(mad > 1e-9, 1.4826 * mad, fallback_scale)
    oddball = np.clip(abs_dev / scale, 0.0, 10.0)

    return np.concatenate([parducci, oddball], axis=2)


def compute_causal_history_features(
    Phi_std: np.ndarray,
    y_seq: np.ndarray,
    patches_raw: Optional[np.ndarray] = None,
) -> np.ndarray:
    """
    Compute strictly causal sequential history descriptors at decision step t using ONLY
    past selected items {y_0, ..., y_{t-1}} from steps s < t within the same trace!
    At step t == 0, history descriptors are 0 (no prior selections exist).

    WARNING ON EVALUATION:
    Must ONLY be computed along an actual chronological sequence where y_{0..t-1} occurred
    strictly prior to step t. Never leaks y_t or any future y_{s > t}.

    Descriptors (4 dimensions):
      0: Feature-space L2 distance to nearest previously chosen patch min_{s < t} ||phi_{t,j} - phi_{s, y_s}||
      1: Feature-space L2 distance to running centroid of prior chosen patches ||phi_{t,j} - mean_{s < t} phi_{s, y_s}||
      2: Feature-space cosine similarity to most immediately preceding choice phi_{t-1, y_{t-1}}
      3: Raw patch-pixel L2 distance to nearest previously chosen patch (if patches_raw provided, else feature L1 dist)
    """
    Phi = np.asarray(Phi_std, dtype=np.float64)
    y = np.asarray(y_seq, dtype=np.int64)
    T, K, D = Phi.shape
    H_feat = np.zeros((T, K, 4), dtype=np.float64)

    chosen_phis = Phi[np.arange(T), y, :]  # (T, D)
    flat_patches = (
        np.asarray(patches_raw, dtype=np.float64).reshape(T, K, -1)
        if patches_raw is not None
        else None
    )
    chosen_patches = (
        flat_patches[np.arange(T), y, :] if flat_patches is not None else None
    )

    for t in range(1, T):
        past_phi = chosen_phis[:t]  # strictly s < t!
        cur_phi = Phi[t]  # (K, D)

        diffs = cur_phi[:, None, :] - past_phi[None, :, :]  # (K, t, D)
        dists = np.linalg.norm(diffs, axis=2)  # (K, t)
        H_feat[t, :, 0] = np.min(dists, axis=1) / np.sqrt(max(D, 1))

        centroid = np.mean(past_phi, axis=0)
        H_feat[t, :, 1] = np.linalg.norm(cur_phi - centroid[None, :], axis=1) / np.sqrt(max(D, 1))

        prev_one = chosen_phis[t - 1]
        num = cur_phi @ prev_one
        den = np.maximum(np.linalg.norm(cur_phi, axis=1) * np.linalg.norm(prev_one), 1e-12)
        H_feat[t, :, 2] = num / den

        if flat_patches is not None and chosen_patches is not None:
            p_diffs = flat_patches[t][:, None, :] - chosen_patches[:t][None, :, :]
            p_dists = np.linalg.norm(p_diffs, axis=2) / np.sqrt(flat_patches.shape[2])
            H_feat[t, :, 3] = np.min(p_dists, axis=1)
        else:
            H_feat[t, :, 3] = np.min(np.mean(np.abs(diffs), axis=2), axis=1)

    return H_feat


def fit_two_stage_elimination_logit(
    Phi_train: np.ndarray,
    y_train: np.ndarray,
    gate_col: int = 0,
    l2_reg: float = 1e-2,
) -> Dict[str, Any]:
    """
    Two-stage soft Elimination-by-Aspects (Tversky 1972) conditional choice policy:
    Stage 1 applies a candidate-set quantile threshold gate on primary saliency aspect
    `gate_col` (penalizing candidates below the set median by penalty * sigmoid(-slope*(z_within))),
    followed by Stage 2 linear utility beta^T phi(x_{t,j}).
    Parameters theta = [beta (D), log_penalty, raw_ threshold] optimized jointly via L-BFGS-B
    strictly on (Phi_train, y_train).
    """
    Phi, y = validate_choice_tensor(Phi_train, y_train)
    assert y is not None
    T, K, D = Phi.shape

    g_vals = Phi[:, :, gate_col]
    g_med = np.median(g_vals, axis=1, keepdims=True)
    g_sd = np.maximum(np.std(g_vals, axis=1, keepdims=True), 1e-6)
    g_rel = (g_vals - g_med) / g_sd  # strictly within-set relative gate score

    base_fit = fit_conditional_logit(Phi, y, l2_reg=l2_reg)
    theta0 = np.concatenate([base_fit["beta_hat"], np.array([0.0, 0.0])])

    def obj(theta: np.ndarray) -> Tuple[float, np.ndarray]:
        beta = theta[:D]
        pen = np.exp(np.clip(theta[D], -6.0, 3.0))
        thresh = theta[D + 1]
        # Fail probability for candidates below threshold
        arg = np.clip(-3.0 * (g_rel - thresh), -30.0, 30.0)
        fail_gate = expit(arg)  # in (0, 1)
        u = np.einsum("tkd,d->tk", Phi, beta) - pen * fail_gate
        log_Z = logsumexp(u, axis=1)
        nll = float(
            -np.sum(u[np.arange(T), y] - log_Z)
            + 0.5 * l2_reg * (np.dot(beta, beta) + theta[D] ** 2 + theta[D + 1] ** 2)
        )

        probs = np.exp(u - log_Z[:, None])
        diff_ind = np.zeros((T, K), dtype=np.float64)
        diff_ind[np.arange(T), y] = 1.0
        w = probs - diff_ind  # d(nll)/du_{t,k}

        grad_beta = np.einsum("tk,tkd->d", w, Phi) + l2_reg * beta
        # d u / d theta[D] = -pen * fail_gate
        grad_log_pen = float(np.sum(w * (-pen * fail_gate)) + l2_reg * theta[D])
        # d fail_gate / d thresh = 3.0 * fail_gate * (1 - fail_gate)
        d_fail_d_th = 3.0 * fail_gate * (1.0 - fail_gate)
        grad_th = float(np.sum(w * (-pen * d_fail_d_th)) + l2_reg * theta[D + 1])
        return nll, np.concatenate([grad_beta, [grad_log_pen, grad_th]])

    res = minimize(obj, theta0, jac=True, method="L-BFGS-B", options={"maxiter": 500})
    return {
        "beta": res.x[:D],
        "gate_penalty": float(np.exp(np.clip(res.x[D], -6.0, 3.0))),
        "gate_threshold": float(res.x[D + 1]),
        "gate_col": gate_col,
    }


def predict_two_stage_elimination(
    Phi_eval: np.ndarray, model: Dict[str, Any]
) -> np.ndarray:
    """Predict choice probabilities for Two-Stage Elimination policy (zero label access)."""
    Phi, _ = validate_choice_tensor(Phi_eval, None)
    g_vals = Phi[:, :, int(model["gate_col"])]
    g_med = np.median(g_vals, axis=1, keepdims=True)
    g_sd = np.maximum(np.std(g_vals, axis=1, keepdims=True), 1e-6)
    g_rel = (g_vals - g_med) / g_sd
    fail_gate = expit(np.clip(-3.0 * (g_rel - model["gate_threshold"]), -30.0, 30.0))
    u = np.einsum("tkd,d->tk", Phi, model["beta"]) - model["gate_penalty"] * fail_gate
    log_Z = logsumexp(u, axis=1, keepdims=True)
    return np.exp(u - log_Z)


def _fit_with_inner_l2_tuning(
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    reg_grid: Sequence[float] = (0.05, 0.5, 5.0),
) -> Dict[str, Any]:
    """
    Select L2 regularization strictly inside the training fold via 3-block chronological
    inner validation (with warm starts across grid values), then refit to high precision
    on full (X_tr, y_tr). Zero test-fold contamination!
    """
    T, _, D = X_tr.shape
    if T < 12:
        return fit_conditional_logit(X_tr, y_tr, l2_reg=0.5)

    n_blocks = 3
    block_ids = np.arange(T) * n_blocks // T
    best_reg = float(reg_grid[0])
    best_ll = -np.inf
    warms = [np.zeros(D, dtype=np.float64) for _ in range(n_blocks)]

    for reg in sorted(reg_grid, reverse=True):
        val_ll = 0.0
        for b in range(n_blocks):
            va_mask = block_ids == b
            tr_mask = ~va_mask
            if np.sum(tr_mask) < 4 or np.sum(va_mask) < 1:
                continue
            fit_b = fit_conditional_logit(
                X_tr[tr_mask], y_tr[tr_mask], l2_reg=reg, beta_init=warms[b]
            )
            warms[b] = fit_b["beta_hat"]
            pr_va = predict_proba(X_tr[va_mask], fit_b["beta_hat"])
            chosen_p = np.clip(pr_va[np.arange(np.sum(va_mask)), y_tr[va_mask]], 1e-15, 1.0)
            val_ll += float(np.sum(np.log(chosen_p)))
        if val_ll > best_ll:
            best_ll = val_ll
            best_reg = float(reg)

    return fit_conditional_logit(X_tr, y_tr, l2_reg=best_reg)


def compare_decision_laws_within_trace(
    Phi_abs: np.ndarray,
    y: np.ndarray,
    patches_raw: Optional[np.ndarray] = None,
    group_ids: Optional[np.ndarray] = None,
    n_folds: int = 5,
    n_history_shuffles: int = 100,
    seed: int = 42,
) -> Dict[str, Any]:
    """
    Rigorously evaluate the 5 competing decision laws on a single trace using:
      1. Blocked / spatially-grouped K-fold CV (all standardization & L2 tuning strictly
         inside each training fold!).
      2. Chronological forward split (train 0..69 -> test 70..99) specifically required
         for causal temporal drift and causal sequential history testing.
      3. Exact Chronological Step-Order Permutation Test for History Dependence:
         Compares held-out log-likelihood gain of history features under the TRUE
         chronological sequence against `n_history_shuffles` random step-order permutations
         {(C_{pi(t)}, y_{pi(t)})} to ensure stationary preference clustering is NEVER
         misdiagnosed as causal agent memory!
    """
    Phi, y_arr = validate_choice_tensor(Phi_abs, y)
    assert y_arr is not None
    T, K, D = Phi.shape

    # Precompute IIA-breaking within-set contextual features (depends ONLY on C_t, zero leakage!)
    Phi_ctx_only = compute_contextual_montage_features(Phi)  # (T, K, 2D)

    # Construct fold assignments (grouped if group_ids provided, else contiguous blocks)
    if group_ids is not None:
        g_arr = np.asarray(group_ids)
        uniq_g = np.unique(g_arr)
        g_to_fold = {g: idx % n_folds for idx, g in enumerate(uniq_g)}
        folds = np.array([g_to_fold[g] for g in g_arr], dtype=np.int64)
    else:
        folds = (np.arange(T) * n_folds // T).astype(np.int64)

    # Normalized temporal progress tau_t in [-0.5, 0.5]
    tau = (np.arange(T, dtype=np.float64) / max(T - 1, 1)) - 0.5

    oof_probs: Dict[str, np.ndarray] = {
        "law_a_stationary_linear": np.zeros((T, K), dtype=np.float64),
        "law_b_temporal_drift": np.zeros((T, K), dtype=np.float64),
        "law_c_contextual_only": np.zeros((T, K), dtype=np.float64),
        "law_c_hybrid_abs_plus_context": np.zeros((T, K), dtype=np.float64),
        "law_d_history_augmented": np.zeros((T, K), dtype=np.float64),
        "law_e_two_stage_elimination": np.zeros((T, K), dtype=np.float64),
    }

    # Global causal history computed from standardized features per fold (strictly s < t)
    for f_id in range(n_folds):
        te_mask = folds == f_id
        tr_mask = ~te_mask
        if np.sum(te_mask) == 0 or np.sum(tr_mask) < 5:
            continue

        # Fit feature scaler STRICTLY on training fold
        tr_flat = Phi[tr_mask].reshape(-1, D)
        mu_tr = np.mean(tr_flat, axis=0)
        sd_tr = np.where(np.std(tr_flat, axis=0) > 1e-12, np.std(tr_flat, axis=0), 1.0)
        Phi_std_all = (Phi - mu_tr) / sd_tr

        # Law A: Stationary Linear
        fit_a = _fit_with_inner_l2_tuning(Phi_std_all[tr_mask], y_arr[tr_mask])
        oof_probs["law_a_stationary_linear"][te_mask] = predict_proba(
            Phi_std_all[te_mask], fit_a["beta_hat"]
        )

        # Law B: Within-trace Temporal Drift [Phi_std, tau_t * Phi_std]
        Phi_drift = np.concatenate(
            [Phi_std_all, Phi_std_all * tau[:, None, None]], axis=2
        )
        fit_b = _fit_with_inner_l2_tuning(
            Phi_drift[tr_mask], y_arr[tr_mask], reg_grid=(0.1, 1.0, 10.0)
        )
        oof_probs["law_b_temporal_drift"][te_mask] = predict_proba(
            Phi_drift[te_mask], fit_b["beta_hat"]
        )

        # Law C: Contextual Montage-Relative (standardize contextual features on train fold)
        ctx_flat_tr = Phi_ctx_only[tr_mask].reshape(-1, Phi_ctx_only.shape[2])
        mu_ctx = np.mean(ctx_flat_tr, axis=0)
        sd_ctx = np.where(
            np.std(ctx_flat_tr, axis=0) > 1e-12, np.std(ctx_flat_tr, axis=0), 1.0
        )
        Ctx_std = (Phi_ctx_only - mu_ctx) / sd_ctx

        fit_c_only = _fit_with_inner_l2_tuning(Ctx_std[tr_mask], y_arr[tr_mask])
        oof_probs["law_c_contextual_only"][te_mask] = predict_proba(
            Ctx_std[te_mask], fit_c_only["beta_hat"]
        )

        Phi_hyb = np.concatenate([Phi_std_all, Ctx_std], axis=2)
        fit_c_hyb = _fit_with_inner_l2_tuning(
            Phi_hyb[tr_mask], y_arr[tr_mask], reg_grid=(0.1, 1.0, 10.0)
        )
        oof_probs["law_c_hybrid_abs_plus_context"][te_mask] = predict_proba(
            Phi_hyb[te_mask], fit_c_hyb["beta_hat"]
        )

        # Law D: Causal Sequential History (using training-standardized features, strictly s < t!)
        H_all = compute_causal_history_features(Phi_std_all, y_arr, patches_raw)
        h_tr_flat = H_all[tr_mask].reshape(-1, H_all.shape[2])
        mu_h = np.mean(h_tr_flat, axis=0)
        sd_h = np.where(np.std(h_tr_flat, axis=0) > 1e-12, np.std(h_tr_flat, axis=0), 1.0)
        H_std = (H_all - mu_h) / sd_h
        Phi_hist = np.concatenate([Phi_std_all, H_std], axis=2)
        fit_d = _fit_with_inner_l2_tuning(
            Phi_hist[tr_mask], y_arr[tr_mask], reg_grid=(0.1, 1.0, 10.0)
        )
        oof_probs["law_d_history_augmented"][te_mask] = predict_proba(
            Phi_hist[te_mask], fit_d["beta_hat"]
        )

        # Law E: Two-Stage Soft Elimination-by-Aspects (gate on most predictive train feature)
        gate_col = int(np.argmax(np.abs(fit_a["beta_hat"])))
        Phi_signed = Phi_std_all.copy()
        if fit_a["beta_hat"][gate_col] < 0:
            Phi_signed[:, :, gate_col] *= -1.0
        ebm = fit_two_stage_elimination_logit(
            Phi_signed[tr_mask], y_arr[tr_mask], gate_col=gate_col, l2_reg=fit_a["l2_reg"]
        )
        oof_probs["law_e_two_stage_elimination"][te_mask] = predict_two_stage_elimination(
            Phi_signed[te_mask], ebm
        )

    cv_summary = {
        name: evaluate_choice_predictions(pr, y_arr)
        for name, pr in oof_probs.items()
    }

    # Exact Chronological Permutation Test for True vs. Induced History Dependence
    # Evaluate on strict forward split (first 70% train -> last 30% test).
    # Precompute cross-step candidate-to-chosen distance matrices ONCE for O(1) permutation slicing!
    split_t = int(round(0.7 * T))
    tr_fl0 = Phi[:split_t].reshape(-1, D)
    mu_g = np.mean(tr_fl0, axis=0)
    sd_g = np.where(np.std(tr_fl0, axis=0) > 1e-12, np.std(tr_fl0, axis=0), 1.0)
    Phi_g = (Phi - mu_g) / sd_g
    chosen_g = Phi_g[np.arange(T), y_arr, :]  # (T, D)

    # dist_feat_mat[t, k, s] = ||Phi_g[t, k] - chosen_g[s]||_2 / sqrt(D)
    dist_feat_mat = (
        np.linalg.norm(Phi_g[:, :, None, :] - chosen_g[None, None, :, :], axis=3)
        / np.sqrt(max(D, 1))
    )
    norm_cand = np.maximum(np.linalg.norm(Phi_g, axis=2), 1e-12)  # (T, K)
    norm_chos = np.maximum(np.linalg.norm(chosen_g, axis=1), 1e-12)  # (T,)
    cos_feat_mat = np.einsum("tkd,sd->tks", Phi_g, chosen_g) / (
        norm_cand[:, :, None] * norm_chos[None, None, :]
    )
    if patches_raw is not None:
        fp = np.asarray(patches_raw, dtype=np.float64).reshape(T, K, -1)
        cp = fp[np.arange(T), y_arr, :]
        # Compute squared L2 via (a-b)^2 = ||a||^2 + ||b||^2 - 2 a.b for instant BLAS speed!
        na2 = np.sum(fp ** 2, axis=2)[:, :, None]
        nb2 = np.sum(cp ** 2, axis=1)[None, None, :]
        ab = np.einsum("tkp,sp->tks", fp, cp)
        dist_pix_mat = np.sqrt(np.maximum(na2 + nb2 - 2.0 * ab, 0.0) / fp.shape[2])
    else:
        dist_pix_mat = dist_feat_mat

    base_chron = _fit_with_inner_l2_tuning(Phi_g[:split_t], y_arr[:split_t])
    fixed_reg = float(max(base_chron["l2_reg"], 0.1))

    def forward_history_delta_ll(order_perm: np.ndarray) -> float:
        P_s = Phi_g[order_perm]
        y_ord = y_arr[order_perm]
        chosen_ord = chosen_g[order_perm]

        base = fit_conditional_logit(P_s[:split_t], y_ord[:split_t], l2_reg=fixed_reg)
        pr_base = predict_proba(P_s[split_t:], base["beta_hat"])
        ll_base = float(
            np.mean(
                np.log(np.clip(pr_base[np.arange(T - split_t), y_ord[split_t:]], 1e-15, 1.0))
            )
        )

        # Fast causal history features for this ordering (strictly s < t in permuted order)
        df_p = dist_feat_mat[order_perm][:, :, order_perm]  # (T, K, T)
        cf_p = cos_feat_mat[order_perm][:, :, order_perm]
        dp_p = dist_pix_mat[order_perm][:, :, order_perm]

        H_ord = np.zeros((T, K, 4), dtype=np.float64)
        csum = np.cumsum(chosen_ord, axis=0)
        for t_i in range(1, T):
            H_ord[t_i, :, 0] = np.min(df_p[t_i, :, :t_i], axis=1)
            cent = csum[t_i - 1] / float(t_i)
            H_ord[t_i, :, 1] = np.linalg.norm(P_s[t_i] - cent[None, :], axis=1) / np.sqrt(max(D, 1))
            H_ord[t_i, :, 2] = cf_p[t_i, :, t_i - 1]
            H_ord[t_i, :, 3] = np.min(dp_p[t_i, :, :t_i], axis=1)

        h_fl = H_ord[:split_t].reshape(-1, 4)
        muh = np.mean(h_fl, axis=0)
        sdh = np.where(np.std(h_fl, axis=0) > 1e-12, np.std(h_fl, axis=0), 1.0)
        Ph_s = np.concatenate([P_s, (H_ord - muh) / sdh], axis=2)
        fit_h = fit_conditional_logit(Ph_s[:split_t], y_ord[:split_t], l2_reg=fixed_reg)
        pr_h = predict_proba(Ph_s[split_t:], fit_h["beta_hat"])
        ll_h = float(
            np.mean(
                np.log(np.clip(pr_h[np.arange(T - split_t), y_ord[split_t:]], 1e-15, 1.0))
            )
        )
        return ll_h - ll_base

    chron_gain = forward_history_delta_ll(np.arange(T))
    rng = np.random.default_rng(seed)
    shuf_gains = np.array(
        [forward_history_delta_ll(rng.permutation(T)) for _ in range(n_history_shuffles)],
        dtype=np.float64,
    )
    pval_true_history = float(
        (1 + np.sum(shuf_gains >= chron_gain - 1e-12)) / (n_history_shuffles + 1)
    )

    best_law = min(cv_summary.keys(), key=lambda k: cv_summary[k]["log_loss"])

    return {
        "n_decisions": T,
        "n_folds": n_folds,
        "best_heldout_law_by_logloss": best_law,
        "cv_metrics": cv_summary,
        "context_vs_stationary_logloss_delta": float(
            cv_summary["law_c_hybrid_abs_plus_context"]["log_loss"]
            - cv_summary["law_a_stationary_linear"]["log_loss"]
        ),
        "drift_vs_stationary_logloss_delta": float(
            cv_summary["law_b_temporal_drift"]["log_loss"]
            - cv_summary["law_a_stationary_linear"]["log_loss"]
        ),
        "true_chronological_history_test": {
            "chronological_heldout_ll_gain": chron_gain,
            "shuffled_null_mean_ll_gain": float(np.mean(shuf_gains)),
            "shuffled_null_std_ll_gain": float(np.std(shuf_gains)),
            "chronological_vs_shuffled_pvalue": pval_true_history,
            "genuine_causal_history_detected": bool(
                chron_gain > 0.01 and pval_true_history < 0.05
            ),
        },
    }


def evaluate_buffered_spatial_quadrant_cv(
    Phi_abs: np.ndarray,
    y: np.ndarray,
    coords_rc: np.ndarray,
    patch_size_px: int = 20,
    scan_size_px: int = 256,
    l2_reg: float = 0.5,
) -> Dict[str, Any]:
    """
    Zero-Pixel-Overlap Luce-Consistent Regional Sub-Menu Spatial Cross-Validation!

    Partitions the 256x256 AFM scan into 4 spatial quadrants Q_0..Q_3 by patch center
    (r + 10, c + 10). For each held-out quadrant q:
      - Test region Q_q: candidate patches whose center lies in quadrant q.
      - Strictly disjoint training region R_{-q}: candidate patches whose entire
        20x20 bounding box [r, r+20) x [c, c+20) has ZERO pixel overlap with the
        quadrant domain (buffered by patch_size_px around the quadrant boundary!).
      - Under Luce IIA, conditioning on y_t in (C_t cap R_{-q}) yields exact conditional
        logit likelihood over the restricted menu (C_t cap R_{-q}) with zero outcome-
        selection bias and 0.00-pixel spatial overlap with test patches in Q_q!
      - Evaluates trained beta_hat^(-q) on steps where y_t in Q_q:
          (i) On restricted sub-menu (C_t cap Q_q, |.| >= 2) vs. exact variable-K uniform
              null mean(log |C_t cap Q_q|), AND
          (ii) On full 20-candidate sets C_t (for steps where y_t in Q_q).
    """
    Phi, y_arr = validate_choice_tensor(Phi_abs, y)
    assert y_arr is not None
    rc = np.asarray(coords_rc, dtype=np.float64)
    T, K, D = Phi.shape
    mid = 0.5 * scan_size_px
    centers_r = rc[:, :, 0] + 0.5 * patch_size_px
    centers_c = rc[:, :, 1] + 0.5 * patch_size_px

    quad_id = ((centers_r >= mid).astype(np.int64) * 2) + (centers_c >= mid).astype(np.int64)

    full_set_probs_eval: List[np.ndarray] = []
    full_set_y_eval: List[int] = []
    submenu_ll_sum = 0.0
    submenu_null_ll_sum = 0.0
    submenu_top1_hits = 0.0
    submenu_null_top1_hits = 0.0
    n_submenu_steps = 0
    max_bbox_overlap_px = 0
    half = 0.5 * patch_size_px

    for q in range(4):
        q_r_high = (q // 2) == 1
        q_c_high = (q % 2) == 1

        in_test_q = quad_id == q  # (T, K)

        # Bounding box of patch: [r, r + patch_size_px) x [c, c + patch_size_px).
        # Test patches with center in Q_q can extend by `half` (= 10 px) across `mid` (= 128).
        # Buffering by `half` guarantees 0-pixel intersection between EVERY training candidate
        # in R_{-q} and EVERY test candidate in Q_q!
        r0 = rc[:, :, 0]
        r1 = r0 + patch_size_px
        c0 = rc[:, :, 1]
        c1 = c0 + patch_size_px

        row_in_q = (r1 > mid - half) if q_r_high else (r0 < mid + half)
        col_in_q = (c1 > mid - half) if q_c_high else (c0 < mid + half)
        touches_q_pixels = row_in_q & col_in_q
        in_disjoint_train = ~touches_q_pixels

        # Collect training variable-size sub-menus where chosen candidate lies in R_{-q}
        tr_menus_X: List[np.ndarray] = []
        tr_menus_y: List[int] = []
        tr_bboxes_q: List[np.ndarray] = []
        for t in range(T):
            yt = int(y_arr[t])
            if not in_disjoint_train[t, yt]:
                continue
            valid_k = np.flatnonzero(in_disjoint_train[t])
            if valid_k.size < 2:
                continue
            tr_menus_X.append(Phi[t, valid_k, :])
            tr_menus_y.append(int(np.flatnonzero(valid_k == yt)[0]))
            tr_bboxes_q.append(rc[t, valid_k, :])

        if len(tr_menus_X) < 5:
            continue

        # Standardize strictly using training sub-menu candidates
        all_tr_rows = np.vstack(tr_menus_X)
        mu_tr = np.mean(all_tr_rows, axis=0)
        sd_tr = np.where(np.std(all_tr_rows, axis=0) > 1e-12, np.std(all_tr_rows, axis=0), 1.0)
        tr_menus_std = [(M - mu_tr) / sd_tr for M in tr_menus_X]

        # Fit variable-K conditional logit via L-BFGS-B strictly on training sub-menus
        def var_k_nll(beta: np.ndarray) -> Tuple[float, np.ndarray]:
            nll = 0.5 * l2_reg * float(np.dot(beta, beta))
            grad = l2_reg * beta.copy()
            for M_t, y_sub in zip(tr_menus_std, tr_menus_y):
                u = M_t @ beta
                lz = float(logsumexp(u))
                nll -= float(u[y_sub] - lz)
                pr = np.exp(u - lz)
                grad -= M_t[y_sub] - (pr @ M_t)
            return nll, grad

        res = minimize(var_k_nll, np.zeros(D), jac=True, method="L-BFGS-B")
        beta_q = res.x

        # Evaluate on test steps whose chosen patch center lies in quadrant q
        te_bboxes_q: List[np.ndarray] = []
        for t in range(T):
            yt = int(y_arr[t])
            if not in_test_q[t, yt]:
                continue

            # Full 20-candidate evaluation
            M_full = (Phi[t] - mu_tr) / sd_tr
            u_full = M_full @ beta_q
            p_full = np.exp(u_full - logsumexp(u_full))
            full_set_probs_eval.append(p_full)
            full_set_y_eval.append(yt)

            # Restricted Q_q sub-menu evaluation (strictly zero spatial exposure!)
            te_k = np.flatnonzero(in_test_q[t])
            if te_k.size >= 2:
                te_bboxes_q.append(rc[t, te_k, :])
                M_sub = (Phi[t, te_k, :] - mu_tr) / sd_tr
                y_sub = int(np.flatnonzero(te_k == yt)[0])
                u_sub = M_sub @ beta_q
                lz_sub = float(logsumexp(u_sub))
                p_sub = np.exp(u_sub - lz_sub)
                submenu_ll_sum += float(np.log(np.clip(p_sub[y_sub], 1e-15, 1.0)))
                submenu_null_ll_sum += float(-np.log(te_k.size))
                ev_one = evaluate_choice_predictions(p_sub[None, :], np.array([y_sub]))
                submenu_top1_hits += ev_one["top1_accuracy"]
                submenu_null_top1_hits += 1.0 / te_k.size
                n_submenu_steps += 1

        # Explicitly compute worst-case pairwise pixel overlap across all active train vs test sub-menu patches!
        if tr_bboxes_q and te_bboxes_q:
            tr_rc_unique = np.unique(np.vstack(tr_bboxes_q), axis=0)  # (N_tr, 2)
            te_rc_unique = np.unique(np.vstack(te_bboxes_q), axis=0)  # (N_te, 2)
            ov_r = np.maximum(
                0.0,
                np.minimum(tr_rc_unique[:, None, 0] + patch_size_px, te_rc_unique[None, :, 0] + patch_size_px)
                - np.maximum(tr_rc_unique[:, None, 0], te_rc_unique[None, :, 0]),
            )
            ov_c = np.maximum(
                0.0,
                np.minimum(tr_rc_unique[:, None, 1] + patch_size_px, te_rc_unique[None, :, 1] + patch_size_px)
                - np.maximum(tr_rc_unique[:, None, 1], te_rc_unique[None, :, 1]),
            )
            fold_max_ov = int(round(float(np.max(ov_r * ov_c))))
            if fold_max_ov > max_bbox_overlap_px:
                max_bbox_overlap_px = fold_max_ov
            assert max_bbox_overlap_px == 0, (
                f"Non-zero spatial overlap detected in quadrant {q}: {max_bbox_overlap_px} px"
            )

    full_metrics = (
        evaluate_choice_predictions(
            np.vstack(full_set_probs_eval), np.array(full_set_y_eval, dtype=np.int64)
        )
        if full_set_probs_eval
        else {}
    )
    submenu_logloss = float(-submenu_ll_sum / max(n_submenu_steps, 1))
    submenu_null_logloss = float(-submenu_null_ll_sum / max(n_submenu_steps, 1))

    return {
        "train_test_pixel_overlap": max_bbox_overlap_px,
        "n_evaluated_full_steps": len(full_set_y_eval),
        "full_20_candidate_metrics": full_metrics,
        "n_evaluated_submenu_steps": n_submenu_steps,
        "submenu_top1_accuracy": float(submenu_top1_hits / max(n_submenu_steps, 1)),
        "submenu_random_top1_baseline": float(submenu_null_top1_hits / max(n_submenu_steps, 1)),
        "submenu_log_loss": submenu_logloss,
        "submenu_variable_k_null_log_loss": submenu_null_logloss,
        "submenu_logloss_reduction_nats": float(submenu_null_logloss - submenu_logloss),
    }
