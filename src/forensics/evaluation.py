#!/usr/bin/env python3
"""Evaluation metrics, bootstrap confidence intervals, and leakage-free split definitions.

Generates and saves all canonical evaluation splits to results/core/splits.json:
1. Leave-One-GPT-Trace-Out (LOGO) across gpt_0, gpt_1, gpt_2.
2. Per-trace Chronological 70/30 split (steps 0..69 train, 70..99 test).
3. Per-trace 5-fold Contiguous Chronological-Block CV (20-step blocks -> 100 OOF predictions).
4. Per-trace Luce-IIA Strictly Pixel-Disjoint 4-Quadrant Spatial CV:
   Uses geometric quadrants around (128, 128) (independent of labels!) with a 20-px
   exclusion buffer so NO candidate patch (chosen OR unchosen!) in the training subpool
   C_t cap R_{-q} shares even a single pixel with ANY patch in the test quadrant R_q.
   Under Luce IIA, restricting training choices with y_t in R_{-q} to C_t cap R_{-q}
   is strictly unbiased (zero outcome-selection bias). Test steps with y_t in R_q are
   evaluated both on C_t cap R_q (vs exact variable-K null) and on full 20-candidate sets.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np

from src.forensics.io import ALL_TRACE_IDS, CORE_RESULTS_DIR, GPT_TRACE_IDS

PATCH_SIZE = 20
IMG_MID = 128.0


def softmax_rows(scores: np.ndarray, mask: np.ndarray | None = None) -> np.ndarray:
    """Numerically stable row-wise softmax for shape (N, K), with optional boolean mask."""
    s = np.asarray(scores, dtype=np.float64)
    if mask is not None:
        m = np.asarray(mask, dtype=bool)
        s = np.where(m, s, -np.inf)
    s_max = np.max(s, axis=-1, keepdims=True)
    ex = np.where(np.isfinite(s), np.exp(s - s_max), 0.0)
    denom = np.sum(ex, axis=-1, keepdims=True)
    return ex / np.maximum(denom, 1e-30)


def compute_choice_metrics(
    probs: np.ndarray,
    y_true: np.ndarray,
    mask: np.ndarray | None = None,
    n_bootstrap: int = 2000,
    seed: int = 42,
) -> dict[str, Any]:
    """Compute Top-1, Top-3, MRR, Choice Log-Loss, and decision-level bootstrap 95% CIs."""
    probs = np.asarray(probs, dtype=np.float64)
    y_true = np.asarray(y_true, dtype=np.int64)
    N, K = probs.shape
    if N == 0:
        return {
            "n_decisions": 0,
            "top1": float("nan"),
            "top3": float("nan"),
            "mrr": float("nan"),
            "log_loss": float("nan"),
        }

    if mask is not None:
        m = np.asarray(mask, dtype=bool)
        active_k = np.sum(m, axis=1).astype(np.float64)
        probs_masked = np.where(m, probs, -1.0)
        probs_safe = np.where(m, np.clip(probs, 1e-15, 1.0), 0.0)
        probs_safe = probs_safe / np.maximum(probs_safe.sum(axis=1, keepdims=True), 1e-30)
        rand_top1 = float(np.mean(1.0 / active_k))
        rand_ll = float(np.mean(np.log(active_k)))
    else:
        active_k = np.full(N, float(K), dtype=np.float64)
        probs_masked = probs
        probs_safe = np.clip(probs, 1e-15, 1.0)
        probs_safe = probs_safe / probs_safe.sum(axis=1, keepdims=True)
        rand_top1 = float(1.0 / K)
        rand_ll = float(np.log(K))

    # Exact tie-invariant ranks: for each step i, count candidates strictly greater (gt)
    # and tied within 1e-14 (eq) with the true candidate y_true[i].
    top1_vec = np.empty(N, dtype=np.float64)
    top3_vec = np.empty(N, dtype=np.float64)
    rr_vec = np.empty(N, dtype=np.float64)
    ranks = np.empty(N, dtype=np.float64)

    for i in range(N):
        yi = int(y_true[i])
        if mask is not None:
            active = probs[i, m[i]]
            py = probs[i, yi]
        else:
            active = probs[i]
            py = probs[i, yi]
        n_gt = int(np.sum(active > py + 1e-14))
        n_eq = int(np.sum(np.abs(active - py) <= 1e-14))
        # True candidate occupies uniform random rank in {n_gt + 1, ..., n_gt + n_eq}
        r_lo = n_gt + 1
        r_hi = n_gt + n_eq
        ranks[i] = 0.5 * (r_lo + r_hi)
        top1_vec[i] = 1.0 / n_eq if n_gt == 0 else 0.0
        # Number of slots in {r_lo..r_hi} that are <= 3
        in_top3 = max(0, min(r_hi, 3) - r_lo + 1)
        top3_vec[i] = float(in_top3) / float(n_eq)
        rr_vec[i] = float(np.mean(1.0 / np.arange(r_lo, r_hi + 1, dtype=np.float64)))

    ll_vec = -np.log(np.clip(probs_safe[np.arange(N), y_true], 1e-15, 1.0))

    res: dict[str, Any] = {
        "n_decisions": int(N),
        "mean_active_candidates": float(np.mean(active_k)),
        "top1": float(np.mean(top1_vec)),
        "top3": float(np.mean(top3_vec)),
        "mrr": float(np.mean(rr_vec)),
        "log_loss": float(np.mean(ll_vec)),
        "random_top1": rand_top1,
        "random_log_loss": rand_ll,
        "log_loss_reduction_pct": float(100.0 * (1.0 - np.mean(ll_vec) / max(rand_ll, 1e-12))),
        "mean_rank": float(np.mean(ranks)),
        "median_rank": float(np.median(ranks)),
    }

    if n_bootstrap > 0 and N >= 5:
        rng = np.random.default_rng(seed)
        idx = rng.integers(0, N, size=(n_bootstrap, N))
        for name, vec in [
            ("top1", top1_vec),
            ("top3", top3_vec),
            ("mrr", rr_vec),
            ("log_loss", ll_vec),
        ]:
            samples = vec[idx].mean(axis=1)
            lo, hi = np.percentile(samples, [2.5, 97.5])
            res[f"{name}_ci95"] = [float(lo), float(hi)]
    return res


def _boxes_overlap_any(rc_a: np.ndarray, rc_b: np.ndarray, ph: int = PATCH_SIZE) -> bool:
    """Return True if ANY 20x20 patch in rc_a shares >=1 pixel with ANY 20x20 patch in rc_b."""
    if len(rc_a) == 0 or len(rc_b) == 0:
        return False
    r1 = rc_a[:, 0:1]
    c1 = rc_a[:, 1:2]
    r2 = rc_b[:, 0:1].T
    c2 = rc_b[:, 1:2].T
    inter_h = np.maximum(0, np.minimum(r1 + ph, r2 + ph) - np.maximum(r1, r2))
    inter_w = np.maximum(0, np.minimum(c1 + ph, c2 + ph) - np.maximum(c1, c2))
    return bool(np.any((inter_h * inter_w) > 0))


def _quadrant_region_masks(coords_rc: np.ndarray, q: int) -> tuple[np.ndarray, np.ndarray]:
    """Return boolean masks (in_test_Rq, in_train_R_minus_q) of shape (N, K) for quadrant q.

    Geometric split at center (128, 128) — completely independent of decision labels!
    Quadrant q definition on patch center (r + 10, c + 10):
      q=0: r_ctr < 128 and c_ctr < 128  -> test pixels inside [0..137, 0..137]
      q=1: r_ctr < 128 and c_ctr >= 128 -> test pixels inside [0..137, 118..255]
      q=2: r_ctr >= 128 and c_ctr < 128 -> test pixels inside [118..255, 0..137]
      q=3: r_ctr >= 128 and c_ctr >= 128 -> test pixels inside [118..255, 118..255]

    A patch with top-left (r, c) has pixels [r, r+19] x [c, c+19].
    To guarantee 0.00 pixel overlap between EVERY patch in R_q and EVERY patch in R_{-q},
    R_{-q} retains ONLY patches whose bounding box does NOT intersect the full pixel extent
    of quadrant q (i.e. a full 20-px buffer strip around the quadrant boundary)!
    """
    r = coords_rc[:, :, 0]
    c = coords_rc[:, :, 1]
    r_ctr = r + PATCH_SIZE / 2.0
    c_ctr = c + PATCH_SIZE / 2.0

    q_row = q // 2  # 0 = top, 1 = bottom
    q_col = q % 2   # 0 = left, 1 = right

    in_r = (r_ctr < IMG_MID) if q_row == 0 else (r_ctr >= IMG_MID)
    in_c = (c_ctr < IMG_MID) if q_col == 0 else (c_ctr >= IMG_MID)
    in_test = in_r & in_c

    # Exact pixel bounds covered by all patches satisfying in_test:
    # If r_ctr < 128 => r <= 117 => max pixel row = 117 + 19 = 136 (< 137).
    # If r_ctr >= 128 => r >= 118 => min pixel row = 118.
    # A patch at (r, c) is disjoint from [r_lo, r_hi] x [c_lo, c_hi] iff
    # (r + 19 < r_lo) or (r > r_hi) or (c + 19 < c_lo) or (c > c_hi).
    if q_row == 0:
        r_lo, r_hi = 0, int(IMG_MID) - 1 + (PATCH_SIZE // 2)  # 0..137
    else:
        r_lo, r_hi = int(IMG_MID) - (PATCH_SIZE // 2), 255     # 118..255

    if q_col == 0:
        c_lo, c_hi = 0, int(IMG_MID) - 1 + (PATCH_SIZE // 2)  # 0..137
    else:
        c_lo, c_hi = int(IMG_MID) - (PATCH_SIZE // 2), 255     # 118..255

    disjoint_r = (r + PATCH_SIZE - 1 < r_lo) | (r > r_hi)
    disjoint_c = (c + PATCH_SIZE - 1 < c_lo) | (c > c_hi)
    in_train = disjoint_r | disjoint_c
    return in_test, in_train


def build_splits(reg_npz_path: Path = CORE_RESULTS_DIR / "patch_registration.npz") -> dict[str, Any]:
    """Build and audit all canonical evaluation splits and save to results/core/splits.json."""
    reg = np.load(reg_npz_path)

    splits: dict[str, Any] = {
        "logo_gpt": [],
        "per_trace_chrono_70_30": {},
        "per_trace_blocked_5fold": {},
        "per_trace_spatial_luce_iia_4fold": {},
    }

    # 1. LOGO across the 3 GPT traces
    for test_tid in GPT_TRACE_IDS:
        train_tids = [t for t in GPT_TRACE_IDS if t != test_tid]
        splits["logo_gpt"].append(
            {
                "fold_name": f"test_{test_tid}",
                "train_traces": train_tids,
                "test_trace": test_tid,
                "n_train": 200,
                "n_test": 100,
            }
        )

    # 2, 3, 4. Per-trace splits for all 10 traces
    for tid in ALL_TRACE_IDS:
        coords = reg[f"{tid}_coords_rc"]  # (100, 20, 2)
        sel = reg[f"{tid}_selected"]      # (100,)
        n_steps, K, _ = coords.shape

        # 2. Chronological 70/30
        splits["per_trace_chrono_70_30"][tid] = {
            "train_steps": list(range(0, 70)),
            "test_steps": list(range(70, n_steps)),
        }

        # 3. 5-fold Contiguous Chronological Blocks
        b_folds = []
        block_size = n_steps // 5
        for f in range(5):
            te = list(range(f * block_size, (f + 1) * block_size))
            tr = [s for s in range(n_steps) if s not in te]
            b_folds.append({"fold": f, "train_steps": tr, "test_steps": te})
        splits["per_trace_blocked_5fold"][tid] = b_folds

        # 4. Luce-IIA Strictly Pixel-Disjoint 4-Quadrant Spatial CV (geometric (128, 128))
        sq_folds = []
        for q in range(4):
            in_test, in_train = _quadrant_region_masks(coords, q)
            # Training steps: y_t in R_{-q} AND |C_t cap R_{-q}| >= 2
            tr_steps = []
            tr_masks = []
            for t in range(n_steps):
                if in_train[t, sel[t]] and int(np.sum(in_train[t])) >= 2:
                    tr_steps.append(int(t))
                    tr_masks.append(in_train[t].astype(int).tolist())

            # Test steps (full-20): y_t in R_q
            te_steps_full = [int(t) for t in range(n_steps) if in_test[t, sel[t]]]
            # Test steps (subpool-IIA): y_t in R_q AND |C_t cap R_q| >= 2
            te_steps_sub = []
            te_masks_sub = []
            for t in te_steps_full:
                if int(np.sum(in_test[t])) >= 2:
                    te_steps_sub.append(int(t))
                    te_masks_sub.append(in_test[t].astype(int).tolist())

            # Hard mathematical verification: 0.00 pixel overlap between ALL training
            # candidates (chosen AND unchosen) and ALL test-region R_q patches!
            tr_all_rc = (
                np.concatenate([coords[t, in_train[t]] for t in tr_steps], axis=0)
                if tr_steps
                else np.zeros((0, 2), dtype=np.int32)
            )
            te_rq_rc = (
                np.concatenate([coords[t, in_test[t]] for t in te_steps_full], axis=0)
                if te_steps_full
                else np.zeros((0, 2), dtype=np.int32)
            )
            any_pix_overlap = _boxes_overlap_any(tr_all_rc, te_rq_rc, ph=PATCH_SIZE)

            sq_folds.append(
                {
                    "fold": q,
                    "geometric_midpoint": [IMG_MID, IMG_MID],
                    "train_steps": tr_steps,
                    "train_candidate_masks": tr_masks,
                    "test_steps_full20": te_steps_full,
                    "test_steps_subpool": te_steps_sub,
                    "test_candidate_masks_subpool": te_masks_sub,
                    "n_train_steps": len(tr_steps),
                    "mean_train_subpool_k": float(np.mean([sum(m) for m in tr_masks])) if tr_masks else 0.0,
                    "n_test_full20": len(te_steps_full),
                    "n_test_subpool": len(te_steps_sub),
                    "mean_test_subpool_k": float(np.mean([sum(m) for m in te_masks_sub])) if te_masks_sub else 0.0,
                    "verified_zero_pixel_overlap_all_train_cands_vs_Rq": (not any_pix_overlap),
                }
            )
        splits["per_trace_spatial_luce_iia_4fold"][tid] = sq_folds

    out_path = CORE_RESULTS_DIR / "splits.json"
    out_path.write_text(json.dumps(splits, indent=2))
    print(f"Saved canonical splits to {out_path}")
    for tid in GPT_TRACE_IDS:
        sq = splits["per_trace_spatial_luce_iia_4fold"][tid]
        print(
            f"  {tid} Luce-IIA spatial 4-fold (0px ALL-cand overlap): "
            + ", ".join(
                f"Q{f['fold']}(tr={f['n_train_steps']}@k={f['mean_train_subpool_k']:.1f},"
                f"te20={f['n_test_full20']},teSub={f['n_test_subpool']}@k={f['mean_test_subpool_k']:.1f},"
                f"0px={f['verified_zero_pixel_overlap_all_train_cands_vs_Rq']})"
                for f in sq
            )
        )
    return splits


if __name__ == "__main__":
    build_splits()
