#!/usr/bin/env python3
"""Publication-grade Nature/APS-style figures for Challenge 1.3: Decision-Making Forensics.

Outputs both vector PDF and 300-DPI PNG into figures/:
- fig1_dgp_and_choices.{pdf,png}
- fig2_identifiability_and_ambiguity.{pdf,png}   (ingests results/discovery/ when present)
- fig3_policy_taxonomy_and_display_forensics.{pdf,png}
- fig4_pfm_physics_and_active_query.{pdf,png}    (ingests results/discovery/ when present)
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.gridspec as gridspec
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np

from src.forensics.io import (
    ALL_TRACE_IDS,
    CORE_RESULTS_DIR,
    GPT_TRACE_IDS,
    ROOT,
    load_afm_scan,
    load_trace,
    norm01,
)

FIG_DIR = ROOT / "figures"
DISCOVERY_DIR = ROOT / "results" / "discovery"

# Colorblind-safe Okabe-Ito / Nature-inspired palette
PALETTE = {
    "gpt_0": "#0072B2",   # Deep blue
    "gpt_1": "#D55E00",   # Vermilion
    "gpt_2": "#009E73",   # Bluish green
    "neutral": "#4D4D4D",
    "light": "#BBBBBB",
    "accent": "#CC79A7",  # Reddish purple
    "gold": "#E69F00",    # Orange-gold
    "sky": "#56B4E9",
}

PIXEL_SIZE_NM = 5000.0 / 255.0  # 19.608 nm/px from Igor sfA=1.9608e-8 m


def _setup_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["DejaVu Sans"],
            "font.size": 8.5,
            "axes.titlesize": 9.5,
            "axes.titleweight": "bold",
            "axes.labelsize": 8.5,
            "xtick.labelsize": 7.8,
            "ytick.labelsize": 7.8,
            "legend.fontsize": 7.5,
            "axes.linewidth": 0.75,
            "xtick.major.width": 0.75,
            "ytick.major.width": 0.75,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "savefig.bbox": "tight",
            "savefig.pad_inches": 0.08,
        }
    )


def _save_fig(fig: plt.Figure, stem: str) -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "png"):
        out = FIG_DIR / f"{stem}.{ext}"
        fig.savefig(out, dpi=300)
    plt.close(fig)
    print(f"Saved {FIG_DIR / (stem + '.pdf')} and .png")


def build_fig1_dgp_and_choices() -> None:
    """Figure 1: Master 5x5 um DART-PFM map, identical-set gpt_0 vs gpt_1 divergence, and gpt_2 montage."""
    _setup_style()
    scan = load_afm_scan()
    master = norm01(scan["img_data"][2].T)  # Verified exact Amplitude2.T global [0,1]
    reg = np.load(CORE_RESULTS_DIR / "patch_registration.npz")
    oof = np.load(CORE_RESULTS_DIR / "oof_predictions.npz")

    tr0 = load_trace("gpt_0")
    tr1 = load_trace("gpt_1")
    tr2 = load_trace("gpt_2")

    p0_oof = oof["gpt_0_cond_logit_l2_raw_full_5f"]
    p1_oof = oof["gpt_1_cond_logit_l2_raw_plus_ppn_5f"]
    p2_oof = oof["gpt_2_cond_logit_l2_raw_plus_ppn_5f"]

    # Pick an informative shared step where gpt_0 and gpt_1 disagree AND both our OOF models hit Top-1!
    shared_best = None
    best_score = -1.0
    for s in range(100):
        y0, y1 = tr0[s].selected_candidate, tr1[s].selected_candidate
        if y0 == y1:
            continue
        hit0 = int(np.argmax(p0_oof[s]) == y0)
        hit1 = int(np.argmax(p1_oof[s]) == y1)
        sc = 2.0 * (hit0 + hit1) + float(p0_oof[s, y0] + p1_oof[s, y1])
        if sc > best_score:
            best_score = sc
            shared_best = s
    assert shared_best is not None

    # Pick a gpt_2 high-confidence Top-1 hit AND a Rank-2 near-miss
    g2_hit = max(
        (s for s in range(100) if int(np.argmax(p2_oof[s])) == tr2[s].selected_candidate),
        key=lambda s: float(p2_oof[s, tr2[s].selected_candidate]),
    )
    g2_nearmiss = max(
        (
            s
            for s in range(100)
            if int(np.sum(p2_oof[s] > p2_oof[s, tr2[s].selected_candidate] + 1e-14)) == 1
        ),
        key=lambda s: float(p2_oof[s, tr2[s].selected_candidate]),
    )

    fig = plt.figure(figsize=(13.8, 7.8))
    outer = gridspec.GridSpec(2, 2, width_ratios=[1.02, 1.38], height_ratios=[1.06, 1.0], wspace=0.27, hspace=0.30)

    # --- Panel (a): Master 5x5 um DART-PFM Amplitude2 scan with registered selections ---
    ax_map = fig.add_subplot(outer[:, 0])
    im = ax_map.imshow(master, cmap="gray", vmin=0.0, vmax=1.0, origin="upper")
    markers = {"gpt_0": ("o", "gpt_0 (wall junctions)"), "gpt_1": ("s", "gpt_1 (smooth domains)"), "gpt_2": ("^", "gpt_2 (stripe bundles)")}
    for tid in GPT_TRACE_IDS:
        pos = reg[f"{tid}_recorded_pos"]
        mk, lbl = markers[tid]
        ax_map.scatter(
            pos[:, 0],
            pos[:, 1],
            s=28,
            marker=mk,
            facecolors="none",
            edgecolors=PALETTE[tid],
            linewidths=1.15,
            label=lbl,
            alpha=0.92,
        )
    # Draw sample 20x20 patch footprint boxes for the showcase shared step
    c0_rc = reg["gpt_0_coords_rc"][shared_best, tr0[shared_best].selected_candidate]
    c1_rc = reg["gpt_1_coords_rc"][shared_best, tr1[shared_best].selected_candidate]
    for rc, col, txt, dx, dy in [
        (c0_rc, PALETTE["gpt_0"], "g0", 23, 12),
        (c1_rc, PALETTE["gpt_1"], "g1", 23, 4),
    ]:
        rect = mpatches.Rectangle((rc[1], rc[0]), 20, 20, fill=False, edgecolor=col, lw=2.0)
        ax_map.add_patch(rect)
        ax_map.text(rc[1] + dx, rc[0] + dy, f"Step {shared_best} ({txt})", color=col, fontsize=7.4, fontweight="bold",
                    bbox=dict(facecolor="white", alpha=0.85, edgecolor="none", pad=1.2))

    # 1 um scale bar (51 pixels) placed cleanly at bottom-right away from Step 82 (g1)
    sb_len = 1000.0 / PIXEL_SIZE_NM
    ax_map.plot([192, 192 + sb_len], [242, 242], color="white", lw=3.0)
    ax_map.text(192 + sb_len / 2.0, 234, "1.0 µm (51 px)", color="white", ha="center", va="bottom",
                fontsize=7.6, fontweight="bold", bbox=dict(facecolor="black", alpha=0.65, edgecolor="none", pad=1.2))

    # 20x20 patch scale indicator
    ax_map.text(10, 10, "Patch = 20×20 px (392 nm)\nExact reg: 0.00 px, L∞=5.4e-8",
                color="white", fontsize=7.2, va="top",
                bbox=dict(facecolor="black", alpha=0.65, edgecolor="none", pad=2.5))

    cbar = fig.colorbar(im, ax=ax_map, fraction=0.042, pad=0.02)
    cbar.set_label("Global Normalized PFM Amplitude2 [0, 1]", fontsize=8.0)
    ax_map.set_title("(a) 5×5 µm DART-PFM Scan & Registered GPT Choices", loc="left", pad=8)
    ax_map.set_xticks([0, 64, 128, 192, 255])
    ax_map.set_xticklabels(["0", "1.25", "2.50", "3.75", "5.0 µm"])
    ax_map.set_yticks([0, 64, 128, 192, 255])
    ax_map.set_yticklabels(["0", "1.25", "2.50", "3.75", "5.0 µm"])
    ax_map.legend(loc="upper right", framealpha=0.90, fontsize=7.3)

    # --- Panel (b): Identical candidate set divergence (gpt_0 vs gpt_1 on Step `shared_best`) ---
    right_top = gridspec.GridSpecFromSubplotSpec(2, 1, subplot_spec=outer[0, 1], height_ratios=[1.1, 0.95], hspace=0.52)

    ax_div = fig.add_subplot(right_top[0])
    idx_k = np.arange(20)
    y0_s = tr0[shared_best].selected_candidate
    y1_s = tr1[shared_best].selected_candidate
    w = 0.38
    ax_div.bar(idx_k - w / 2, p0_oof[shared_best], width=w, color=PALETTE["gpt_0"], alpha=0.88, label=f"OOF P(j|C) gpt_0 (true=#{y0_s})")
    ax_div.bar(idx_k + w / 2, p1_oof[shared_best], width=w, color=PALETTE["gpt_1"], alpha=0.88, label=f"OOF P(j|C) gpt_1 (true=#{y1_s})")
    ax_div.axhline(0.05, color="#555555", ls="--", lw=0.8, label="Random (0.05)")
    ax_div.annotate(f"gpt_0 true (#{y0_s})", xy=(y0_s - w / 2, p0_oof[shared_best, y0_s]),
                    xytext=(y0_s - 5.2, p0_oof[shared_best, y0_s] + 0.04),
                    arrowprops=dict(arrowstyle="->", color=PALETTE["gpt_0"], lw=1.0),
                    fontsize=7.3, fontweight="bold", color=PALETTE["gpt_0"])
    ax_div.annotate(f"gpt_1 true (#{y1_s})", xy=(y1_s + w / 2, p1_oof[shared_best, y1_s]),
                    xytext=(y1_s + 1.5, p1_oof[shared_best, y1_s] + 0.12),
                    arrowprops=dict(arrowstyle="->", color=PALETTE["gpt_1"], lw=1.0),
                    fontsize=7.3, fontweight="bold", color=PALETTE["gpt_1"])
    ax_div.set_xlim(-0.7, 19.7)
    ax_div.set_ylim(0, max(float(p0_oof[shared_best].max()), float(p1_oof[shared_best].max())) * 1.48)
    ax_div.set_xticks(idx_k)
    ax_div.set_xlabel("Candidate Slot j (Identical 20-Patch Set Presented to Both gpt_0 and gpt_1)")
    ax_div.set_ylabel("OOF Choice Prob.")
    ax_div.set_title(f"(b) Divergent Policies on Identical Candidate Set (Step {shared_best}; 1/100 Overall Agreement)", loc="left", pad=6)
    ax_div.spines["top"].set_visible(False)
    ax_div.spines["right"].set_visible(False)
    ax_div.legend(loc="upper center", ncol=3, frameon=False, fontsize=7.1)

    # Bottom sub-row of Panel (b): Global [0,1] vs Per-Patch Autoscaled (`imshow`) rendering of chosen patches!
    patch_row = gridspec.GridSpecFromSubplotSpec(1, 6, subplot_spec=right_top[1], wspace=0.16)
    p_g0 = tr0[shared_best].patches[y0_s]
    p_g1 = tr1[shared_best].patches[y1_s]
    p_g2 = tr2[g2_hit].patches[tr2[g2_hit].selected_candidate]
    triplets = [
        (p_g0, True, f"gpt_0 #{y0_s}\nGlobal [0,1]", PALETTE["gpt_0"]),
        (norm01(p_g0), False, f"gpt_0 #{y0_s}\nPPN autoscale", PALETTE["gpt_0"]),
        (p_g1, True, f"gpt_1 #{y1_s}\nGlobal [0,1]", PALETTE["gpt_1"]),
        (norm01(p_g1), False, f"gpt_1 #{y1_s}\nPPN autoscale", PALETTE["gpt_1"]),
        (p_g2, True, f"gpt_2 Step {g2_hit}\nGlobal [0,1]", PALETTE["gpt_2"]),
        (norm01(p_g2), False, f"gpt_2 Step {g2_hit}\nPPN autoscale", PALETTE["gpt_2"]),
    ]
    for ci, (img_p, is_glob, ttl, col) in enumerate(triplets):
        ax_p = fig.add_subplot(patch_row[ci])
        ax_p.imshow(img_p, cmap="gray", vmin=0.0, vmax=1.0)
        ax_p.set_title(ttl, fontsize=7.0, color=col, pad=3)
        ax_p.set_xticks([])
        ax_p.set_yticks([])
        for sp in ax_p.spines.values():
            sp.set_edgecolor(col)
            sp.set_linewidth(1.5)
            if not is_glob:
                sp.set_linestyle("--")

    # --- Panel (c) & (d): gpt_2 Full 20-Patch Decision Montage (Hit) + Near-Miss Diagnostic ---
    right_bot = gridspec.GridSpecFromSubplotSpec(1, 2, subplot_spec=outer[1, 1], width_ratios=[1.55, 0.95], wspace=0.48)
    montage_gs = gridspec.GridSpecFromSubplotSpec(4, 5, subplot_spec=right_bot[0], wspace=0.08, hspace=0.28)

    y2_hit = tr2[g2_hit].selected_candidate
    for i in range(20):
        r_m, c_m = divmod(i, 5)
        ax_m = fig.add_subplot(montage_gs[r_m, c_m])
        ax_m.imshow(norm01(tr2[g2_hit].patches[i]), cmap="gray", vmin=0.0, vmax=1.0)
        prob_i = float(p2_oof[g2_hit, i])
        is_t = i == y2_hit
        ax_m.set_title(f"#{i} ({prob_i:.2f})", fontsize=6.3, color=(PALETTE["gpt_2"] if is_t else "#333333"),
                       fontweight=("bold" if is_t else "normal"), pad=1.5)
        ax_m.set_xticks([])
        ax_m.set_yticks([])
        for sp in ax_m.spines.values():
            sp.set_edgecolor(PALETTE["gpt_2"] if is_t else "#CCCCCC")
            sp.set_linewidth(2.2 if is_t else 0.5)
    fig.text(0.470, 0.455, f"(c) gpt_2 Step {g2_hit} OOF Hit (#{y2_hit}, P={p2_oof[g2_hit, y2_hit]:.2f}; PPN)",
             fontsize=8.6, fontweight="bold")

    ax_nm = fig.add_subplot(right_bot[1])
    y2_nm = tr2[g2_nearmiss].selected_candidate
    probs_nm = p2_oof[g2_nearmiss]
    top6 = np.argsort(-probs_nm)[:6]
    colors_nm = [PALETTE["gpt_2"] if j == y2_nm else (PALETTE["gold"] if j == top6[0] else "#999999") for j in top6]
    ax_nm.barh(np.arange(6)[::-1], probs_nm[top6], color=colors_nm, height=0.65)
    ax_nm.set_yticks(np.arange(6)[::-1])
    ax_nm.set_yticklabels([f"#{j}" + (" ★" if j == y2_nm else (" (R1)" if j == top6[0] else "")) for j in top6], fontsize=7.6)
    ax_nm.axvline(0.05, color="#555555", ls="--", lw=0.8)
    ax_nm.set_xlabel("OOF Predicted P(j | C_t)")
    ax_nm.set_title(f"(d) Near-Miss (gpt_2\nStep {g2_nearmiss}, Rank 2)", fontsize=8.4, loc="left", pad=6)
    ax_nm.spines["top"].set_visible(False)
    ax_nm.spines["right"].set_visible(False)

    _save_fig(fig, "fig1_dgp_and_choices")


def build_fig3_policy_taxonomy_and_display_forensics() -> None:
    """Figure 3: Performance across protocols, 10x10 cross-trace transfer, and display/rendering forensics."""
    _setup_style()
    base = json.loads((CORE_RESULTS_DIR / "baselines_results.json").read_text())
    core = json.loads((CORE_RESULTS_DIR / "core_models_results.json").read_text())
    abl = json.loads((CORE_RESULTS_DIR / "ablations_results.json").read_text())
    nl = json.loads((CORE_RESULTS_DIR / "nonlinear_results.json").read_text())
    perm = json.loads((CORE_RESULTS_DIR / "permutation_controls.json").read_text())
    trf = json.loads((CORE_RESULTS_DIR / "transfer_matrix.json").read_text())

    fig = plt.figure(figsize=(13.6, 8.2))
    gs = gridspec.GridSpec(2, 2, width_ratios=[1.25, 1.0], height_ratios=[1.05, 1.0], wspace=0.25, hspace=0.36)

    # --- Panel (a): Held-out Top-1 accuracy across LOGO vs Per-Trace 5F OOF & 0.00-px Luce-IIA Spatial ---
    ax_a = fig.add_subplot(gs[0, :])
    groups = ["LOGO Pooled\n(300 GPT)", "gpt_0\n(5F OOF)", "gpt_1\n(5F OOF)", "gpt_2\n(5F OOF)", "gpt_0–2 Mean\n(0.00-px Spatial)"]
    models = [
        ("Best Single Feature", "#999999", [
            base["logo_gpt"]["best_single_feature_raw"]["pooled_300"],
            base["per_trace_blocked_5fold"]["best_single_feature_raw"]["gpt_0"],
            base["per_trace_blocked_5fold"]["best_single_feature_raw"]["gpt_1"],
            base["per_trace_blocked_5fold"]["best_single_feature_raw"]["gpt_2"],
            None,
        ]),
        ("Simple Saliency (8f)", "#E69F00", [
            abl["logo_gpt"]["simple_saliency"]["pooled_300"],
            abl["per_trace_blocked_5fold"]["simple_saliency"]["gpt_0"],
            abl["per_trace_blocked_5fold"]["simple_saliency"]["gpt_1"],
            abl["per_trace_blocked_5fold"]["simple_saliency"]["gpt_2"],
            None,
        ]),
        ("CondLogit L2 (Raw)", PALETTE["gpt_0"], [
            core["logo_gpt"]["cond_logit_l2_raw_full"]["pooled_300"],
            core["per_trace_blocked_5fold"]["cond_logit_l2_raw_full"]["gpt_0"],
            core["per_trace_blocked_5fold"]["cond_logit_l2_raw_full"]["gpt_1"],
            core["per_trace_blocked_5fold"]["cond_logit_l2_raw_full"]["gpt_2"],
            None,
        ]),
        ("CondLogit L2 (Raw+PPN)", PALETTE["gpt_2"], [
            core["logo_gpt"]["cond_logit_l2_raw_plus_ppn"]["pooled_300"],
            core["per_trace_blocked_5fold"]["cond_logit_l2_raw_plus_ppn"]["gpt_0"],
            core["per_trace_blocked_5fold"]["cond_logit_l2_raw_plus_ppn"]["gpt_1"],
            core["per_trace_blocked_5fold"]["cond_logit_l2_raw_plus_ppn"]["gpt_2"],
            None,
        ]),
        ("Online Self-Adapt (<t)", PALETTE["sky"], [
            abl["logo_gpt"]["raw_plus_ppn_plus_history"]["pooled_300"],
            abl["per_trace_blocked_5fold"]["raw_plus_ppn_plus_history"]["gpt_0"],
            abl["per_trace_blocked_5fold"]["raw_plus_ppn_plus_history"]["gpt_1"],
            abl["per_trace_blocked_5fold"]["raw_plus_ppn_plus_history"]["gpt_2"],
            None,
        ]),
        ("Listwise GBDT (Raw+PPN)", PALETTE["gpt_1"], [
            nl["logo_gpt"]["gbdt_listwise_raw_plus_ppn"]["pooled_300"],
            nl["per_trace_blocked_5fold"]["gbdt_listwise_raw_plus_ppn"]["gpt_0"],
            nl["per_trace_blocked_5fold"]["gbdt_listwise_raw_plus_ppn"]["gpt_1"],
            nl["per_trace_blocked_5fold"]["gbdt_listwise_raw_plus_ppn"]["gpt_2"],
            None,
        ]),
    ]
    # Compute 3-GPT mean for 0.00-px Luce-IIA Spatial Full-20
    sp_lookup = [
        ("Best Single Feature", np.mean([base["per_trace_spatial_luce_iia"]["best_single_feature_raw"][t]["full20"]["top1"] for t in GPT_TRACE_IDS])),
        ("Simple Saliency (8f)", np.mean([abl["per_trace_spatial_luce_iia"]["simple_saliency"][t]["full20"]["top1"] for t in GPT_TRACE_IDS])),
        ("CondLogit L2 (Raw)", np.mean([core["per_trace_spatial_luce_iia"]["cond_logit_l2_raw_full"][t]["full20"]["top1"] for t in GPT_TRACE_IDS])),
        ("CondLogit L2 (Raw+PPN)", np.mean([core["per_trace_spatial_luce_iia"]["cond_logit_l2_raw_plus_ppn"][t]["full20"]["top1"] for t in GPT_TRACE_IDS])),
        ("Online Self-Adapt (<t)", np.mean([abl["per_trace_spatial_luce_iia"]["raw_plus_ppn_plus_history"][t]["full20"]["top1"] for t in GPT_TRACE_IDS])),
        ("Listwise GBDT (Raw+PPN)", np.mean([nl["per_trace_spatial_luce_iia"]["gbdt_listwise_raw_plus_ppn"][t]["full20"]["top1"] for t in GPT_TRACE_IDS])),
    ]
    sp_dict = dict(sp_lookup)

    x = np.arange(len(groups))
    n_m = len(models)
    bw = 0.13
    for mi, (mlbl, col, entries) in enumerate(models):
        offsets = x + (mi - (n_m - 1) / 2.0) * bw
        vals = []
        err_lo = []
        err_hi = []
        for gi, ent in enumerate(entries):
            if ent is not None:
                v = ent["top1"] * 100.0
                ci = ent.get("top1_ci95", [ent["top1"], ent["top1"]])
                vals.append(v)
                err_lo.append(max(0.0, v - ci[0] * 100.0))
                err_hi.append(max(0.0, ci[1] * 100.0 - v))
            else:
                v = sp_dict[mlbl] * 100.0
                vals.append(v)
                err_lo.append(0.0)
                err_hi.append(0.0)
        bars = ax_a.bar(offsets, vals, width=bw * 0.92, color=col, label=mlbl, alpha=0.92)
        ax_a.errorbar(offsets[:4], vals[:4], yerr=[err_lo[:4], err_hi[:4]], fmt="none", ecolor="#222222", elinewidth=0.75, capsize=2.0)
        for bi, b_rect in enumerate(bars):
            if vals[bi] >= 10.0 or bi == 0:
                ax_a.text(b_rect.get_x() + b_rect.get_width() / 2.0, vals[bi] + (err_hi[bi] if bi < 4 else 0.0) + 1.0,
                          f"{vals[bi]:.0f}", ha="center", va="bottom", fontsize=6.5, color="#222222")

    ax_a.axhline(5.0, color="#222222", ls="--", lw=1.0, label="Uniform Random (5.0%)")
    ax_a.set_xticks(x)
    ax_a.set_xticklabels(groups, fontsize=8.5, fontweight="bold")
    ax_a.set_ylabel("Held-Out Top-1 Accuracy (%)")
    ax_a.set_ylim(0, 72)
    ax_a.set_title("(a) LOGO Negative Transfer vs. Causal Self-Adaptation & Per-Trace Generalization (with 95% Bootstrap CIs)", loc="left", pad=8)
    ax_a.spines["top"].set_visible(False)
    ax_a.spines["right"].set_visible(False)
    ax_a.legend(loc="upper left", ncol=4, frameon=False, fontsize=7.5)

    # --- Panel (b): 10x10 Cross-Trace Policy Transfer Heatmap ---
    ax_b = fig.add_subplot(gs[1, 0])
    tids = trf["trace_ids"]
    mat = np.array(trf["by_representation"]["raw_plus_ppn"]["top1_matrix"]) * 100.0
    im = ax_b.imshow(mat, cmap="viridis", vmin=0.0, vmax=85.0, aspect="auto")
    for i in range(len(tids)):
        for j in range(len(tids)):
            v = mat[i, j]
            ax_b.text(j, i, f"{v:.0f}", ha="center", va="center",
                      fontsize=7.0, fontweight=("bold" if i == j or (i < 3 and v >= 20) or (j < 3 and v >= 20) else "normal"),
                      color=("black" if v > 48 else "white"))
    # Divider between GPT and Simulated traces
    ax_b.axhline(2.5, color="white", lw=1.8)
    ax_b.axvline(2.5, color="white", lw=1.8)
    # Highlight key cross-trace matches: gpt_2 -> sim_6 (53%) and sim_6 -> gpt_2 (39%)
    for (r_h, c_h) in [(2, 9), (9, 2), (1, 5)]:
        ax_b.add_patch(mpatches.Rectangle((c_h - 0.5, r_h - 0.5), 1, 1, fill=False, edgecolor="#FFDD00", lw=1.8))

    ax_b.set_xticks(range(len(tids)))
    ax_b.set_xticklabels(tids, rotation=40, ha="right", fontsize=7.8)
    ax_b.set_yticks(range(len(tids)))
    ax_b.set_yticklabels(tids, fontsize=7.8)
    ax_b.set_xlabel("Evaluated Target Trace (Diagonal = 5F OOF)")
    ax_b.set_ylabel("Training Source Trace")
    ax_b.set_title("(b) 10×10 Cross-Trace Policy Transfer Matrix (Top-1 %)", loc="left", pad=6)
    cb = fig.colorbar(im, ax=ax_b, fraction=0.045, pad=0.02)
    cb.set_label("Top-1 Accuracy (%)", fontsize=7.8)

    # --- Panel (c): Forensic Rendering (Raw vs PPN) & 200-Trial Slot-Permutation Control ---
    sub_c = gridspec.GridSpecFromSubplotSpec(1, 2, subplot_spec=gs[1, 1], wspace=0.34)

    # Left subpanel: Global Raw vs Per-Patch Autoscaled (PPN) 0.00-px Spatial Top-1 & 5F Log-Loss
    ax_c1 = fig.add_subplot(sub_c[0])
    gx = np.arange(3)
    raw_sp = [core["per_trace_spatial_luce_iia"]["cond_logit_l2_raw_full"][t]["full20"]["top1"] * 100 for t in GPT_TRACE_IDS]
    ppn_sp = [core["per_trace_spatial_luce_iia"]["cond_logit_l2_ppn_full"][t]["full20"]["top1"] * 100 for t in GPT_TRACE_IDS]
    comb_sp = [core["per_trace_spatial_luce_iia"]["cond_logit_l2_raw_plus_ppn"][t]["full20"]["top1"] * 100 for t in GPT_TRACE_IDS]
    w2 = 0.25
    ax_c1.bar(gx - w2, raw_sp, width=w2, color=PALETTE["gpt_0"], label="Global Raw")
    ax_c1.bar(gx, ppn_sp, width=w2, color=PALETTE["gpt_2"], label="PPN (autoscale)")
    ax_c1.bar(gx + w2, comb_sp, width=w2, color=PALETTE["accent"], label="Raw + PPN")
    ax_c1.axhline(5.0, color="#555555", ls="--", lw=0.8)
    for gi in range(3):
        ax_c1.text(gi - w2, raw_sp[gi] + 1.0, f"{raw_sp[gi]:.0f}", ha="center", fontsize=6.7)
        ax_c1.text(gi, ppn_sp[gi] + 1.0, f"{ppn_sp[gi]:.0f}", ha="center", fontsize=6.7)
        ax_c1.text(gi + w2, comb_sp[gi] + 1.0, f"{comb_sp[gi]:.0f}", ha="center", fontsize=6.7)
    ax_c1.set_xticks(gx)
    ax_c1.set_xticklabels(list(GPT_TRACE_IDS), fontweight="bold")
    ax_c1.set_ylabel("0.00-px Spatial Top-1 (%)")
    ax_c1.set_ylim(0, 60)
    ax_c1.set_title("(c1) Global vs. PPN Autoscale", loc="left", fontsize=8.5, pad=6)
    ax_c1.spines["top"].set_visible(False)
    ax_c1.spines["right"].set_visible(False)
    ax_c1.legend(loc="upper left", frameon=False, fontsize=6.8)

    # Right subpanel: 200-trial slot-permutation Log-Loss penalty (Delta LL when display slots shuffled)
    ax_c2 = fig.add_subplot(sub_c[1])
    deltas = [perm[t]["content_plus_index_permuted"]["delta_ll_when_index_broken"] for t in GPT_TRACE_IDS]
    stds = [perm[t]["content_plus_index_permuted"]["log_loss_std"] for t in GPT_TRACE_IDS]
    pvals = [perm[t]["content_plus_index_permuted"]["p_val_orig_ll_better"] for t in GPT_TRACE_IDS]
    cols_p = [PALETTE[t] for t in GPT_TRACE_IDS]
    ax_c2.bar(gx, deltas, yerr=stds, color=cols_p, width=0.52, capsize=3, alpha=0.9)
    ax_c2.axhline(0.0, color="#222222", lw=0.8)
    for gi in range(3):
        star = "**" if pvals[gi] <= 0.01 else ("*" if pvals[gi] <= 0.05 else "n.s.")
        ax_c2.text(gi, deltas[gi] + stds[gi] + 0.008, f"p={pvals[gi]:.3f}\n({star})",
                   ha="center", va="bottom", fontsize=6.8, fontweight=("bold" if pvals[gi] <= 0.01 else "normal"))
    ax_c2.set_xticks(gx)
    ax_c2.set_xticklabels(list(GPT_TRACE_IDS), fontweight="bold")
    ax_c2.set_ylabel("Δ Log-Loss When Slots Shuffled")
    ax_c2.set_ylim(-0.02, 0.24)
    ax_c2.set_title("(c2) Slot-Order Bias (200 Perms)", loc="left", fontsize=8.5, pad=6)
    ax_c2.spines["top"].set_visible(False)
    ax_c2.spines["right"].set_visible(False)

    _save_fig(fig, "fig3_policy_taxonomy_and_display_forensics")


def build_fig2_identifiability_and_ambiguity() -> None:
    """Figure 2: Fisher sloppiness, 95% profile-likelihood coordinate bounds, Farkas conflict & predictive invariance."""
    da_path = DISCOVERY_DIR / "direction_a_identifiability.json"
    if not da_path.exists():
        print("Skipping fig2: direction_a_identifiability.json not found.")
        return

    _setup_style()
    da = json.loads(da_path.read_text())
    per_trace = da["per_trace"]

    fig = plt.figure(figsize=(14.4, 8.2))
    gs = gridspec.GridSpec(2, 2, width_ratios=[1.0, 1.32], height_ratios=[1.05, 1.0], wspace=0.40, hspace=0.36)

    # --- Panel (a): Fisher Information Eigenspectrum (Stiff vs. Sloppy Modes) ---
    ax_a = fig.add_subplot(gs[0, 0])
    modes = np.arange(1, 17)
    for tid in GPT_TRACE_IDS:
        fs = per_trace[tid]["fisher_spectrum"]
        eigs = np.array(fs["eigenvalues"], dtype=float)
        kappa = fs["condition_number"]
        deff = fs["participation_ratio_dim"]
        ax_a.semilogy(
            modes,
            eigs,
            marker="o",
            ms=4.5,
            lw=1.8,
            color=PALETTE[tid],
            label=f"{tid} (κ={kappa:.0f}, d_eff={deff:.2f})",
        )
    ax_a.axvspan(1, 5.5, color="#E8F4F8", alpha=0.55, zorder=0)
    ax_a.axvspan(10.5, 16.5, color="#FDF2E9", alpha=0.55, zorder=0)
    ax_a.text(3.2, 1.8, "Stiff modes\n(constrained)", ha="center", fontsize=7.5, color="#1F4E78", fontweight="bold")
    ax_a.text(13.5, 22.0, "Sloppy modes\n(non-identifiable)", ha="center", fontsize=7.5, color="#9C4A1A", fontweight="bold")
    ax_a.set_xlim(0.6, 16.4)
    ax_a.set_xticks(modes)
    ax_a.set_xlabel("Fisher Eigenmode Rank k (16D Canonical Feature Basis)")
    ax_a.set_ylabel("Fisher Eigenvalue λ_k (log scale)")
    ax_a.set_title("(a) Fisher Information Eigenspectrum: Stiff vs. Sloppy Directions", loc="left", pad=6)
    ax_a.spines["top"].set_visible(False)
    ax_a.spines["right"].set_visible(False)
    ax_a.legend(loc="upper right", frameon=True, framealpha=0.9, fontsize=7.3)

    # --- Panel (b): 95% Profile-Likelihood Coordinate Bounds across gpt_0, gpt_1, gpt_2 ---
    sub_b = gridspec.GridSpecFromSubplotSpec(1, 3, subplot_spec=gs[:, 1], wspace=0.14)
    short_names = {
        "mean_intensity": "mean_int",
        "rms_contrast": "rms_contrast",
        "dynamic_range_p95_p05": "dyn_rng_95_05",
        "michelson_contrast": "michelson",
        "intensity_skewness": "int_skew",
        "intensity_kurtosis": "int_kurt",
        "domain_wall_trench_depth": "trench_depth",
        "hessian_valley_skeleton_frac": "valley_skel",
        "sobel_gradient_mean": "grad_mean",
        "sobel_gradient_p90": "grad_p90",
        "laplacian_rms": "laplacian_rms",
        "valley_minus_peak_curvature": "valley_curv",
        "shannon_entropy": "entropy",
        "fft_low_freq_fraction": "fft_low",
        "fft_high_freq_fraction": "fft_high",
        "fft_spectral_centroid": "fft_centroid",
        "structure_tensor_coherence": "aniso_coh",
        "autocorr_decay_length_px": "autocorr_len",
        "otsu_bimodality_ratio": "otsu_bimod",
        "center_vs_border_contrast": "ctr_border",
        "center_to_border_std_ratio": "ctr_std_ratio",
    }

    for ti, tid in enumerate(GPT_TRACE_IDS):
        ax_b = fig.add_subplot(sub_b[ti])
        cb = per_trace[tid]["coordinate_bounds_95pct_profile"]
        bounds = cb["bounds"]
        n_f = len(bounds)
        y_pos = np.arange(n_f)[::-1]
        ax_b.axvline(0.0, color="#222222", lw=0.9, ls="--", zorder=1)

        for idx_f, b in enumerate(bounds):
            yp = y_pos[idx_f]
            bh = b["beta_hat"]
            blo, bhi = b["beta_min"], b["beta_max"]
            status = b["sign_status"]
            if status == "guaranteed_positive":
                col, mfc, lw = "#009E73", "#009E73", 2.0
            elif status == "guaranteed_negative":
                col, mfc, lw = "#D55E00", "#D55E00", 2.0
            else:
                col, mfc, lw = "#8C8C8C", "white", 1.15
            ax_b.plot([blo, bhi], [yp, yp], color=col, lw=lw, zorder=2)
            ax_b.plot(bh, yp, marker="o", ms=4.2, color=col, markerfacecolor=mfc, markeredgewidth=1.1, zorder=3)

        n_amb = cb["n_sign_ambiguous"]
        n_inv = cb["n_guaranteed_positive"] + cb["n_guaranteed_negative"]
        ax_b.set_yticks(y_pos)
        if ti == 0:
            ax_b.set_yticklabels([short_names.get(b["feature"], b["feature"]) for b in bounds], fontsize=7.5)
        else:
            ax_b.set_yticklabels([])
        ax_b.set_xlabel("95% Profile β_j")
        ax_b.set_title(f"{tid}\n({n_inv} sign-inv, {n_amb} ambig)", fontsize=8.4, color=PALETTE[tid], pad=5)
        ax_b.spines["top"].set_visible(False)
        ax_b.spines["right"].set_visible(False)
        ax_b.set_xlim(-6.5, 6.5)

    fig.text(0.47, 0.945, "(b) Exact 95% Profile-Likelihood Coordinate Bounds (Green = +Inv, Vermilion = −Inv, Gray = Ambiguous)",
             fontsize=9.2, fontweight="bold")

    # --- Panel (c): Farkas Linear Conflict (10 Traces) & Predictive Invariance Ratio ---
    sub_c = gridspec.GridSpecFromSubplotSpec(1, 2, subplot_spec=gs[1, 0], width_ratios=[1.25, 1.0], wspace=0.35)

    ax_c1 = fig.add_subplot(sub_c[0])
    tids = list(ALL_TRACE_IDS)
    v_pair = [per_trace[t]["polyhedral_cone"]["farkas_pairwise_conflict_index"] for t in tids]
    cols_c1 = [PALETTE[t] if t in PALETTE else "#6B7B8C" for t in tids]
    ax_c1.barh(np.arange(len(tids))[::-1], v_pair, color=cols_c1, height=0.68, alpha=0.92)
    ax_c1.set_yticks(np.arange(len(tids))[::-1])
    ax_c1.set_yticklabels(tids, fontsize=7.6)
    for i, vp in enumerate(v_pair):
        lbl = "0.00 (exact)" if vp < 1e-6 else f"{vp:.2f}"
        ax_c1.text(vp + 0.01, len(tids) - 1 - i, lbl, va="center", fontsize=6.7,
                   fontweight=("bold" if vp < 1e-6 or i < 3 else "normal"))
    ax_c1.set_xlim(0, 0.56)
    ax_c1.set_xlabel("Farkas Pairwise Conflict V_pair*")
    ax_c1.set_title("(c1) Linear Rationalizability", loc="left", fontsize=8.5, pad=5)
    ax_c1.spines["top"].set_visible(False)
    ax_c1.spines["right"].set_visible(False)

    ax_c2 = fig.add_subplot(sub_c[1])
    gx = np.arange(3)
    rel_shift = [per_trace[t]["predictive_invariance"]["max_relative_l2_shift"] * 100.0 for t in GPT_TRACE_IDS]
    tv_shift = [per_trace[t]["predictive_invariance"]["sup_mean_tv_in"] * 100.0 for t in GPT_TRACE_IDS]
    w2 = 0.34
    ax_c2.bar(gx - w2 / 2, rel_shift, width=w2, color="#4C78A8", label="Max ||Δβ||/||β|| (%)")
    ax_c2.bar(gx + w2 / 2, tv_shift, width=w2, color="#F58518", label="Sup mean d_TV (%)")
    for gi in range(3):
        ax_c2.text(gi - w2 / 2, rel_shift[gi] + 1.5, f"{rel_shift[gi]:.0f}%", ha="center", fontsize=6.8, fontweight="bold")
        ax_c2.text(gi + w2 / 2, tv_shift[gi] + 1.5, f"{tv_shift[gi]:.1f}%", ha="center", fontsize=6.8, fontweight="bold")
    ax_c2.set_xticks(gx)
    ax_c2.set_xticklabels(list(GPT_TRACE_IDS), fontweight="bold")
    ax_c2.set_ylabel("Magnitude (%)")
    ax_c2.set_ylim(0, 84)
    ax_c2.set_title("(c2) Predictive Invariance", loc="left", fontsize=8.5, pad=5)
    ax_c2.spines["top"].set_visible(False)
    ax_c2.spines["right"].set_visible(False)
    ax_c2.legend(loc="upper left", frameon=False, fontsize=6.8)

    _save_fig(fig, "fig2_identifiability_and_ambiguity")


def build_fig4_pfm_physics_and_active_query() -> None:
    """Figure 4: Post-hoc 6-channel DART-PFM oracle, Shapley + 4x5 grid imprint, optimal next query & BALD."""
    dc_path = DISCOVERY_DIR / "direction_c_display_vs_science.json"
    dd_path = DISCOVERY_DIR / "direction_d_active_query.json"
    if not (dc_path.exists() and dd_path.exists()):
        print("Skipping fig4: direction_c or direction_d JSON not found.")
        return

    _setup_style()
    dc = json.loads(dc_path.read_text())
    dd = json.loads(dd_path.read_text())
    scan = load_afm_scan()
    master = norm01(scan["img_data"][2].T)

    fig = plt.figure(figsize=(14.2, 8.6))
    gs = gridspec.GridSpec(2, 2, width_ratios=[1.15, 1.15], height_ratios=[1.05, 1.0], wspace=0.26, hspace=0.34)

    # --- Panel (a): Post-Hoc 6-Channel DART-PFM Ground-Truth Physical Oracle ---
    ax_a = fig.add_subplot(gs[0, 0])
    oracle = dc["post_hoc_multichannel_dart_pfm_oracle"]
    channels_plot = [
        ("phase2_circular_dispersion", "Phase2 Switching\n(180° domain walls)"),
        ("phase2_bipolar_inversion_frac", "Phase2 Bipolar\nInversion Frac."),
        ("amp2_min_floor_pm", "Amplitude2 Min Floor\n(domain interior)"),
        ("amp2_roughness_pm", "Amplitude2 Std\n(piezo contrast)"),
        ("height_roughness_nm", "Height Roughness\n(topo crosstalk)"),
        ("freq_roughness_khz", "Frequency Std\n(contact resonance)"),
    ]
    y_c = np.arange(len(channels_plot))[::-1]
    h = 0.22
    ax_a.axvline(0.0, color="#222222", lw=0.9, ls="--")

    for offset, tid, lbl in [
        (h, "gpt_0", "gpt_0 (180° domain walls)"),
        (0.0, "gpt_1", "gpt_1 (smooth plateaus)"),
        (-h, "gpt_2", "gpt_2 (single-pol. stripes)"),
    ]:
        zs = [oracle[tid]["channel_signatures"][ck]["mean_within_set_z"] for ck, _ in channels_plot]
        ses = [oracle[tid]["channel_signatures"][ck]["se_within_set_z"] for ck, _ in channels_plot]
        ax_a.barh(y_c + offset, zs, xerr=ses, height=h * 0.92, color=PALETTE[tid], alpha=0.90, capsize=2, label=lbl)

    # Overlay sim_3 (domain wall reference) and sim_6 (high-freq interior reference) as crisp markers
    s3_z = [oracle["sim_3"]["channel_signatures"][ck]["mean_within_set_z"] for ck, _ in channels_plot]
    s6_z = [oracle["sim_6"]["channel_signatures"][ck]["mean_within_set_z"] for ck, _ in channels_plot]
    ax_a.scatter(s3_z, y_c + h, marker="D", s=26, facecolors="none", edgecolors="#003B6F", lw=1.3, zorder=5, label="sim_3 analog")
    ax_a.scatter(s6_z, y_c - h, marker="^", s=28, facecolors="none", edgecolors="#00553D", lw=1.3, zorder=5, label="sim_6 analog")

    ax_a.set_yticks(y_c)
    ax_a.set_yticklabels([cl for _, cl in channels_plot], fontsize=7.6)
    ax_a.set_xlim(-1.15, 1.55)
    ax_a.set_ylim(-1.65, 5.55)
    ax_a.set_xlabel("Post-Hoc Mean Within-Set Z-Score (±SE; Hidden Channels Excluded from Prediction)")
    ax_a.set_title("(a) Post-Hoc 6-Channel DART-PFM Physical Oracle (Zero Leakage)", loc="left", pad=6)
    ax_a.spines["top"].set_visible(False)
    ax_a.spines["right"].set_visible(False)
    ax_a.legend(loc="lower center", frameon=True, framealpha=0.92, fontsize=6.9, ncol=3)

    # --- Panel (b): Shapley Deviance Partition & Forensic 4x5 Grid Imprint ---
    sub_b = gridspec.GridSpecFromSubplotSpec(2, 1, subplot_spec=gs[0, 1], height_ratios=[1.05, 1.0], hspace=0.55)

    ax_b1 = fig.add_subplot(sub_b[0])
    shap = dc["shapley_deviance_partition_per_trace"]
    gx = np.arange(3)
    s_morph = [shap[t]["shapley_logloss_reduction_nats"]["afm_physical_morphology"] for t in GPT_TRACE_IDS]
    s_sal = [shap[t]["shapley_logloss_reduction_nats"]["visual_saliency"] for t in GPT_TRACE_IDS]
    s_disp = [shap[t]["shapley_logloss_reduction_nats"]["display_index"] for t in GPT_TRACE_IDS]
    w3 = 0.25
    ax_b1.bar(gx - w3, s_morph, width=w3, color="#0072B2", label="AFM Morphology")
    ax_b1.bar(gx, s_sal, width=w3, color="#E69F00", label="Visual Saliency")
    ax_b1.bar(gx + w3, s_disp, width=w3, color="#CC79A7", label="Display Index")
    ax_b1.axhline(0.0, color="#222222", lw=0.8)
    for gi in range(3):
        ax_b1.text(gi - w3, s_morph[gi] + 0.03, f"+{s_morph[gi]:.2f}", ha="center", fontsize=6.8, fontweight="bold")
        ax_b1.text(gi, s_sal[gi] + 0.03, f"+{s_sal[gi]:.2f}", ha="center", fontsize=6.8)
    ax_b1.set_xticks(gx)
    ax_b1.set_xticklabels(list(GPT_TRACE_IDS), fontweight="bold")
    ax_b1.set_ylabel("Shapley ΔLL (nats)")
    ax_b1.set_ylim(-0.14, 1.32)
    ax_b1.set_title("(b1) 3-Player Shapley Attribution of Held-Out Log-Loss Reduction", loc="left", fontsize=8.6, pad=5)
    ax_b1.spines["top"].set_visible(False)
    ax_b1.spines["right"].set_visible(False)
    ax_b1.legend(loc="upper left", ncol=3, frameon=False, fontsize=7.1)

    ax_b2 = fig.add_subplot(sub_b[1])
    grid_gpt = dc["display_layout_audit_pooled_gpt_300"]
    grid_sim = dc["display_layout_audit_pooled_sim_700"]
    r_gpt = np.array(grid_gpt["grid_4x5_row_counts_if_4x5"], dtype=float) / grid_gpt["n_decisions"] * 100.0
    r_sim = np.array(grid_sim["grid_4x5_row_counts_if_4x5"], dtype=float) / grid_sim["n_decisions"] * 100.0
    rx = np.arange(4)
    ax_b2.bar(rx - 0.18, r_gpt, width=0.35, color="#D55E00", alpha=0.90,
              label=f"300 GPT choices (p={grid_gpt['grid_4x5_row_chi2_p']:.4f})")
    ax_b2.bar(rx + 0.18, r_sim, width=0.35, color="#8C9BA5", alpha=0.85,
              label=f"700 Sim choices (p={grid_sim['grid_4x5_row_chi2_p']:.3f})")
    ax_b2.axhline(25.0, color="#222222", ls="--", lw=0.8, label="Uniform (25%)")
    for ri in range(4):
        ax_b2.text(ri - 0.18, r_gpt[ri] + 0.9, f"{int(grid_gpt['grid_4x5_row_counts_if_4x5'][ri])}", ha="center", fontsize=7.0, fontweight="bold", color="#9C4A1A")
    ax_b2.set_xticks(rx)
    ax_b2.set_xticklabels(["Row 0 (0–4)", "Row 1 (5–9)", "Row 2 (10–14)", "Row 3 (15–19)"], fontsize=7.5)
    ax_b2.set_ylabel("Selection Share (%)")
    ax_b2.set_ylim(0, 50)
    ax_b2.set_title("(b2) Forensic 4×5 Grid Row Imprint (Undisclosed Layout; Joint MC p=0.0015)", loc="left", fontsize=8.6, pad=5)
    ax_b2.spines["top"].set_visible(False)
    ax_b2.spines["right"].set_visible(False)
    ax_b2.legend(loc="upper left", ncol=2, frameon=False, fontsize=6.6)

    # --- Panel (c): Prospective Optimal Next-Query 20-Patch Montage on Master Scan ---
    sub_c = gridspec.GridSpecFromSubplotSpec(1, 2, subplot_spec=gs[1, 0], width_ratios=[1.55, 0.72], wspace=0.18)
    ax_c = fig.add_subplot(sub_c[0])
    ax_c.imshow(master, cmap="gray", vmin=0.0, vmax=1.0, origin="upper")
    q3 = dd["prospective_montage_separating_3_gpt_policies"]
    coords_q = q3["selected_coords_rc"]
    winners = q3["per_hypothesis_predicted_winners"]
    win_slots = {winners[t]["predicted_candidate_slot"]: t for t in GPT_TRACE_IDS}

    for idx_q, (r_q, c_q) in enumerate(coords_q):
        if idx_q in win_slots:
            wt = win_slots[idx_q]
            ec, lw, zo = PALETTE[wt], 2.2, 4
        else:
            ec, lw, zo = "#E0E0E0", 0.9, 2
        ax_c.add_patch(mpatches.Rectangle((c_q, r_q), 20, 20, fill=False, edgecolor=ec, lw=lw, zorder=zo))

    for t, dx, dy in [("gpt_0", 22, 10), ("gpt_1", 22, 12), ("gpt_2", 22, 12)]:
        r_w, c_w = winners[t]["predicted_coord_rc"]
        ax_c.text(c_w + dx, r_w + dy, f"{t} win\n({r_w},{c_w})", color=PALETTE[t], fontsize=7.0, fontweight="bold",
                  bbox=dict(facecolor="white", alpha=0.88, edgecolor=PALETTE[t], lw=0.8, pad=1.2), zorder=5)

    mi_nats = q3["optimal_query_metrics"]["bald_mutual_information_nats"]
    frac_max = q3["fraction_of_theoretical_max_achieved"] * 100.0
    mult = q3["information_gain_multiplier_vs_random"]
    ax_c.set_xticks([0, 128, 255])
    ax_c.set_xticklabels(["0", "2.5", "5.0 µm"])
    ax_c.set_yticks([0, 128, 255])
    ax_c.set_yticklabels(["0", "2.5", "5.0 µm"])
    ax_c.set_title(f"(c) Optimal Next Query (MI={mi_nats:.2f}, {frac_max:.0f}% max, {mult:.2f}×)", loc="left", fontsize=8.1, pad=6)

    # Right strip of Panel (c): 3 zoomed predicted winning patches (PPN autoscale)
    sub_th = gridspec.GridSpecFromSubplotSpec(3, 1, subplot_spec=sub_c[1], hspace=0.42)
    for ti, t in enumerate(GPT_TRACE_IDS):
        ax_t = fig.add_subplot(sub_th[ti])
        r_w, c_w = winners[t]["predicted_coord_rc"]
        patch_w = master[r_w : r_w + 20, c_w : c_w + 20]
        ax_t.imshow(norm01(patch_w), cmap="gray", vmin=0.0, vmax=1.0)
        wp = winners[t]["win_probability"]
        ax_t.set_title(f"{t} win ({r_w},{c_w}) P={wp:.2f}", fontsize=6.9, color=PALETTE[t], fontweight="bold", pad=2)
        ax_t.set_xticks([])
        ax_t.set_yticks([])
        for sp in ax_t.spines.values():
            sp.set_edgecolor(PALETTE[t])
            sp.set_linewidth(1.8)

    # --- Panel (d): Sequential Active BALD vs. Random Entropy Collapse ---
    ax_d = fig.add_subplot(gs[1, 1])
    seq = dd["sequential_active_vs_random_benchmarks"]
    bench_specs = [
        ("true_oracle_gpt_0_policy", "Oracle: gpt_0 policy", PALETTE["gpt_0"]),
        ("true_oracle_sim_3_domain_wall_policy", "Oracle: sim_3 (domain wall)", PALETTE["gpt_1"]),
        ("true_oracle_sim_5_anisotropy_policy", "Oracle: sim_5 (anisotropy)", PALETTE["gpt_2"]),
    ]
    max_h0 = 0.0
    thresh_75 = 0.0
    for bkey, blbl, col in bench_specs:
        bd = seq[bkey]
        act = np.array(bd["active_bald"]["posterior_entropy"], dtype=float)
        act_se = np.array(bd["active_bald_se"]["posterior_entropy"], dtype=float)
        rnd = np.array(bd["random"]["posterior_entropy"], dtype=float)
        qs = np.arange(len(act))
        max_h0 = max(max_h0, float(act[0]), float(rnd[0]))
        thresh_75 = float(bd["target_entropy_25pct_threshold"])
        ax_d.plot(qs, act, color=col, lw=2.0, marker="o", ms=4.0, label=f"{blbl} — Active BALD")
        ax_d.fill_between(qs, np.maximum(act - act_se, 0.0), act + act_se, color=col, alpha=0.14)
        ax_d.plot(qs, rnd, color=col, lw=1.3, ls="--", marker="s", ms=3.2, alpha=0.72, label=f"{blbl} — Random")

    ax_d.axhline(thresh_75, color="#555555", ls=":", lw=1.0, label=f"75% Entropy Drop ({thresh_75:.2f} nats)")
    ax_d.text(4.8, max_h0 * 0.28, "By Query 5:\n• 100.0% test oracle agreement\n• 26×–80× lower residual entropy\n• Within-trace MI: 3.3×–4.6× rand",
              fontsize=7.3, bbox=dict(facecolor="#F4F7FA", edgecolor="#CBD2D9", pad=4.0))
    ax_d.set_xlim(0, 10)
    ax_d.set_ylim(-0.05, max_h0 * 1.12)
    ax_d.set_xlabel("Sequential Prospective Queries Performed (10-Hypothesis Simulation)")
    ax_d.set_ylabel("Posterior Policy Entropy H(M | D_q) [nats]")
    ax_d.set_title("(d) Sequential Active BALD vs. Random Policy Identification", loc="left", pad=6)
    ax_d.spines["top"].set_visible(False)
    ax_d.spines["right"].set_visible(False)
    ax_d.legend(loc="upper right", frameon=True, framealpha=0.90, fontsize=6.6)

    _save_fig(fig, "fig4_pfm_physics_and_active_query")


def build_discovery_figures_if_ready() -> None:
    """Build Figure 2 (identifiability) & Figure 4 (DART-PFM physics + OED) once results/discovery/ exists."""
    if not DISCOVERY_DIR.exists() or not any(DISCOVERY_DIR.glob("*.json")):
        print("results/discovery/ not populated yet; skipping fig2 and fig4 until @discovery finishes.")
        return
    build_fig2_identifiability_and_ambiguity()
    build_fig4_pfm_physics_and_active_query()


def main() -> None:
    build_fig1_dgp_and_choices()
    build_fig3_policy_taxonomy_and_display_forensics()
    build_discovery_figures_if_ready()


if __name__ == "__main__":
    main()
