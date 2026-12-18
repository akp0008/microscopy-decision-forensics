#!/usr/bin/env python3
"""Programmatically generate and execute notebooks/decision_making_forensics.ipynb.

Uses nbformat + nbconvert to ensure every cell executes cleanly and reproducibly
against the verified local data/raw/, results/core/, results/discovery/, and figures/.
"""

from __future__ import annotations

from pathlib import Path
import subprocess
import sys

import nbformat as nbf

ROOT = Path(__file__).resolve().parents[1]
NB_PATH = ROOT / "notebooks" / "decision_making_forensics.ipynb"


def build_notebook() -> None:
    nb = nbf.v4.new_notebook()
    nb.metadata["kernelspec"] = {
        "display_name": "Python 3 (.venv)",
        "language": "python",
        "name": "python3",
    }

    cells = [
        nbf.v4.new_markdown_cell(
            """# Deciphering the Decision Logic of an Autonomous Microscopy AI Agent
**Microscopy Hackathon 3 — Challenge 1.3: Decision-Making Forensics**  
**Author:** Ayush Kumar Pandey, Department of Physics, Indian Institute of Technology Roorkee, India

---

### Executive Overview
This reproducible forensic notebook reverse-engineers the hidden decision logic of an autonomous GPT microscopy agent selecting measurement patches on a $5 \\times 5\\,\\mu\\text{m}$ DART-PFM ferroelectric scan (`scan_main_0000.ibw`, 6 channels, `19.61 nm/px`). Every metric and figure below is computed directly from verified outputs under strict anti-leakage protocols (`pytest tests/` passing 25/25).

**Key Findings:**
1. **Exact Data-Generating Process (DGP) & Statistical Evidence of Divergence:** All 20,000 candidate patches across all 10 official traces (`3 GPT + 7 simulated`; `simulated_decision_trace_7.pkl` is absent from the official Google Drive folder) register to `0.00 px` error onto globally `[0, 1]` min–max normalized `Amplitude2.T` ($\\max L_\\infty = 5.36 \\times 10^{-8}$). `gpt_0`, `gpt_1`, and all 7 simulated traces share the **exact same 100 candidate sets in exact order**. Under independent draws from a shared 20-way choice distribution, Cauchy–Schwarz bounds expected agreement at $\\ge 5.0/100$ (`9.74/100` under empirical pooled concentration); observing only **1/100** agreement provides strong statistical evidence against a shared stationary policy ($p = 0.0371$ vs. 5% floor; $p = 0.0005$ vs. pooled concentration; 3-GPT LRT $p = 0.0066$). Within individual GPT traces, there are **no observed preference cycles among recurring candidates** (`0` cycles vs. `99/118` pooled pairwise reversals, $p = 0.0040$) and **no detectable sequential history dependence** under chronological-permutation controls ($p = 0.18\\text{–}0.99$).
2. **Within-Trace Held-Out Prediction vs. Unseen-Policy Transfer (Full 20-Candidate Sets; 5.0% Random Baseline) & Post-Hoc Physical Associations:**
   - **Within-trace 5-fold CV (300 GPT decisions):** **38.0%** interpretable linear and **41.0%** Listwise GBDT mean Top-1 accuracy (`32.3%` linear full-20 accuracy under 0.00-px spatial splits), compared to **2.3%–3.7%** unseen-policy LOGO transfer (`10.7%–11.7%` with online within-trace history `<t`).
   - **`gpt_0` (Phase-Boundary/Trench Junctions):** 33.0% linear / **38.0%** GBDT Top-1 (**62.0%** Top-3, LL **1.95** MLP); post-hoc unseen `Phase2` switching gradients $z = +0.969\\sigma$ and low `Height` RMS ($z = -0.043\\sigma$).
   - **`gpt_1` (Smooth Plateaus + Candidate-Index Bias):** **35.0%** linear / **39.0%** MLP Top-1 (**66.0%** Top-3, **33.0%** 0-px spatial full-20; `Phase2` $z = -0.455\\sigma$); 200-trial slot shuffles detect candidate-index bias ($\\Delta\\text{LL} = +0.132$, $p = 0.005$), and pooled 300 GPT choices prefer indices `15–19` and `j mod 5 == 0` ($p = 0.0015$ vs. simulated $p = 0.9785$; visual layout undisclosed).
   - **`gpt_2` (High-Floor Periodic Anisotropic Stripe Domains):** **50.0%** linear / **50.0%** GBDT Top-1 (**80.0%** Top-3, LL **1.57**; `Amplitude2` min $z = +1.219\\sigma$, low `Phase2` variation $z = -0.797\\sigma$); per-patch autoscaled descriptors alone achieve **49.0%** full-20 accuracy under 0-px spatial splits and transfer at **53.0%** onto `sim_6`.
3. **Identifiability Geometry & Model-Simulated Prospective Queries:** Positive pairwise linear slack (`0.22–0.43` on `gpt_0..2` vs. `0.00` on `sim_0..2`) reflects departure from deterministic linearity in the 16-feature basis; Fisher spectra compress 16D descriptors to $d_{\\text{eff}} = 6.66, 4.76, 4.39$ ($\\sup \\overline{d}_{\\text{TV}} \\le 0.080$). Evaluated solely on **fitted models and synthetic oracles (actual GPT was not re-queried experimentally)**, a non-overlapping 20-patch prospective montage achieves **1.033 nats MI (`94.0%` of $\\ln 3$, `1.62×` random)** and **100% synthetic-oracle agreement by Query 5**."""
        ),
        nbf.v4.new_code_cell(
            """from pathlib import Path
import json
import numpy as np
import pandas as pd
from IPython.display import Image, Markdown, display

ROOT = Path.cwd().resolve()
if not (ROOT / "results" / "core").exists():
    ROOT = ROOT.parent
CORE = ROOT / "results" / "core"
DISC = ROOT / "results" / "discovery"
FIGS = ROOT / "figures"

print("Workspace root:", ROOT)
print("Core artifacts:", sorted(p.name for p in CORE.glob("*")))
print("Discovery artifacts:", sorted(p.name for p in DISC.glob("*")) if DISC.exists() else "pending")"""
        ),
        nbf.v4.new_markdown_cell("## 1. Phase 1: Data-Generating Process (DGP) & Exact 0.00-px Registration Audit"),
        nbf.v4.new_code_cell(
            """dgp = json.loads((CORE / "dgp_report.json").read_text())
print("AFM Scan:", dgp["afm_ibw"]["file"], "| shape:", dgp["afm_ibw"]["img_data_shape"],
      "| ScanSize:", dgp["afm_ibw"]["selected_note_fields"].get("ScanSize"), "m",
      "| Mode:", dgp["afm_ibw"]["selected_note_fields"].get("ImagingMode"))
print("Master channel match:", dgp["master_channel_identification"]["best_match"])
print("Normalization conclusion:", dgp["master_channel_identification"]["normalization_conclusion"])
print("Traces found:", dgp["cross_trace_sharing_and_overlap"]["n_traces_found"],
      "(missing vs starter notebook Cell 9:", dgp["cross_trace_sharing_and_overlap"]["missing_from_gdrive_vs_starter_notebook"], ")")

gpt_pairs = pd.DataFrame(dgp["cross_trace_sharing_and_overlap"]["gpt_pair_comparison"]).T
display(gpt_pairs[["exact_unique_patch_overlap", "same_step_idx_same_cand_order", "same_step_idx_same_chosen_patch"]])"""
        ),
        nbf.v4.new_markdown_cell("## 2. Phase 2: Quantitative Model Comparison, Ablations & 0.00-px Luce-IIA Spatial CV"),
        nbf.v4.new_code_cell(
            """df = pd.read_csv(CORE / "metrics_summary.csv")
# Headline table: 5-fold blocked OOF & LOGO pooled across key models
focus_models = [
    "uniform_random",
    "empirical_index_prior",
    "best_single_feature_raw",
    "simple_saliency",
    "cond_logit_l2_raw_full",
    "cond_logit_l2_ppn_full",
    "cond_logit_l2_raw_plus_ppn",
    "raw_plus_ppn_plus_history",
    "gbdt_listwise_raw_plus_ppn",
    "mlp_cond_raw_full",
    "mlp_cond_raw_plus_ppn",
]
sub5 = df[(df["split"] == "blocked_5fold") & (df["trace_id"].isin(["gpt_0", "gpt_1", "gpt_2"])) & (df["model"].isin(focus_models))]
piv_top1 = sub5.pivot_table(index="model", columns="trace_id", values="top1").reindex(focus_models) * 100
piv_ll = sub5.pivot_table(index="model", columns="trace_id", values="log_loss").reindex(focus_models)
logo = df[(df["split"] == "logo_gpt_pooled_300") & (df["model"].isin(focus_models))].set_index("model").reindex(focus_models)
sp20 = df[(df["split"] == "spatial_luce_iia_full20") & (df["trace_id"].isin(["gpt_0", "gpt_1", "gpt_2"])) & (df["model"].isin(focus_models))]
piv_sp = sp20.pivot_table(index="model", columns="trace_id", values="top1").reindex(focus_models) * 100

summary = pd.DataFrame({
    "LOGO Top-1 (%)": logo["top1"] * 100,
    "LOGO LL": logo["log_loss"],
    "gpt_0 Top-1 (%)": piv_top1["gpt_0"],
    "gpt_0 LL": piv_ll["gpt_0"],
    "gpt_1 Top-1 (%)": piv_top1["gpt_1"],
    "gpt_1 LL": piv_ll["gpt_1"],
    "gpt_2 Top-1 (%)": piv_top1["gpt_2"],
    "gpt_2 LL": piv_ll["gpt_2"],
    "3-GPT Mean 5F (%)": piv_top1.mean(axis=1),
    "3-GPT Mean 0px-Sp (%)": piv_sp.mean(axis=1),
}).round(2)
display(summary)"""
        ),
        nbf.v4.new_markdown_cell("## 3. Explicit Distilled Closed-Form Reward Equations & Candidate-Order Permutation Controls"),
        nbf.v4.new_code_cell(
            """display(Markdown((CORE / "explicit_reward_equations.md").read_text()))"""
        ),
        nbf.v4.new_code_cell(
            """perm = json.loads((CORE / "permutation_controls.json").read_text())
perm_rows = []
for tid, v in perm.items():
    perm_rows.append({
        "trace": tid,
        "content_equiv_max_diff": v["content_only_equivariance_max_ll_diff"],
        "index_only_orig_LL": round(v["index_only_orig"]["log_loss"], 4),
        "index_only_perm_LL": round(v["index_only_permuted"]["log_loss_mean"], 4),
        "index_only_p": v["index_only_permuted"]["p_val_orig_ll_better"],
        "content+idx_delta_LL": round(v["content_plus_index_permuted"]["delta_ll_when_index_broken"], 4),
        "content+idx_p": v["content_plus_index_permuted"]["p_val_orig_ll_better"],
    })
display(pd.DataFrame(perm_rows))"""
        ),
        nbf.v4.new_markdown_cell("## 4. Publication Figures: DGP Registration, Policy Taxonomy & Display Forensics"),
        nbf.v4.new_code_cell(
            """for fig_name in [
    "fig1_dgp_and_choices.png",
    "fig2_identifiability_and_ambiguity.png",
    "fig3_policy_taxonomy_and_display_forensics.png",
    "fig4_pfm_physics_and_active_query.png",
]:
    fp = FIGS / fig_name
    if fp.exists():
        print(f"--- {fig_name} ---")
        display(Image(filename=str(fp), width=950))
    else:
        print(f"[Not yet generated: {fig_name}]")"""
        ),
        nbf.v4.new_markdown_cell("## 5. Scientific Discovery Summary (Reward Identifiability, DART-PFM Multi-Channel Oracle & Active Query OED)"),
        nbf.v4.new_code_cell(
            """da = json.loads((DISC / "direction_a_identifiability.json").read_text())["per_trace"]
db = json.loads((DISC / "direction_b_consistency_and_laws.json").read_text())
dc = json.loads((DISC / "direction_c_display_vs_science.json").read_text())
dd = json.loads((DISC / "direction_d_active_query.json").read_text())

disc_rows = []
for tid in ["gpt_0", "gpt_1", "gpt_2"]:
    fs = da[tid]["fisher_spectrum"]
    cb = da[tid]["coordinate_bounds_95pct_profile"]
    pi = da[tid]["predictive_invariance"]
    rp = db["revealed_preference_per_trace"][tid]
    ora = dc["post_hoc_multichannel_dart_pfm_oracle"][tid]["channel_signatures"]
    sh = dc["shapley_deviance_partition_per_trace"][tid]["shapley_logloss_reduction_nats"]
    disc_rows.append({
        "trace": tid,
        "Farkas_Vpair": round(da[tid]["polyhedral_cone"]["farkas_pairwise_conflict_index"], 4),
        "Fisher_kappa": round(fs["condition_number"], 1),
        "Fisher_d_eff": round(fs["participation_ratio_dim"], 2),
        "Sign_Ambig_of_16": cb["n_sign_ambiguous"],
        "Max_dBeta_pct": round(pi["max_relative_l2_shift"] * 100, 1),
        "Sup_dTV": round(pi["sup_mean_tv_in"], 3),
        "SARP_2cycles": rp["exact_patch_graph"]["observed"]["n_warp_2cycles"],
        "HM_efficiency": rp["exact_patch_graph"]["observed"]["houtman_maks_acyclic_efficiency"],
        "Phase2_z": round(ora["phase2_circular_dispersion"]["mean_within_set_z"], 3),
        "Height_z": round(ora["height_roughness_nm"]["mean_within_set_z"], 3),
        "Amp2_min_z": round(ora["amp2_min_floor_pm"]["mean_within_set_z"], 3),
        "Shapley_Morph_nats": round(sh["afm_physical_morphology"], 3),
    })
display(pd.DataFrame(disc_rows))

q3 = dd["prospective_montage_separating_3_gpt_policies"]
print(f"Prospective 3-GPT BALD Montage: MI = {q3['optimal_query_metrics']['bald_mutual_information_nats']:.4f} nats "
      f"({q3['fraction_of_theoretical_max_achieved']*100:.1f}% of ln 3 = {q3['theoretical_upper_bound_nats']:.4f}; "
      f"{q3['information_gain_multiplier_vs_random']:.2f}x random)")
print("Disjoint predicted winners:", {k: v["predicted_coord_rc"] for k, v in q3["per_hypothesis_predicted_winners"].items()})"""
        ),
    ]

    nb["cells"] = cells
    NB_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(NB_PATH, "w") as f:
        nbf.write(nb, f)
    print(f"Wrote notebook template to {NB_PATH}")

    # Execute notebook in place via python -m nbconvert (avoids system PATH jupyter-nbconvert collision)
    cmd = [
        sys.executable,
        "-m",
        "nbconvert",
        "--to",
        "notebook",
        "--execute",
        "--inplace",
        "--ExecutePreprocessor.timeout=120",
        str(NB_PATH),
    ]
    res = subprocess.run(cmd, cwd=str(ROOT))
    if res.returncode != 0:
        raise RuntimeError(f"Notebook execution failed with code {res.returncode}")
    print(f"Successfully executed {NB_PATH} with all outputs captured.")


if __name__ == "__main__":
    build_notebook()
