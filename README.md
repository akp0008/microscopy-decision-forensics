# Decision-Making Forensics for Autonomous Microscopy AI Agents

**Microscopy Hackathon 3 — Challenge 1.3: Decision-Making Forensics**  
**Author:** Ayush Kumar Pandey, Department of Physics, Indian Institute of Technology Roorkee, India

---

## Overview

Can we reverse-engineer what an autonomous microscopy AI agent (GPT) values purely from its recorded measurement selections? Using a $5 \times 5\,\mu\text{m}$ DART-PFM ferroelectric scan (`scan_main_0000.ibw`, 6 channels, `19.61 nm/px`) and 10 recorded decision traces (3 GPT + 7 simulated), we combine exact template registration, physics-informed AFM morphology descriptors, per-patch rendering forensics, Plackett–Luce conditional-logit & listwise GBDT/MLP inference, unbiased zero-pixel-overlap Luce-IIA spatial cross-validation, reward identifiability geometry, post-hoc 6-channel DART-PFM physical validation, and prospective BALD active-query design.

### Headline Verified Findings

1. **Exact 0.00-px DGP Registration & Dataset Audit:** All 20,000 `20×20` candidate patches (`392 nm`) across all 10 official traces (`gpt_0..2`, `sim_0..6`; `simulated_decision_trace_7.pkl` listed in starter notebook Cell 9 is absent from the official Google Drive folder) match globally `[0, 1]` min–max normalized `Amplitude2.T` ($\min\text{NCC} = 0.999999999998$, $\max L_\infty = 5.36 \times 10^{-8}$), with exact `(col+10, row+10)` centers (`0.00 px` error) and exact `selected_patch == patches[selected_candidate]` across all 1,000 zero-based steps.
2. **Cauchy–Schwarz Refutation, SARP Acyclicity & Stationarity:** `gpt_0`, `gpt_1`, and all 7 simulated traces share the **exact same 100 candidate sets in identical order**, yet `gpt_0` and `gpt_1` agree only **1/100** times ($p = 0.0371$ vs. 5% Cauchy–Schwarz floor; $p = 0.0005$ vs. `9.74` pooled Herfindahl expectation; 3-GPT LRT `494.67`, $p = 0.0066$). Within each individual GPT trace, revealed-preference graphs are **100% SARP-acyclic (`0` cycles, Houtman–Maks `1.0000`)** and memoryless (`time-shuffle p = 0.18–0.99`), whereas pooling creates **99 WARP 2-cycles / 118 pairs ($p = 0.0040$)** and pooled LOGO collapses to **2.3%–3.7%** Top-1. `Online Self-Adapt (<t)` (`LOGO 2.3% -> 10.7%`, LL `3.05`; `Raw+Hist 11.7%`) operates as an **online empirical-Bayes identifier of each static trace persona**.
3. **Three Distinct Ferroelectric PFM Policies (38%–50% OOF Top-1; 62%–80% Top-3; up to 10× Random):**
   - **`gpt_0` — Global-Scale $180^\circ$ Ferroelectric Domain-Wall Junctions:** **33.0%** linear Raw / **38.0%** Listwise GBDT Top-1 (**62.0%** Top-3, LL **1.95** MLP); strictly post-hoc hidden `Phase2` switching confirms genuine $180^\circ$ walls ($z = +0.969\sigma$, $p < 10^{-11}$) with zero `Height` roughness crosstalk ($z = -0.043\sigma$); stripping global scale via `PPN` drops spatial Top-1 from `19%` to `11%`.
   - **`gpt_1` — Smooth Single-Domain Plateaus + Display-Slot Bias:** **35.0%** linear Raw+PPN / **39.0%** MLP Top-1 (**66.0%** Top-3, **33.0%** 0.00-px spatial; `Phase2` $z = -0.455\sigma$); 200-trial slot-permutation isolates statistically significant display-order bias uniquely in `gpt_1` ($\Delta\text{LL} = +0.132$, $p = 0.005$), contributing to the pooled 300-choice 4×5 row/Col-0 imprint (`[56, 60, 82, 102]`, joint MC $p = 0.0015$ vs. simulated $p = 0.9785$; layout undisclosed in official docs).
   - **`gpt_2` — Scale-Invariant Single-Polarization Periodic Stripe Interiors:** **50.0%** linear (5-term closed-form & full) / **50.0%** GBDT Top-1 (**80.0%** Top-3, LL **1.57**, **-47.6%** vs. random; `Amplitude2` floor $z = +1.219\sigma$, `Phase2` $z = -0.797\sigma$, `Freq` std $z = -0.692\sigma$); `PPN`-only features hit **49.0%** on 0.00-px spatial holdout (**75.0%** subpool-IIA) and transfer at **53.0%** Top-1 onto simulated benchmark `sim_6` (`sim_6 -> gpt_2`: **39.0%**, $\beta$ cos `+0.41`).
   - **3-GPT Mean (300 OOF decisions):** **38.0%** linear Raw+PPN / **41.0%** Listwise GBDT (**8.2×** random `5.0%`), and **32.3%** mean Top-1 under strict **0.00-px Luce-IIA spatial CV**.
4. **Identifiability Geometry & Prospective BALD Active Query Design:** Farkas dual LP proves `sim_0..2` are 100% linearly rationalizable (`0.0000`) vs. `gpt_0..2` (`0.22–0.43`); Fisher spectra compress 16D features to $d_{\text{eff}} = 6.66, 4.76, 4.39$ ($\kappa = 321\text{–}973$), with 9/16–13/16 sign-ambiguous profile coordinates yet $\sup\overline{d}_{\text{TV}} \le 0.080$ under 36%–68% boundary shifts. Synthesizing a non-overlapping 20-patch `Amplitude2` montage achieves **1.0330 nats BALD MI (`94.0%` of $\ln 3$; `1.62×` random)** steering `gpt_0..2` onto disjoint scan coordinates `(138, 48)`, `(42, 144)`, `(210, 54)` and reaching **100.0% test oracle agreement by Query 5** (`26×–80×` lower residual entropy).

---

## Repository Structure

```text
.
├── run_all.py                             # One-command reproducible end-to-end pipeline
├── requirements.txt                       # Python dependencies
├── scripts/
│   ├── download_data.py                   # Automated Google Drive dataset fetcher & integrity checker
│   ├── fetch_official_docs.py             # Official Challenge 1.3 instructions/notebook fetcher
│   ├── build_notebook.py                  # Generates & executes notebooks/decision_making_forensics.ipynb
│   └── build_submission_docs.py           # Builds 2-page PDF summary, 4 slides, 100-110s script, math PDF
├── src/
│   ├── forensics/                         # DGP audit, 66+62 AFM features, splits, models, 4 publication figures
│   └── discovery/                         # Identifiability, SARP/consistency, 6-ch PFM oracle, BALD OED
├── notebooks/
│   └── decision_making_forensics.ipynb    # Executed showcase notebook with all 4 figures & tables
├── results/
│   ├── core/                              # JSON/CSV/NPZ metrics, OOF predictions, explicit reward equations
│   └── discovery/                         # 6 structured discovery JSON artifacts
├── figures/                               # fig1..fig4 in both vector .pdf and 300-DPI .png
├── submission/                            # 2p summary_report.pdf, 4 presentation_slides.pdf/.pptx, video script, math PDF
├── docs/
│   └── theory_and_discoveries.md          # Complete theoretical derivations & empirical discoveries
├── tests/                                 # Automated anti-leakage, DGP, discovery & compliance pytest suite (25/25)
└── verification/                          # Independent from-scratch reproduction & adversarial audit report
```

*(Raw official dataset files in `data/raw/` — `*.ibw` and `*.pkl` — are intentionally excluded from git via `.gitignore` and automatically downloaded via `scripts/download_data.py`.)*

---

## Quickstart & One-Command Reproduction

```bash
# 1. Create Python 3.12 environment and install dependencies
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt

# 2. Download & verify the official Challenge 1.3 dataset into data/raw/
.venv/bin/python scripts/download_data.py

# 3. Run the complete end-to-end pipeline + independent verification suite
.venv/bin/python run_all.py --run-tests
```

To regenerate tables, figures, executed notebook, and submission documents quickly from cached modeling & discovery outputs:
```bash
.venv/bin/python run_all.py --figures-only --run-tests
```

---

## Verification & Anti-Leakage Guarantees

Independently audited via `pytest tests/` (**25/25 tests passing**) and `verification/independent_reproduction.py`:
- Zero access to `selected_patch`, `selected_candidate`, `position`, `score`, or hidden `.ibw` channels (`Height`, `Phase1/2`, `Frequency`) during prediction.
- Strict in-fold standardization, `(R^{-1})_{jj}` VIF pruning, and inner-CV hyperparameter tuning.
- Machine-precision slot-permutation equivariance (`<= 6.66e-16` log-loss drift) and exact tie-invariant rank metrics.
- Verified `0.00 px` overlap across all training candidates vs. held-out quadrants in Luce-IIA spatial CV.
