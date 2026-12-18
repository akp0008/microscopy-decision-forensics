# Decision-Making Forensics for Autonomous Microscopy AI Agents

**Microscopy Hackathon 3 — Challenge 1.3: Decision-Making Forensics**  
**Author:** Ayush Kumar Pandey, Department of Physics, Indian Institute of Technology Roorkee, India

---

## Overview

Can we reverse-engineer what an autonomous microscopy AI agent (GPT) values purely from its recorded measurement selections? Using a $5 \times 5\,\mu\text{m}$ DART-PFM ferroelectric scan (`scan_main_0000.ibw`, 6 channels, `19.61 nm/px`) and 10 recorded decision traces (3 GPT + 7 simulated), we combine exact template registration, physics-informed AFM descriptors, per-patch autoscaling sensitivity tests, Plackett–Luce linear choice & listwise GBDT/MLP models, zero-pixel-overlap spatial cross-validation, reward identifiability geometry, post-hoc co-registered multi-channel associations, and model-simulated prospective query design.

### Headline Verified Findings

1. **Exact 0.00-px Registration & Dataset Audit:** All 20,000 `20×20` candidate patches (`392 nm`) across all 10 official traces (`gpt_0..2`, `sim_0..6`; `simulated_decision_trace_7.pkl` listed in starter notebook Cell 9 is absent from the official Google Drive folder) match globally `[0, 1]` min–max normalized `Amplitude2.T` ($\min\text{NCC} = 0.999999999998$, $\max L_\infty = 5.36 \times 10^{-8}$), with exact `(col+10, row+10)` centers (`0.00 px` error) and exact `selected_patch == patches[selected_candidate]` across all 1,000 zero-based steps.
2. **Statistical Evidence of Inter-Trace Divergence & Consistency Controls:** `gpt_0`, `gpt_1`, and all 7 simulated traces share the **exact same 100 candidate sets in identical order**. Under the null assumption of independent draws from a shared 20-way choice distribution, Cauchy–Schwarz bounds expected agreement at $\ge 5.0/100$ (`9.74/100` under empirical pooled concentration). Observing only **1/100** agreement does not mathematically disprove a shared stochastic policy, but provides strong statistical evidence against it ($p = 0.0371$ vs. 5% floor; $p = 0.0005$ vs. pooled concentration; 3-GPT permutation LRT `494.67`, $p = 0.0066$). Within individual GPT traces, there are **no observed preference cycles among recurring candidates** (`0` cycles on exact-patch and `4×4 px` overlap graphs vs. `99/118` pairwise reversals when pooled, $p = 0.0040$), and chronological-permutation controls find **no detectable sequential history dependence** ($p = 0.18\text{–}0.99$).
3. **Within-Trace Held-Out Prediction vs. Unseen-Policy Transfer (Full 20-Candidate Sets; 5.0% Random Baseline):**
   - **Within-trace 5-fold CV (300 GPT decisions):** **38.0%** mean Top-1 for our interpretable linear choice model (`Global+Autoscale`) and **41.0%** for Listwise GBDT (`gpt_0`: **38.0%**, LL `1.95` MLP; `gpt_1`: **35.0%** linear/GBDT to **39.0%** MLP; `gpt_2`: **50.0%** linear/GBDT, **80.0%** Top-3, LL `1.57`).
   - **Zero-pixel-overlap 4-quadrant spatial CV (full 20-candidate sets):** **32.3%** mean linear Top-1 (**49.0%** on `gpt_2` using per-patch autoscaled features alone).
   - **Unseen-policy cross-trace transfer (LOGO):** Collapses to **2.3%–3.7%** Top-1; online within-trace history (`<t`) reaches **10.7%–11.7%** by adapting to the active trace's static preference regime.
   - **Simulated benchmarks (`sim_0..6`, undisclosed ground truths):** Distilled 5-term utilities achieve **56%–94%** within-trace Top-1, with zero-shot transfer `gpt_2 -> sim_6` at **53.0%** (`sim_6 -> gpt_2`: **39.0%**).
4. **Post-Hoc Co-Registered Physical Associations & Candidate-Index Bias:**
   - Co-registered hidden channels (`Phase2`, `Height`, `Frequency`, strictly excluded from prediction) show empirical physical associations without establishing internal agent intent or excluding all topographic crosstalk: `gpt_0` selections associate with strong `Phase2` switching gradients ($z = +0.97\sigma$) and low `Height` RMS ($z = -0.04\sigma$), consistent with PFM phase-boundary/trench junctions; `gpt_1` associates with smooth low-variance plateaus (`Phase2` $z = -0.46\sigma$); `gpt_2` associates with high-floor periodic anisotropic `Amplitude2` stripe domains (`Amplitude2` min $z = +1.22\sigma$, low `Phase2` variation $z = -0.80\sigma$).
   - Because official docs do not disclose the visual layout shown to GPT, slot effects are framed strictly as **candidate-index bias**: 200-trial slot shuffling isolates index bias uniquely in `gpt_1` ($\Delta\text{LL} = +0.132$, $p = 0.005$), and pooled 300 GPT choices prefer indices `15–19` (`102/300`) and `j mod 5 == 0` (`82/300`, $p = 0.0015$ vs. simulated $p = 0.9785$; a 4×5 row/column mapping is strictly conditional on *if* a row-major 4×5 grid were used).
5. **Identifiability Geometry & Model-Simulated Prospective Query Design:** Positive linear-feasibility slack (`0.22–0.43` on `gpt_0..2` vs. `0.00` on `sim_0..2`) reflects departure from deterministic linearity in the 16-feature basis (nonlinearity, context, omitted features, or choice noise). Fisher spectra compress 16D descriptors to $d_{\text{eff}} = 6.66, 4.76, 4.39$, leaving 9/16–13/16 profile bounds sign-ambiguous while choice distributions shift by $\le 0.080$ TV under 36%–68% parameter shifts. Evaluated solely with **fitted models and simulated synthetic oracles (actual GPT was not re-queried experimentally)**, a non-overlapping 20-patch montage reaches `1.033` nats mutual information (`94.0%` of $\ln 3$; `1.62×` random) and `100%` synthetic-oracle agreement by Query 5.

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
│   └── build_submission_docs.py           # Builds 2-page PDF summary, 4 slides, 190-210w script, math PDF
├── src/
│   ├── forensics/                         # DGP audit, 66+62 AFM features, splits, models, 4 publication figures
│   └── discovery/                         # Identifiability, consistency, co-registered PFM channels, active query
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
- Verified `0.00 px` overlap across all training candidates vs. held-out quadrants in 4-quadrant spatial CV.
