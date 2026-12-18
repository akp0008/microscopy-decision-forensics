# Independent Adversarial Verification, Leakage Audit & Reproducibility Sign-Off Report
**Microscopy Hackathon 3 — Challenge 1.3: Decision-Making Forensics**  
**Author:** Ayush Kumar Pandey, Department of Physics, Indian Institute of Technology Roorkee, India

---

## 1. Final Executive Sign-Off Status (`100% PASSED`)
| Audit Component | Verification Artifact | Status | Summary |
|---|---|---|---|
| **Official Docs & Raw DGP Integrity** | `tests/test_dgp_integrity.py` (6/6 tests) | **PASSED** | All 10 raw traces (`gpt_0..2`, `sim_0..6`, 20,000 patches) & `scan_main_0000.ibw` independently registered (`0.00 px` error, global `[0,1]` norm on `Amplitude2.T`, `max L_inf = 5.36e-8`). |
| **5 Ground-Truth Synthetic Controls** | `verification/known_reward_controls.py` | **PASSED (5/5)** | Verified on real 20-patch AFM candidate sets: sparse linear (`cos = 0.9968`), pure display bias (`r = 0.9506`, content false-positive gain `-0.028`), contextual outlier (`+1.242` nats), causal history novelty (`+1.656` nats), collinear identifiability (`cond = 34,225`, TV `< 0.047`). |
| **Static, Runtime, Discovery & Compliance Pytest Suite** | `tests/test_no_leakage.py` (19/19 tests) | **PASSED (25/25 total)** | Zero target/score/position/hidden-channel leakage; exact candidate-permutation equivariance (`<= 6.66e-16`); test-fold perturbation invariance; `0.00 px` spatial overlap verified across both `src/forensics/` and `src/discovery/`; live schema & numeric assertions on all `results/core/`, `results/discovery/`, `submission/`, and `.gitignore` deliverables. |
| **Bit-Level Independent Reproduction** | `verification/independent_reproduction.py` | **PASSED** | Independent zero-`src/`-import solver reproduces 5-fold OOF conditional logit probabilities to `max |p_ind - p_impl| <= 7.91e-6` across all 300 GPT decisions, profile identifiability bounds to 4 decimal places, Farkas rationalizability (`V_pair* = 0.0` on `sim_0..2`), SARP acyclicity (`0` within-trace cycles vs `99/118` pooled), `4x5` row/col counts, and post-hoc 6-channel DART-PFM `Phase2`/`Amplitude2`/`Height`/`Frequency` z-scores. |
| **Phase 3 Deliverables, Visual Layout & One-Command Pipeline** | `run_all.py`, `figures/fig1..4`, `submission/*`, `notebooks/*` | **PASSED (SIGN-OFF)** | Visually inspected all 4 publication figures (`fig1..4` `.pdf`/`.png`) and all rendered PDF pages (`summary_report.pdf` [2 pages], `presentation_slides.pdf` [4 16:9 slides], `mathematical_methodology.pdf` [1 page]): 0 text overlaps, 0 clipped labels, 0 tofu glyphs; `video_narration_script.md` (`256` spoken words = `109.7s` @ `140 WPM`); executed notebook (`13` cells, `4` embedded figures, `0` errors); `.gitignore` excludes `data/raw/`, `*.ibw`, `*.pkl`. |

---

## 2. Independent DGP & Structural Findings Verified From Scratch
1. **File Inventory & Schema:** Official Drive dataset contains `scan_main_0000.ibw` (`256x256x6` float32 DART-PFM scan, `5x5 um`, `19.6078 nm/px`) + **3 GPT traces** (`gpt_0..2`) + **7 simulated traces** (`sim_0..6`; `simulated_decision_trace_7.pkl` listed in starter notebook Cell 9 is absent in Drive, matching Cell 19 of `llm_decision_making.ipynb`). Every trace has 100 0-based steps (`0..99`), 20 `20x20` float32 patches/step, 0-based `selected_candidate in [0..19]`, and `selected_patch == patches[selected_candidate]` with `max abs diff = 0.0` across all 1,000 steps. `score` is absent in GPT traces and identically `1.0` in all 7 simulated traces.
2. **Exact Spatial Registration & Global Scaling:** Independent sliding-window L2 registration onto `img_data[2].T` (`Amplitude2` transposed) under global `[0, 1]` min-max scaling matches 100% of all 3,865 unique patches (20,000 patch instances) with `max L_inf = 5.36e-8` (vs `> 0.90` under per-patch scaling) and `position == (col + 10, row + 10)` with `0.00 px` error across all 1,000 decisions.
3. **Cross-Trace Sharing, Cauchy–Schwarz Heterogeneity & SARP Acyclicity:**
   - `gpt_0`, `gpt_1`, and `sim_0..6` share the **exact same 100 ordered candidate sets** (`1,968` unique patches); `gpt_2` shares `0/100` sets (`68` exact patch overlaps out of `1,965` unique patches).
   - On identical candidate sets, `gpt_0` and `gpt_1` agree **1/100** times (`1.0% < 5.0%` Cauchy–Schwarz floor: exact binomial `p = 0.0371`, pooled Herfindahl `p = 0.0005`; 3-GPT LRT `494.67`, permutation `p = 0.0066`).
   - Within each individual GPT trace, both exact-patch (`31, 31, 35` recurring patches) and `4x4 px` spatial-overlap graphs are **100% SARP-acyclic (`0` WARP 2-cycles, `0` transitive k-cycles, Houtman–Maks `1.0000`)**, whereas pooling `gpt_0+1+2` induces **99 WARP 2-cycles across 118 repeated pairs (`p = 0.0040`)**.
4. **Disclosure Guardrails Enforced Across All Deliverables:** Neither `Introduction.md` nor `llm_decision_making.ipynb` discloses the GPT prompt text, visual montage layout shown to GPT, or simulated ground-truth objectives; every report, slide, figure caption, and doc maintains strict epistemic separation between observed data and empirical revealed-preference inference.

---

## 3. Side-by-Side Independent Numerical Reproduction Table
| Metric / Finding | `@implementation` / `@discovery` | `@verifier` Independent Solver | Max Discrepancy | Status |
|---|---:|---:|---:|---|
| `gpt_0` 5F OOF CondLogit L2 (Raw 66f) Top-1 / MRR / LL | `33.0%` / `0.5167` / `2.0928` | `33.0%` / `0.5167` / `2.0928` | `max |Δp| = 7.91e-6` | **EXACT MATCH** |
| `gpt_1` 5F OOF CondLogit L2 (Raw 66f) Top-1 / MRR / LL | `31.0%` / `0.4920` / `2.4121` | `31.0%` / `0.4920` / `2.4121` | `max |Δp| = 3.72e-6` | **EXACT MATCH** |
| `gpt_2` 5F OOF CondLogit L2 (Raw 66f) Top-1 / MRR / LL | `50.0%` / `0.6637` / `1.6575` | `50.0%` / `0.6637` / `1.6575` | `max |Δp| = 1.72e-6` | **EXACT MATCH** |
| Content-only slot-permutation drift | `<= 6.66e-16` | `<= 4.44e-16` | `0.0` (machine eps) | **EXACT MATCH** |
| Luce-IIA 4-quadrant spatial CV train/test pixel overlap | `0 px` (all 40 folds + discovery) | `0 px` (verified all candidate pairs) | `0 px` | **EXACT MATCH** |
| Cauchy–Schwarz `gpt_0` vs `gpt_1` identical-set agreement | `1/100` (`p = 0.03708` vs `5.0`) | `1/100` (`p = 0.03708` vs `5.0`) | `0.0` | **EXACT MATCH** |
| Within-trace vs Pooled GPT exact-patch WARP 2-cycles | `0, 0, 0` vs `99 / 118` | `0, 0, 0` vs `99 / 118` | `0` | **EXACT MATCH** |
| Pooled GPT `4x5` row `[56,60,82,102]` & col `[82,56,54,55,53]` | `chi2 = 18.19` (`p = 0.000403`), `10.17` (`p = 0.0377`) | `chi2 = 18.19` (`p = 0.000403`), `10.17` (`p = 0.0377`) | `0.0` | **EXACT MATCH** |
| Post-hoc `Phase2` circular dispersion `z` (`gpt_0 / 1 / 2`) | `+0.969` / `-0.455` / `-0.797` | `+0.969` / `-0.455` / `-0.797` | `< 1e-4` | **EXACT MATCH** |
| Post-hoc `Amplitude2` floor & `Height` std `z` (`gpt_0 / 2`) | `-0.405, -0.043` / `+1.219, -0.404` | `-0.405, -0.043` / `+1.219, -0.404` | `< 1e-4` | **EXACT MATCH** |
| Direction A 95% profile bounds & `sim_0..2` Farkas `V_pair*` | `[0.9794, 1.3894]`, `V_pair* = 0.0000` | `[0.9794, 1.3894]`, `V_pair* = 0.0000` | `< 1e-4` | **EXACT MATCH** |

---

## 4. Complete Log of Adversarial Bugs & Deliverable Discrepancies Caught & Resolved
1. **[RESOLVED] BUG-01 (`src/forensics/features.py`):** Display-slot tie-breaking leakage in `mode="rank"` via `mergesort` -> fixed via tie-averaged `scipy.stats.rankdata(..., method="average")`.
2. **[RESOLVED] BUG-02 (`src/forensics/models.py`):** Global unsupervised VIF pruning across folds -> moved exact `(R^{-1})_{jj}` VIF pruning strictly inside each training fold (`prune_vif_in_fold=True`).
3. **[RESOLVED] BUG-03 (`src/forensics/evaluation.py`):** Naive selected-center spatial split overlap & outcome-selection bias -> replaced with `0.00 px`-overlap Luce-IIA regional candidate-subpool 4-quadrant spatial CV.
4. **[RESOLVED] BUG-04 (`src/discovery/preference_consistency.py`):** Up to 190-px (47.5%) boundary patch overlap + hardcoded `0` in `evaluate_buffered_spatial_quadrant_cv` -> fixed via `half = 0.5 * patch_size_px` buffer + explicit pairwise pixel-overlap assertion (`max_bbox_overlap_px == 0`) & locked down by `test_discovery_spatial_quadrant_cv_zero_pixel_overlap`.
5. **[RESOLVED] BUG-05 (`src/discovery/run_discovery.py`):** Pre-standardized tensor in Direction A inner 5-fold L2 tuning -> fixed to fold-specific `mu_tm, sd_tm` strictly on `Phi_raw[tm]`.
6. **[RESOLVED] DOC-01..04 (`submission/*`, `figures/fig3`, `docs/theory_and_discoveries.md`, `run_all.py`):** Eliminated Unicode `U+0303` tofu boxes in `mathematical_methodology.pdf`, removed cross-model table/figure row splicing (`Cond. MLP` and `Online Self-Adapt`), fixed Slide 2 box bottom clearance, synced post-BUG-05 decimals in `docs/theory_and_discoveries.md`, wired `scripts/build_notebook.py` into `run_all.py`, and synced `25/25` passing `pytest` checks across every document.
