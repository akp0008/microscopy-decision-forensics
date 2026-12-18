# Independent Adversarial Verification, Leakage Audit & Reproducibility Sign-Off Report
**Microscopy Hackathon 3 — Challenge 1.3: Decision-Making Forensics**  
**Author:** Ayush Kumar Pandey, Department of Physics, Indian Institute of Technology Roorkee, India

---

## 1. Final Executive Sign-Off Status (`100% PASSED`)
| Audit Component | Verification Artifact | Status | Summary |
|---|---|---|---|
| **Official Docs & Raw DGP Integrity** | `tests/test_dgp_integrity.py` (6/6 tests) | **PASSED** | All 10 raw traces (`gpt_0..2`, `sim_0..6`, 20,000 patches) & `scan_main_0000.ibw` independently registered (`0.00 px` error, global `[0,1]` norm on `Amplitude2.T`, `max L_inf = 5.36e-8`). |
| **5 Ground-Truth Synthetic Controls** | `verification/known_reward_controls.py` | **PASSED (5/5)** | Verified on real 20-patch AFM candidate sets: sparse linear (`cos = 0.9968`), pure display-index bias (`r = 0.9506`, content false-positive gain `-0.028`), contextual outlier (`+1.242` nats), causal history novelty (`+1.656` nats), collinear identifiability (`cond = 34,225`, TV `< 0.047`). |
| **Static, Runtime, Discovery & Precision Pytest Suite** | `tests/test_no_leakage.py` (19/19 tests) | **PASSED (25/25 total)** | Zero target/score/position/hidden-channel leakage; exact candidate-permutation equivariance (`<= 6.66e-16`); test-fold perturbation invariance; `0.00 px` spatial overlap across both `src/forensics/` and `src/discovery/`; strict `190–210` word narration & scientific precision checks across deliverables. |
| **Bit-Level Independent Reproduction** | `verification/independent_reproduction.py` | **PASSED** | Independent zero-`src/`-import solver reproduces within-trace 5-fold conditional-logit probabilities to `max |p_ind - p_impl| <= 7.91e-6` across all 300 GPT decisions, profile identifiability bounds to `< 1e-4`, pairwise linear slack (`0.0000` on `sim_0..2` vs `0.22–0.43` departure from deterministic linearity in the 16-feature basis on `gpt_0..2`), preference-cycle counts, candidate-index bias statistics, and post-hoc co-registered 6-channel DART-PFM physical associations. |
| **Phase 3 Deliverables, Visual Layout & One-Command Pipeline** | `run_all.py`, `figures/fig1..4`, `submission/*`, `notebooks/*` | **PASSED (SIGN-OFF)** | Visually inspected all 4 publication figures (`fig1..4` `.pdf`/`.png`) and all rendered PDF pages (`summary_report.pdf` [<= 2 pages], `presentation_slides.pdf` [4 16:9 slides], `mathematical_methodology.pdf` [1 page]); `video_narration_script.md` (`190–210` spoken words, jargon-free); executed notebook; `.gitignore` excludes `data/raw/`, `*.ibw`, `*.pkl`. |

---

## 2. Scientifically Calibrated Findings Verified From Scratch
1. **File Inventory & Exact Registration:** Official Drive dataset contains `scan_main_0000.ibw` (`256x256x6` float32 DART-PFM scan, `5x5 um`, `19.6078 nm/px`) + **3 GPT traces** (`gpt_0..2`) + **7 simulated traces** (`sim_0..6`; `simulated_decision_trace_7.pkl` in starter notebook Cell 9 is absent in Drive, matching Cell 19). Every trace has 100 0-based steps (`0..99`), 20 `20x20` float32 patches/step, 0-based `selected_candidate in [0..19]`, and `selected_patch == patches[selected_candidate]` (`max diff = 0.0`). Independent sliding-window registration onto globally `[0, 1]` min-max normalized `Amplitude2.T` matches 100% of all 3,865 unique patches (20,000 instances) with `max L_inf = 5.36e-8` and `position == (col + 10, row + 10)` (`0.00 px` error).
2. **Statistical Evidence Against a Single Shared GPT Policy (Cauchy–Schwarz Expectation Bound & LRT):**
   - `gpt_0`, `gpt_1`, and `sim_0..6` share the **exact same 100 ordered candidate sets** (`1,968` unique patches); `gpt_2` uses 100 distinct sets (`68` exact patch overlaps).
   - Under the null hypothesis of independent draws from a single shared 20-way choice distribution $p_t$, Cauchy–Schwarz bounds *expected* agreement at $\mathbb{E}[A] = \sum_t \sum_j p_{t,j}^2 \ge 5.0/100$ (and `9.74/100` under the fitted pooled policy's concentration). Observing **1/100** agreement between `gpt_0` and `gpt_1` provides strong statistical evidence against a shared trace-invariant distribution (`p = 0.0371` vs the 5% uniform floor; `p = 0.0005` vs pooled concentration; 3-trace permutation LRT `p = 0.0066`).
3. **Preference Cycles, Temporal Dependence & Linear Feasibility Precision:**
   - **Preference Cycles:** Among sparse recurring/overlapping candidates (`31–35` exact recurring patches/trace; `4–6` repeated `4x4 px` pairs/trace), there are **no observed preference cycles within individual GPT traces (`0` cycles)**, whereas pooling `gpt_0..2` yields **99 pairwise reversals across 118 repeated exact-patch pairs (`p = 0.0040` vs stationary Plackett–Luce null)**. (Because recurring pairs are sparse, `0` observed cycles reflects absence of detected reversals rather than a proof of universal rationality.)
   - **Temporal Dependence:** Chronological step-permutation controls show **no detectable sequential history dependence** within `gpt_0..2` (`p = 0.18–0.99`), whereas online within-trace history `<t` lifts cross-trace LOGO prediction from **2.3%–3.7% to 10.7%–11.7%** by inferring which trace-specific preference regime is active.
   - **Departure from Deterministic Linearity:** Positive pairwise slack (`0.22–0.43` on `gpt_0..2` vs `0.0000` on `sim_0..2`) measures **departure from deterministic linearity in the 16-feature basis** (capturing nonlinearity, candidate-set context effects, omitted features, or choice variability).
4. **Within-Trace Held-Out Accuracy vs. Unseen-Trace Transfer:**
   - **Within-trace held-out 20-candidate accuracy (`5.0%` random baseline):** Interpretable linear conditional-logit achieves **38.0%** mean Top-1 (`30%–33% / 31%–35% / 49%–50%` across `gpt_0..2`) and listwise GBDT achieves **41.0%** mean Top-1 (`38% / 35% / 50%`) across 300 held-out 5-fold decisions; under `0.00 px`-overlap 4-quadrant spatial splits, full 20-candidate linear Top-1 is **32.3%** (`49.0%` on `gpt_2` per-patch contrast-normalized features). *(Technical regional sub-pool evaluations operate over smaller restricted menus with a `~19.4%–20.0%` variable-K random baseline and are never conflated with full 20-candidate `5.0%`-baseline accuracy.)*
   - **Zero-shot transfer to an unseen GPT trace:** Leave-One-GPT-Trace-Out (LOGO) collapses to **2.3%–3.7%** Top-1 because the three traces pursue distinct preferences.
5. **Candidate-Index Bias, Post-Hoc Multi-Channel Physical Associations & Simulated Next-Query Evaluation:**
   - **Candidate-Index Bias:** Official docs do NOT confirm whether GPT saw the starter notebook's `4x5` display grid. Empirically, `gpt_1` exhibits a statistically significant candidate-index bias under 200-trial slot-permutation controls (`p = 0.005`), and pooled 300 GPT selections favor indices `15–19` (`102/300`, `p = 0.0004`) and `j mod 5 == 0` (`82/300`, `p = 0.0377`; joint `p = 0.0015` vs simulated `p = 0.98`), which would correspond to bottom-row and left-column slots *conditional on if a row-major `4x5` montage were used*.
   - **Post-Hoc Co-Registered DART-PFM Channel Associations:** Evaluated strictly post-hoc on unseen `.ibw` channels (never used in prediction), `gpt_0` selections associate with strong `Phase2` switching gradients (`z = +0.97 sigma`) and low `Height` RMS (`z = -0.04 sigma`), consistent with PFM phase-boundary/trench junctions; `gpt_1` selections associate with smooth low-variance plateaus (`Phase2` `z = -0.46 sigma`); `gpt_2` selections associate with high-floor periodic anisotropic `Amplitude2` stripe domains (`Amplitude2` min `z = +1.22 sigma`, low `Phase2` variation `z = -0.80 sigma`, low `Frequency` std `z = -0.69 sigma`).
   - **Prospective Active Queries:** Synthesized 20-patch next-experiment queries (`1.033` nats expected mutual information = `94.0%` of `ln 3`, `1.62x` random; `100%` simulated policy identification by Query 5) were evaluated using **fitted models and simulated synthetic oracles — actual GPT was not re-queried experimentally**.

---

## 3. Side-by-Side Independent Numerical Reproduction Table
| Metric / Finding | `@implementation` / `@discovery` | `@verifier` Independent Solver | Max Discrepancy | Status |
|---|---:|---:|---:|---|
| `gpt_0` 5F Within-Trace CondLogit L2 (Raw 66f, 5% null) | `33.0%` / `0.5167` / `2.0928` | `33.0%` / `0.5167` / `2.0928` | `max |Δp| = 7.91e-6` | **EXACT MATCH** |
| `gpt_1` 5F Within-Trace CondLogit L2 (Raw 66f, 5% null) | `31.0%` / `0.4920` / `2.4121` | `31.0%` / `0.4920` / `2.4121` | `max |Δp| = 3.72e-6` | **EXACT MATCH** |
| `gpt_2` 5F Within-Trace CondLogit L2 (Raw 66f, 5% null) | `50.0%` / `0.6637` / `1.6575` | `50.0%` / `0.6637` / `1.6575` | `max |Δp| = 1.72e-6` | **EXACT MATCH** |
| Content-only slot-permutation drift | `<= 6.66e-16` | `<= 4.44e-16` | `0.0` (machine eps) | **EXACT MATCH** |
| 0.00-px 4-quadrant spatial CV train/test pixel overlap | `0 px` (all 40 folds + discovery) | `0 px` (verified all candidate pairs) | `0 px` | **EXACT MATCH** |
| Identical-set `gpt_0` vs `gpt_1` agreement (`E[A] >= 5.0`) | `1/100` (`p = 0.03708` vs `5.0`) | `1/100` (`p = 0.03708` vs `5.0`) | `0.0` | **EXACT MATCH** |
| Within-trace vs Pooled observed recurring-patch reversals | `0, 0, 0` vs `99 / 118` | `0, 0, 0` vs `99 / 118` | `0` | **EXACT MATCH** |
| Pooled GPT index blocks `[0..4, 5..9, 10..14, 15..19]` & `j%5` | `[56,60,82,102]` (`p=0.0004`), `[82,56,54,55,53]` (`p=0.0377`) | `[56,60,82,102]` (`p=0.0004`), `[82,56,54,55,53]` (`p=0.0377`) | `0.0` | **EXACT MATCH** |
| Post-hoc `Phase2` dispersion association `z` (`gpt_0 / 1 / 2`) | `+0.969` / `-0.455` / `-0.797` | `+0.969` / `-0.455` / `-0.797` | `< 1e-4` | **EXACT MATCH** |
| Post-hoc `Amplitude2` floor & `Height` RMS `z` (`gpt_0 / 2`) | `-0.405, -0.043` / `+1.219, -0.404` | `-0.405, -0.043` / `+1.219, -0.404` | `< 1e-4` | **EXACT MATCH** |
| 16D Linear slack (`sim_0..2` vs `gpt_0..2`) & 95% profile bounds | `0.0000` vs `0.22–0.43`; `[0.9794, 1.3894]` | `0.0000` vs `0.22–0.43`; `[0.9794, 1.3894]` | `< 1e-4` | **EXACT MATCH** |

---

## 4. Adversarial Bug & Scientific Precision Log (All Resolved)
1. **[RESOLVED] BUG-01..03 (`src/forensics/`):** Tie-averaged `rankdata(method="average")`, strict in-fold `(R^{-1})_{jj}` VIF pruning, and `0.00 px`-overlap 4-quadrant spatial splits.
2. **[RESOLVED] BUG-04..05 (`src/discovery/`):** `half = 0.5 * patch_size_px` spatial boundary buffer (`0 px` overlap verified) and strict in-fold z-scoring in Direction A 5-fold L2 selection.
3. **[RESOLVED] DOC-01..05 (Scientific Precision & Presentation Tightening, #28):** Enforced statistical framing of Cauchy–Schwarz (`1/100` vs expected `>= 5.0`, `p = 0.0371 / 0.0005`), non-detection framing of temporal history (`p = 0.18–0.99`) and sparse preference cycles (`0` observed within-trace cycles), associative framing of co-registered post-hoc DART-PFM channels, candidate-index bias conditional framing, strict separation of within-trace 20-candidate accuracy (`5%` baseline) vs unseen-trace LOGO transfer (`2.3%–3.7%`) and technical regional sub-pools (`~19%–20%` baseline), explicit simulated-oracle caveat on prospective next-experiment queries, linear-basis slack interpretation, and jargon-free 4-slide + `190–210` spoken-word narration compliance.
