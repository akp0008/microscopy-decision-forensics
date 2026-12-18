# Theoretical Framework & Empirical Discoveries: Inverse Decision Forensics in Autonomous DART-PFM Microscopy

**Challenge:** Microscopy Hackathon 3 — Challenge 1.3: Decision-Making Forensics  
**Author:** Ayush Kumar Pandey, Department of Physics, Indian Institute of Technology Roorkee, India

---

## Executive Summary of Empirical & Methodological Findings

Treating autonomous microscopy selection as an inverse problem in revealed preference, likelihood geometry, and piezoresponse force microscopy (PFM), we characterize the three GPT traces (`gpt_0`, `gpt_1`, `gpt_2`) and seven simulated traces (`sim_0`–`sim_6`) under strict epistemic and anti-leakage controls:

1. **Statistical Evidence for Policy Heterogeneity Across GPT Traces (Cauchy–Schwarz Expectation Bound & LRT):**  
   `gpt_0`, `gpt_1`, and all seven simulated traces (`sim_0`–`sim_6`) were evaluated on the **exact same 100 ordered 20-patch candidate sets** (`max L_inf = 0.0`), while `gpt_2` was evaluated on 100 independent sets. By Cauchy–Schwarz, under the null hypothesis of *independent draws from a shared trace-invariant 20-way choice distribution* $p_t \in \Delta^{19}$, expected agreement across 100 identical sets is bounded below by $\mathbb{E}[A] = \sum_{t=1}^{100} \sum_{j=0}^{19} p_{t,j}^2 \ge 100/20 = 5.0$ (and equals **$9.74/100$** under the empirical concentration of the pooled conditional-logit fit). While observing **$A = 1/100$** agreements between `gpt_0` and `gpt_1` does not deterministically rule out a shared stochastic policy, it provides strong **statistical evidence** against policy homogeneity under independent sampling ($p = 0.0371$ vs. the 5% uniform floor; **$p = 0.0005$** vs. pooled empirical concentration; 3-trace permutation Likelihood-Ratio Test $\Lambda = 494.67$, **$p = 0.0066$**; $\cos(\hat{\beta}^{(0)}, \hat{\beta}^{(1)}) = -0.435$). Consistently, **within-trace held-out 20-candidate accuracy** reaches **38.0%** (interpretable linear conditional logit) and **41.0%** (listwise GBDT) across the 300 GPT decisions in 5-fold CV versus **5.0% random** (**32.3%** linear full-20 accuracy under zero-pixel-overlap spatial splits), whereas **zero-shot transfer to an unseen GPT trace/policy** (Leave-One-GPT-Trace-Out, LOGO) drops to **2.3%–3.7%** (and online within-trace history conditioning `< t` reaches **10.7%–11.7%**).

2. **Observed Preference Consistency Among Recurring Candidates & Chronological-Permutation Controls:**  
   Within each individual GPT trace, the empirical revealed-preference graph—constructed strictly from observed choices over sparse recurring candidates (`31–35` recurring exact patches/trace and `4–6` repeated `4x4 px` spatially overlapping pairs/trace)—exhibits **no observed preference cycles among recurring candidates within individual traces (`0` direct pairwise reversals and `0` transitive cycles; acyclic edge fraction $= 1.0000$)**. By contrast, pooling across `gpt_0 + gpt_1 + gpt_2` produces **99/118 direct pairwise reversals** ($p = 0.0040$ excess violations relative to a single pooled Plackett–Luce baseline), consistent with policy heterogeneity across traces rather than establishing universal within-trace rationality. Under **chronological-permutation controls**, all three GPT traces show **no detectable sequential history dependence (`p = 0.178–0.990`)**: forward-split gains from distance to prior selections (`+0.124` vs. `+0.094` time-shuffled mean on `gpt_0`, $p = 0.287$; `-0.054` vs. `+0.068` on `gpt_1`, $p = 0.990$; `+0.088` vs. `+0.051` on `gpt_2`, $p = 0.178$) are statistically indistinguishable from stationary feature-space clustering at $T = 100$ (unlike `sim_3`, where sequential history dependence is detected at $p < 0.05$). On `gpt_2`, candidate-set-relative montage features (Parducci range-frequency and within-set median-deviation salience) reduce 5-fold log-loss from `1.720` to `1.647` (`49.0%` 20-way Top-1 from relative context alone).

3. **Post-Hoc Co-Registered DART-PFM Channel Associations & Candidate-Index Bias:**  
   Every candidate patch ($20{,}000/20{,}000$) registers with **`0.00 px` spatial error** (`max L_inf = 5.36e-8`) onto globally `[0, 1]` normalized `Amplitude2.T` of the $5\times 5\,\mu\text{m}$ 6-channel DART-PFM scan (`scan_main_0000.ibw`, $19.61\text{ nm/px}$, $f_{\text{drive}} = 365.47\text{ kHz}$). Evaluating the **5 unseen co-registered channels** (`Height`, `Amplitude1`, `Phase1`, `Phase2`, `Frequency`) **strictly post-hoc** (never in predictive features) characterizes empirical **physical associations** of selected patches—without establishing GPT's internal intent, uniquely proving $180^\circ$ domain walls, or excluding all forms of topographic crosstalk:
   - **`gpt_0`:** Selections associate empirically with elevated `Phase2` circular switching dispersion (**$z = +0.969\sigma$**, $p < 10^{-11}$), lower `Amplitude2` minimum floor ($z = -0.405\sigma$), and near-baseline `Height` RMS roughness ($z = -0.043\sigma$, n.s.), consistent with PFM phase-boundary / dark-trench junctions (`sim_3` analog). In the 16-feature discovery basis, Shapley log-loss attribution assigns **81.9% of content gain (`+0.674` nats)** to morphological descriptors versus `+0.149` nats for first-order brightness/contrast saliency.
   - **`gpt_1`:** Selections associate with smooth low-variance plateaus (`Phase2` dispersion $z = -0.455\sigma$, `Amplitude2` roughness $z = -0.482\sigma$; `sim_2` analog), splitting predictive gain between first-order smoothness saliency (`+0.300` nats, `54.0%`) and morphology (`+0.252` nats, `45.3%`).
   - **`gpt_2`:** Selections associate with high-floor periodic anisotropic `Amplitude2` stripe/texture domains (`Amplitude2` minimum floor **$z = +1.219\sigma$**, low `Phase2` variation **$z = -0.797\sigma$**, low `Height` RMS **$z = -0.404\sigma$**, low `Frequency` variance **$z = -0.692\sigma$**; `sim_6` analog), with **70.2% of content gain (`+0.904` nats)** carried by spatial-frequency and coherence morphology.
   - **Candidate-Index Bias (Undisclosed Visual Layout):** Official documentation does not confirm whether GPT saw the starter notebook's $4\times 5$ visual layout. Empirically, `gpt_1` exhibits significant **candidate-index bias** under 200-trial slot permutation ($p = 0.005$), and pooled across all 300 GPT decisions there is a significant preference for later candidate indices `15–19` (grouped by 5s: `[56, 60, 82, 102]`, $\chi^2_3 = 18.19, p = 0.0004$) and indices satisfying `j mod 5 == 0` (`[82, 56, 54, 55, 53]`, $p = 0.0377$; combined Monte Carlo $p = 0.0015$; `+5.44` deviance over an equal-7-DOF `mod 4` grouping, `AIC 1784.2 vs. 1789.6`), whereas the 700 simulated selections are uniform (`[174, 176, 171, 179]`, $p = 0.9785$). Any interpretation in terms of $4\times 5$ rows or columns is strictly conditional on *if* a row-major $4\times 5$ montage was presented.

4. **Linear Feasibility Slack, Fisher Sloppiness, & Model-Based Prospective Query Design:**  
   Scale-free Farkas dual linear programming (`primal-dual gap <= 2.1e-15`) yields zero pairwise linear slack ($V_{\text{pair}}^* = 0.0000$) for `sim_0`, `sim_1`, and `sim_2`, versus positive pairwise slack ($V_{\text{pair}}^* \in [0.2202, 0.4314]$) for `gpt_0`–`gpt_2`—indicating **departure from deterministic linearity in the 16-feature basis** (due to nonlinearity, context effects, omitted features, or choice noise, rather than isolating intrinsic choice randomness). Fisher eigenspectra exhibit condition numbers `321`–`973` (effective participation dimensions $d_{\text{eff}} = 4.39\text{–}6.66$ of 16): **9–13 of 16 individual feature weights are sign-ambiguous** across the 95% profile-likelihood region due to feature collinearity, while choice distributions remain stable ($\sup \overline{d}_{\text{TV}} \le 0.080$). Using **fitted models and simulated synthetic oracles (actual GPT was not re-queried experimentally)**, synthesizing a non-overlapping ($\ge 20\text{ px}$) 20-patch `Amplitude2` query from `scan_main_0000.ibw` yields **$1.0330\text{ nats}$** expected mutual information (`94.0%` of $\log 3 = 1.0986\text{ nats}$; `1.62x` random montages) for separating the three fitted GPT policies and **`3.30x–4.64x`** gain for separating competing within-trace feature mechanisms.

---

## 1. Direction A — Geometry of Reward Identifiability (`src/discovery/identifiability.py`)

### 1.1 Scale-Free Pairwise Linear Slack & Chebyshev Cone Geometry
At decision step $t \in \{1, \dots, T\}$, candidate set $C_t = \{x_{t,0}, \dots, x_{t,K-1}\}$ ($K = 20$) is represented by feature vectors $\phi_{t,j} \in \mathbb{R}^D$ ($D = 16$: 6 brightness/contrast saliency + 10 AFM morphology descriptors) and observed selection $y_t \in \{0, \dots, K-1\}$. Defining unit-normalized preference difference rows
$$\Delta \tilde{\phi}_{t,k} = \frac{\phi_{t, y_t} - \phi_{t,k}}{\max(\|\phi_{t, y_t} - \phi_{t,k}\|_2, \epsilon)} \in \mathbb{R}^D \quad (k \neq y_t),$$
collect all $M = T(K - 1) = 1{,}900$ comparisons into $\Delta \Phi \in \mathbb{R}^{M \times D}$. Observed choices are **deterministically linearly separable in the chosen $D$-feature basis** iff $\mathcal{K}_+ = \{\beta \in \mathbb{R}^D : \Delta \Phi \, \beta > 0\}$ is non-empty.

To measure departure from deterministic linear separability in $\mathbb{R}^D$ without arbitrary scale hyperparameters or $\beta \to 0$ collapse, we solve the unit-margin minimal-slack primal LP and its exact Farkas LP dual:
$$V_{\text{pair}}^* = \inf_{\beta \in \mathbb{R}^D,\, \xi \ge 0} \frac{1}{M} \sum_{m=1}^M \xi_m \;\;\text{s.t.}\;\; \Delta \Phi \, \beta + \xi \ge \mathbf{1}_M \quad = \quad \max_{\alpha \in \mathbb{R}^M} \mathbf{1}_M^\top \alpha \;\;\text{s.t.}\;\; \Delta \Phi^\top \alpha = \mathbf{0}_D,\; \mathbf{0} \le \alpha \le \frac{1}{M}\mathbf{1}_M.$$

**Proposition 1 (Scale-Free Linear Infeasibility Index).** *The dual feasible set is always non-empty and compact, so $V_{\text{pair}}^* \in [0, 1]$ always exists with zero hyperparameters and satisfies $V_{\text{pair}}^* = 0 \iff \mathcal{K}_+ \neq \emptyset$. Importantly, $V_{\text{pair}}^* > 0$ certifies departure from deterministic linearity in the specified feature basis $\phi \in \mathbb{R}^D$—which may reflect nonlinear utility, candidate-set context effects, omitted visual features, or stochastic choice variability—and does not by itself isolate irreducible agent stochasticity. When $V_{\text{pair}}^* = 0$, the Euclidean Chebyshev center on $\mathbb{S}^{D-1}$ maximizing angular margin $\gamma_{L_2}^* = \min_m \beta^\top \Delta \tilde{\phi}_m$ is $\hat{\beta}_{\text{Cheb}} = w^* / \|w^*\|_2$ where $w^* = \arg\min_{\Delta \Phi w \ge \mathbf{1}} \frac{1}{2}\|w\|_2^2$.*

### 1.2 Fisher Information Eigenspectrum & Exact Profile-Likelihood Coordinate Bounds
Under penalized conditional logit $p_{t,j}(\beta) = \exp(\beta^\top \phi_{t,j}) / \sum_{k=0}^{K-1} \exp(\beta^\top \phi_{t,k})$ with $\ell_\lambda(\beta) = \sum_{t=1}^T \log p_{t, y_t}(\beta) - \frac{\lambda}{2}\|\beta\|_2^2$, the Fisher Information Matrix is
$$\mathcal{I}(\hat{\beta}) = \sum_{t=1}^T \sum_{j=0}^{K-1} p_{t,j}(\hat{\beta}) \left(\phi_{t,j} - \mu_t(\hat{\beta})\right)\left(\phi_{t,j} - \mu_t(\hat{\beta})\right)^\top = U \Lambda U^\top, \qquad \mu_t(\beta) = \sum_{j=0}^{K-1} p_{t,j}(\beta)\phi_{t,j},$$
with eigenvalues $\lambda_1 \ge \dots \ge \lambda_D \ge 0$ and participation ratio $d_{\text{eff}} = (\sum_{r=1}^D \lambda_r)^2 / \sum_{r=1}^D \lambda_r^2$. Projecting the convex likelihood superlevel set $\mathcal{C}_{0.95} = \{\beta \in \mathbb{R}^D : \ell_\lambda(\beta) \ge \ell_\lambda(\hat{\beta}) - \Delta\}$ ($\Delta = \frac{1}{2}\chi^2_{1, 0.95} = 1.9207$) onto coordinate $i$ via exact 1D concave profile optimization (`brentq`) yields $[\beta_i^{\min}, \beta_i^{\max}]$, classifying each coordinate as **guaranteed positive** ($\beta_i^{\min} > 0$), **guaranteed negative** ($\beta_i^{\max} < 0$), or **sign-ambiguous** ($\beta_i^{\min} \le 0 \le \beta_i^{\max}$).

### 1.3 Empirical Identifiability Results Across All 10 Traces (16-Feature Discovery Basis)

| Trace | Deterministically Linear in 16D | Linear Slack Index $V_{\text{pair}}^*$ (Dual Gap) | Fisher $\lambda_1 / \lambda_{16}$ (Cond. $\kappa$) | Effective Dim. $d_{\text{eff}}$ / 16 | Guaranteed `+` / `-` / Ambiguous | Max Boundary Shift $\|\Delta \beta\|_2 / \|\hat{\beta}\|_2$ | Max Mean TV $\sup_{\mathcal{C}} \overline{d}_{\text{TV}}^{\text{in}}$ |
|---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| **`gpt_0`** | False | `0.3023` (`1.2e-15`) | `240.2 / 0.748` (`321.4`) | **6.66** | **3 / 4 / 9** | `35.8%` | `0.078` |
| **`gpt_1`** | False | `0.4314` (`2.1e-15`) | `580.3 / 1.172` (`495.1`) | **4.76** | **0 / 6 / 10** | `62.8%` | `0.080` |
| **`gpt_2`** | False | `0.2202` (`8.9e-16`) | `434.1 / 0.446` (`973.4`) | **4.39** | **2 / 1 / 13** | `68.3%` | `0.076` |
| `sim_0` | **True** | **`0.0000`** (`0.0`) | `26.0 / 0.008` (`3239.1`) | 3.44 | 1 / 0 / 15 | `57.4%` | `0.030` |
| `sim_1` | **True** | **`0.0000`** (`0.0`) | `42.4 / 0.011` (`3749.2`) | 3.10 | 1 / 2 / 13 | `64.6%` | `0.031` |
| `sim_2` | **True** | **`0.0000`** (`0.0`) | `68.0 / 0.036` (`1892.7`) | 4.21 | 1 / 2 / 13 | `52.3%` | `0.046` |
| `sim_3` | False | `0.1427` (`3.6e-16`) | `243.8 / 0.415` (`588.0`) | 5.28 | 5 / 3 / 8 | `50.1%` | `0.073` |
| `sim_4` | False | `0.0823` (`4.2e-17`) | `213.2 / 0.293` (`726.5`) | 4.89 | 3 / 2 / 11 | `44.9%` | `0.073` |
| `sim_5` | False | `0.0838` (`1.4e-17`) | `249.4 / 0.596` (`418.2`) | 5.52 | 3 / 2 / 11 | `34.5%` | `0.074` |
| `sim_6` | False | `0.1423` (`4.4e-16`) | `354.6 / 0.345` (`1027.6`) | 4.19 | 4 / 2 / 10 | `54.4%` | `0.074` |

**Sign-Stable Coordinate Preferences Across the 95% Profile Region:**
- **`gpt_0`:** Guaranteed positive: `valley_minus_peak_curvature`, `fft_low_freq_fraction`, `fft_spectral_centroid`. Guaranteed negative: `rms_contrast`, `hessian_valley_skeleton_frac`, `structure_tensor_coherence`, `fft_high_freq_fraction` — favoring localized sharp dark valley curvature over diffuse overall contrast or high-frequency noise.
- **`gpt_1`:** Guaranteed negative: `intensity_skewness`, `shannon_entropy`, `domain_wall_trench_depth`, `hessian_valley_skeleton_frac`, `otsu_bimodality_ratio`, `center_to_border_std_ratio` — consistently penalizing trenches, bimodal transitions, and gray-level entropy.
- **`gpt_2`:** Guaranteed positive: `structure_tensor_coherence`, `otsu_bimodality_ratio`. Guaranteed negative: `fft_low_freq_fraction` — penalizing broad low-frequency gradients in favor of coherent short-wavelength stripe/grain structure.

---

## 2. Direction B — Preference Consistency, Policy Heterogeneity & Decision Laws (`src/discovery/preference_consistency.py`)

### 2.1 Cauchy–Schwarz Expected-Agreement Bound Under Shared-Policy Independence
Under the null hypothesis $H_0$ that two traces draw selections *independently* from the *same* step-specific distribution $p_t \in \Delta^{K-1}$ ($K = 20$) across $T = 100$ identical candidate sets, Cauchy–Schwarz implies $\sum_{j=0}^{K-1} p_{t,j}^2 \ge \frac{1}{K}(\sum_j p_{t,j})^2 = 0.05$, bounding *expected* agreement at $\mathbb{E}[A] \ge 5.0/100$ (with equality iff $p_t$ is uniform). Under the empirical concentration of the pooled conditional-logit policy fitted to `gpt_0` and `gpt_1`, expected agreement is $\mathbb{E}[A] = \sum_{t=1}^{100} \sum_j \hat{p}_{t,j}^2 = 9.74/100$. Observing **$A = 1/100$** does not deterministically rule out every conceivable stochastic realization of a shared policy, but yields strong statistical evidence against $H_0$ ($p = 0.0371$ exact binomial lower tail vs. the $5\%$ floor; **$p = 0.0005$** Monte Carlo lower tail vs. pooled empirical concentration). Across all three GPT traces, trace-label permutation of the conditional-logit Likelihood-Ratio Test statistic ($\Lambda = 494.67$, $\text{df} = 32$) yields **$p = 0.0066$**, while zero-shot cross-trace 20-candidate Top-1 transfer is `0%–4%` compared to `31%–51%` within-trace.

### 2.2 Empirical Revealed-Preference Graph Among Recurring Candidates
Constructing directed edges $u \succ_{\text{obs}} v$ **strictly from observed decisions** ($u$ selected and $v$ available in the *same* candidate set $C_t$):
- **Within Individual GPT Traces (`gpt_0`, `gpt_1`, `gpt_2`):** Among recurring exact patches (`1,968`, `1,968`, and `1,965` unique patches; `31`, `31`, and `35` recurring patches/trace) and `4x4 px` spatially binned regions (`1,535–1,547` bins; `4–6` repeated co-occurring pairs/trace), there are **no observed preference cycles among recurring candidates within individual traces (`0` pairwise reversals, `0` transitive cycles, acyclic edge fraction $= 1.0000$, $p_{\text{excess}} = 1.000$ vs. stationary Luce simulations)**. Because candidate recurrence within a 100-step trace is sparse, the absence of observed cycles indicates local consistency on repeated encounters rather than proving global deterministic rationality.
- **Pooled Across `gpt_0 + gpt_1 + gpt_2`:** Because `gpt_0` and `gpt_1` share all 100 candidate sets (plus 68 exact patches in `gpt_2`), pooling yields `118` repeated exact-patch pairs containing **99 direct pairwise reversals** ($p_{\text{excess}} = 0.0040$ above the `92.20` baseline expected under a single pooled Plackett–Luce fit), reflecting inter-trace policy divergence.

### 2.3 Held-Out Decision-Law Comparison & Chronological-Permutation Controls (16-Feature Discovery Basis)

| GPT Trace | Law A: Stationary Linear (LL / 20-Way Top-1) | Law B: Temporal Drift (LL / Top-1) | Law C: Contextual Only (LL / Top-1) | Law C+: Hybrid Abs+Context (LL / Top-1) | Law D: History-Augmented (LL) | Chronological-Permutation Control $\Delta\ell$ vs. Shuffled Null ($p$-val) | Law E: Two-Stage EBA (LL) | Zero-Overlap Spatial Full-20 Top-1 (`5%` base) [Sub-Pool Diagnostic vs. `~20%` base] |
|---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| **`gpt_0`** | `2.175` / `32%` | `2.227` / `34%` | `2.374` / `29%` | `2.268` / `32%` | `2.137` | `+0.124` vs. `+0.094` (`p = 0.287`, n.s.) | `2.155` | **`28.0%`** [`57.0%` vs. `20.0%` sub-pool base] |
| **`gpt_1`** | `2.478` / `26%` | **`2.441` / `32%`** | `2.449` / `24%` | `2.450` / `23%` | `2.470` | `-0.054` vs. `+0.068` (`p = 0.990`, n.s.) | `2.483` | **`24.0%`** [`44.0%` vs. `19.9%` sub-pool base] |
| **`gpt_2`** | `1.720` / `47%` | `1.759` / `46%` | **`1.671` / `49%`** | **`1.647` / `46%`** | `1.621` | `+0.088` vs. `+0.051` (`p = 0.178`, n.s.) | `1.728` | **`37.0%`** [`63.0%` vs. `19.4%` sub-pool base] |

*(Note on Table 2.3: In the final column, full 20-candidate accuracy has a `5.0%` random baseline, whereas the bracketed regional sub-pool diagnostic evaluates variable-size quadrant sub-menus whose random baseline is `19.4%–20.0%` and must never be equated with 20-candidate accuracy. Across the full Raw+PPN core feature suite in `results/core/`, 5-fold within-trace 20-candidate Top-1 averages **38.0%** for linear conditional logit and **41.0%** for GBDT, with **32.3%** linear full-20 accuracy under zero-pixel-overlap spatial splits, versus **2.3%–3.7%** zero-shot LOGO transfer to an unseen trace.)*

**Chronological-Permutation Control Interpretation:** Under random permutations $\pi \in S_T$ of step order, any static feature-selective agent exhibits positive correlation between current selections and previously selected patches simply because preferred patches cluster in feature space. Failure to reject this permutation null on `gpt_0` ($p = 0.287$), `gpt_1` ($p = 0.990$), and `gpt_2` ($p = 0.178$) does not prove exact memorylessness or strict stationarity, but demonstrates **no detectable sequential history dependence under chronological-permutation controls** (whereas `sim_3` and synthetic novelty controls reject the permutation null at $p < 0.05$). On `gpt_2`, within-montage relative features (`Law C` / `Law C+`) improve 5-fold log-loss from `1.720` to `1.647`, indicating sensitivity to candidate-set context.

---

## 3. Direction C — Candidate-Index Bias, Feature Attribution & Co-Registered DART-PFM Channel Associations (`src/discovery/display_vs_science.py`)

### 3.1 Candidate-Index Bias Audit (Visual Layout Undisclosed)
Neither `Introduction.md` nor `llm_decision_making.ipynb` discloses the prompt or visual layout presented to GPT (the $4\times 5$ grid in Notebook Cells 15 & 26 is only the starter notebook's plotting helper). Accordingly, slot effects can only be established as **candidate-index bias** over $j \in \{0, \dots, 19\}$:
- **GPT Candidate-Index Distribution ($N = 300$ pooled decisions):** `gpt_1` shows statistically significant index dependence in 200-trial slot-permutation controls ($p = 0.005$; univariate multinomial $\chi^2_{19} = 38.8, p = 0.0047$). Pooled across all 300 GPT decisions, selections concentrate in higher index blocks `0–4, 5–9, 10–14, 15–19` with counts **`[56, 60, 82, 102]`** ($\chi^2_3 = 18.19, p = 0.0004$) and at modulo-5 indices `j mod 5 == 0` (`{0, 5, 10, 15}`) with counts **`[82, 56, 54, 55, 53]`** ($\chi^2_4 = 10.17, p = 0.0377$; combined additive Monte Carlo **$p = 0.0015$**; `+5.44` deviance advantage for `mod 5` over equal-7-DOF `mod 4` index grouping, `AIC 1784.2 vs. 1789.6`). *Conditional note:* These index groupings would correspond to bottom-row and leftmost-column positions *only if* candidates were displayed in a row-major $4\times 5$ montage, which is not confirmed by official documentation.
- **Simulated Traces Control ($N = 700$ choices on the shared pool):** Consecutive 5-index block counts are completely flat **`[174, 176, 171, 179]`** ($p = 0.9785$; combined Monte Carlo $p = 0.8091$), confirming no intrinsic index-content confounding in candidate generation.

### 3.2 Exact 3-Block Shapley Held-Out Log-Loss Decomposition
Partitioning 5-fold held-out log-loss reduction (in nats/decision relative to $\log 20 = 2.9957$) across **Candidate Index (`D`, 19 indicators)**, **First-Order Brightness/Contrast Saliency (`S`, 6 features)**, and **Spatial/Spectral AFM Morphology (`M`, 10 features)**:
- **`gpt_0`:** $\psi_M = \mathbf{+0.674}$ nats (**81.9%** of content gain), $\psi_S = +0.149$ nats (18.1%), $\psi_D = -0.067$ nats (`M` alone: **31.0%** 20-way Top-1, LL `2.181` vs. `S` alone: `12.0%`, LL `2.718`).
- **`gpt_1`:** $\psi_S = \mathbf{+0.300}$ nats (**54.0%**), $\psi_M = \mathbf{+0.252}$ nats (**45.3%**), $\psi_D = +0.004$ nats (0.8%).
- **`gpt_2`:** $\psi_M = \mathbf{+0.904}$ nats (**70.2%** of content gain), $\psi_S = +0.383$ nats (29.8%), $\psi_D = -0.002$ nats (`M` alone: **45.0%** 20-way Top-1, LL `1.790` vs. `S` alone: `16.0%`, LL `2.302`).
- **Candidate-Order Equivariance:** Under random test-time candidate permutations, content-only (`S+M`) log-loss drift is **`0.00e+00`–`6.66e-16` nats**.

### 3.3 Post-Hoc Co-Registered Multi-Channel DART-PFM Physical Associations
*Epistemic & Anti-Leakage Guardrail:* Unseen `.ibw` channels (`Height`, `Amplitude1`, `Phase1`, `Phase2`, `Frequency`) never enter any predictive model. They quantify **empirical post-hoc physical associations** of patches selected from grayscale `Amplitude2` via within-set standardized $z$-scores $z_t = (v_{t, y_t} - \mu_t) / \sigma_t$. These associations describe what surface environments the chosen patches occupy on the scan; they do **not** reveal GPT's internal reasoning/intent, uniquely prove $180^\circ$ domain-wall structure without vector PFM/hysteresis spectroscopy, or exclude nonlinear/sub-pixel topographic crosstalk:

| Trace | Co-Registered `Phase2` Dispersion $z$ ($1 - R_{\text{Ph2}}$) | Co-Registered `Height` RMS $z$ ($R_q^{(H)}$) | Co-Registered `Frequency` Std $z$ | `Amplitude2` Mean $z$ | `Amplitude2` Min Floor $z$ | Empirical Multi-Channel Physical Association | Closest Simulated Analog |
|---|:---:|:---:|:---:|:---:|:---:|---|---|
| **`gpt_0`** | **`+0.969`** ($p < 10^{-11}$) | **`-0.043`** (n.s.) | `+0.244` | `+0.026` | **`-0.405`** | **Strong `Phase2` switching gradients & dark `Amplitude2` trenches; low `Height` RMS association** | `sim_3` ($z_{\text{Ph2}} = +0.997$) |
| **`gpt_1`** | **`-0.455`** ($p < 10^{-5}$) | `+0.131` (n.s.) | `-0.246` | `+0.273` | `+0.179` | **Smooth, low-variance `Amplitude2` & `Phase2` plateaus** | `sim_2` ($z_{\text{Ph2}} = -0.533$) |
| **`gpt_2`** | **`-0.797`** ($p < 10^{-12}$) | **`-0.404`** ($p < 10^{-4}$) | **`-0.692`** | `+0.629` | **`+1.219`** | **High-floor periodic anisotropic `Amplitude2` stripe/texture regions; low `Phase2`/`Height`/`Frequency` spread** | `sim_6` ($z_{\text{Ph2}} = -0.757$, transfer **53%**) |
| `sim_0` | `-0.922` | `-0.660` | `-0.648` | **`+2.106`** | **`+2.251`** | High mean `Amplitude2` plateau (`+mean`: 99%) | Linearly separable ($V^*=0$) |
| `sim_1` | `+0.274` | `+0.041` | `-0.489` | **`-1.703`** | `-0.592` | Low mean `Amplitude2` regions (`-mean`: 99%) | Linearly separable ($V^*=0$) |
| `sim_2` | `-0.533` | `+0.016` | `-0.608` | `-0.569` | `+0.612` | Low `Amplitude2` standard deviation (`-std`: 83%) | Linearly separable ($V^*=0$) |
| `sim_3` | **`+0.997`** | `+0.104` | `+0.449` | `-0.174` | `-0.423` | Centered contrast transitions + sequential novelty | Closest to `gpt_0` |
| `sim_4` | `-0.946` | `-0.636` | `-0.779` | `+1.253` | `+1.577` | High directional coherence + elevated `Amplitude2` | High-coherence regions |
| `sim_5` | `-0.158` | **`+0.355`** | **`+0.651`** | `+0.163` | `-0.040` | Elevated `Height` RMS & contact-resonance `Frequency` spread | Topography/resonance-associated |
| `sim_6` | `-0.757` | `-0.490` | `-0.420` | `+0.903` | `+1.403` | High-floor short-wavelength `Amplitude2` texture (`-lf_frac`) | Closest to `gpt_2` (`cos = +0.41`) |

---

## 4. Direction D — Model-Based Prospective Optimal Experiment Design (`src/discovery/active_query.py`)

### 4.1 Mutual-Information Query Acquisition Criterion
Given $H$ competing fitted models $\mathcal{M} = \{M_1, \dots, M_H\}$ with prior/posterior weights $\pi \in \Delta^{H-1}$, a candidate 20-patch query $C_{\text{query}}$ induces model-conditional choice probabilities $p^{(m)}_j = P(Y = j \mid C_{\text{query}}, M_m)$ and mixture $\bar{p} = \sum_{m=1}^H \pi_m p^{(m)}$. We maximize expected mutual information (Jensen–Shannon divergence / BALD):
$$I(Y; M \mid C_{\text{query}}) = H(\bar{p}) - \sum_{m=1}^H \pi_m H(p^{(m)}) = \sum_{m=1}^H \pi_m D_{\text{KL}}\!\left(p^{(m)} \,\|\, \bar{p}\right) \in \left[0, \min(\log K, \log H)\right]$$
over $1{,}600$ real $20\times 20$ `Amplitude2` windows on `scan_main_0000.ibw` subject to pairwise spatial separation $\ge 20\text{ px}$.

### 4.2 Simulation-Evaluated Prospective Queries (Actual GPT Not Re-Queried)
**Explicit Evaluation Scope:** *All prospective montages and sequential active-learning benchmarks below were evaluated strictly using fitted conditional-choice models and simulated synthetic oracles on real AFM patches; actual GPT was not re-queried experimentally.*

1. **Single-Query Separation of the 3 Fitted GPT Policies (`gpt_0` vs. `gpt_1` vs. `gpt_2`):**
   - **Optimized 20-Patch Montage:** Achieves **$I(Y; M \mid C_{\text{opt}}^*) = 1.0330\text{ nats}$ (`1.490 bits`, `94.0%` of $\log 3 = 1.0986\text{ nats}$)** under the fitted policy models, compared to $0.6375 \pm 0.089\text{ nats}$ for spatially non-overlapping random montages (**`1.62x` expected information gain**, Kemeny rank disagreement $= 0.560$), routing the three fitted models to disjoint scan locations `(r=138, c=48)`, `(r=42, c=144)`, and `(r=210, c=54)`.

2. **Within-Trace Mechanism-Separating Queries (`Saliency-Only` vs. `Morphology-Only` vs. `Joint MAP` vs. `Sloppy-Cone Boundary`):**
   - Under the fitted sub-models, optimized non-overlapping 20-patch queries achieve **`0.4540` vs. `0.1375` nats (`3.30x`)** on `gpt_0`, **`0.3627` vs. `0.0781` nats (`4.64x`)** on `gpt_1`, and **`0.4526` vs. `0.1372` nats (`3.30x`)** on `gpt_2`.

3. **Sequential Simulated-Oracle Benchmark ($H = 10$ Fitted AFM Policy Models, 60 Paired Trials):**
   - When evaluated against simulated stochastic oracles drawn from the fitted `gpt_0` and `sim_3` models, active mutual-information querying reaches a $75\%$ posterior-entropy reduction in **`1` query vs. `2` random queries (`2.00x`)**, reducing 5-query simulated posterior entropy to `0.001–0.002` nats (vs. `0.065–0.081` nats for random queries) and reaching `100.0%` agreement with the simulated oracle's top choice on held-out sets (vs. `95.7%–99.1%` for random queries).

---

## 5. Synthetic Ground-Truth Control Suite (`results/discovery/synthetic_ground_truth_validation.json`)

Validated on known synthetic policies constructed over real 20-patch AFM candidate sets:
- **Control 1 (Linearly Separable Cone Recovery):** Certifies $V_{\text{pair}}^* = 0.0$, primal–dual gap $= 0.0$, Chebyshev L2 center cosine similarity with ground-truth weights $= \mathbf{0.99997}$.
- **Control 2 (Collinear Feature Pair Identifiability):** On an $r = 0.9999$ collinear pair (`cond = 29,572`), flags both collinear weights as `sign_ambiguous` while certifying orthogonal features as `guaranteed_positive` and `guaranteed_negative`.
- **Control 3 (Contextual Oddball Recovery):** Recovers candidate-set-relative outlier selection, reducing 5-fold log-loss from `1.917` (context-free linear) to **`1.061`** (`law_c_contextual_only`).
- **Control 4 (Sequential Novelty Recovery):** Chronological-permutation test detects synthetic sequential memory at **$p = 0.0244$** while avoiding false positives on static policies.
