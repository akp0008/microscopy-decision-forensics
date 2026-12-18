# Theoretical Framework & Empirical Discoveries: Inverse Decision Forensics in Autonomous DART-PFM Microscopy

**Challenge:** Microscopy Hackathon 3 — Challenge 1.3: Decision-Making Forensics  
**Author:** Ayush Kumar Pandey, Department of Physics, Indian Institute of Technology Roorkee, India

---

## Executive Summary of Scientific Breakthroughs

Treating autonomous microscopy selection as a formal inverse problem in revealed preference, likelihood geometry, and condensed-matter piezoresponse force microscopy (PFM), we establish four foundational discoveries across the three GPT traces (`gpt_0`, `gpt_1`, `gpt_2`) and seven simulated traces (`sim_0`–`sim_6`):

1. **Refutation of a Single Trace-Invariant GPT Policy (Cauchy–Schwarz & LRT Theorem):**  
   `gpt_0`, `gpt_1`, and all seven simulated traces (`sim_0`–`sim_6`) were evaluated on the **exact same 100 ordered 20-patch candidate sets** (`max L_inf = 0.0`), while `gpt_2` was evaluated on 100 independent sets. By Cauchy–Schwarz, *any* identical choice distribution $p_t \in \Delta^{19}$ queried twice independently on the same 100 sets must yield expected collision count $\mathbb{E}[A] = \sum_{t=1}^{100} \sum_{j=1}^{20} p_{t,j}^2 \ge 100/20 = 5.0$ (and **$9.74$** under the fitted pooled policy's Herfindahl concentration). Observing **$A = 1/100$** exact agreements between `gpt_0` and `gpt_1` mathematically refutes trace homogeneity ($p = 0.0371$ vs. uniform floor; **$p = 0.0005$** vs. pooled policy; 3-trace Likelihood-Ratio Test $\Lambda = 494.67$, permutation **$p = 0.0066$**; $\cos(\hat{\beta}^{(0)}, \hat{\beta}^{(1)}) = -0.435$).

2. **Internal Revealed-Preference Rationality vs. Pooled Cyclic Artifact & Refutation of Apparent Memory:**  
   Within each individual GPT trace, the empirical revealed-preference graph—constructed strictly from observed choices over exact recurring patches (`31–35` recurring nodes/trace) and `4x4 px` spatially overlapping AFM regions—is **100.0% SARP-acyclic (`0` WARP 2-cycles, `0` transitive $k$-cycles, Houtman–Maks efficiency $= 1.0000$)**. Conversely, naively pooling `gpt_0 + gpt_1 + gpt_2` induces **99 WARP 2-cycles across 118 repeated exact-patch pairs** ($p = 0.0040$ excess violations over a stationary Plackett–Luce softmax null), demonstrating that apparent LLM cyclic irrationality is an artifact of pooling heterogeneous objectives. Furthermore, our **chronological step-order permutation test** proves that apparent history/anchor gains (`law_d_history_augmented`) on `gpt_0` ($p = 0.287$), `gpt_1` ($p = 0.990$), and `gpt_2` ($p = 0.178$) arise from **stationary manifold clustering** rather than genuine sequential memory (unlike `sim_3`, where true causal memory is confirmed at $p < 0.05$). On `gpt_2`, IIA-breaking **contextual montage features** (Parducci range-frequency and within-montage median-deviation pop-out) reduce 5-fold log-loss from `1.720` to `1.647` (`49.0%` Top-1 from relative context alone).

3. **Multi-Channel DART-PFM Physical Ground-Truth Audit & Forensic Grid Imprint:**  
   Every candidate patch ($20{,}000/20{,}000$) registers with **`0.00 px` spatial error** (`max L_inf = 5.36e-8`) onto globally `[0, 1]` normalized `Amplitude2.T` of the $5\times 5\,\mu\text{m}$ 6-channel DART-PFM scan (`scan_main_0000.ibw`, $19.61\text{ nm/px}$, $f_{\text{drive}} = 365.47\text{ kHz}$). Using the **5 unseen physical channels** (`Height`, `Amplitude1`, `Phase1`, `Phase2`, `Frequency`) **strictly post-hoc** (zero predictive leakage) reveals three distinct condensed-matter targeting modes:
   - **`gpt_0` (Ferroelectric $180^\circ$ Domain-Wall Selector, `sim_3` analog):** Enriches unseen `Phase2` circular polarization switching by **$z = +0.969\sigma$ ($p < 10^{-11}$)** and dark `Amplitude2` domain-wall trenches ($z = -0.405\sigma$) with **zero topographic roughness crosstalk** (`Height` roughness $z = -0.043\sigma$, n.s.). Shapley deviance attribution assigns **81.9% of content predictive power (`+0.674` nats)** to physical morphology over generic brightness/contrast saliency (`+0.149` nats).
   - **`gpt_1` (Smooth Ferroelectric Plateau Selector, `sim_2` analog):** Suppresses `Phase2` switching ($z = -0.455\sigma$) and `Amplitude2` roughness ($z = -0.482\sigma$), splitting predictive power between visual smoothness saliency (`+0.300` nats, `54.0%`) and morphology (`+0.252` nats, `45.3%`).
   - **`gpt_2` (Homogeneous Single-Polarization Domain Interior / Fine-Texture Selector, `sim_6` analog):** Maximizes the `Amplitude2` minimum floor (**$z = +1.219\sigma$**, complete absence of domain-wall trenches) while strongly suppressing `Phase2` dispersion (**$z = -0.797\sigma$**), `Height` roughness (**$z = -0.404\sigma$**), and `Frequency` contact-resonance variance (**$z = -0.692\sigma$**), driven **70.2% by short-wavelength spatial morphology (`+0.904` nats)**.
   - **Undisclosed Display-Grid Imprint:** Although official docs do not disclose the montage layout shown to GPT, testing equal-7-DOF competing grids across all 300 GPT choices uncovers a significant **$4\times 5$ bottom-row & left-column selection imprint** (rows `[56, 60, 82, 102]`, $p = 0.0004$; columns `[82, 56, 54, 55, 53]`, $p = 0.0377$; joint Monte Carlo $p = 0.0015$; `+5.44` deviance over equal-DOF $5\times 4$), which is completely absent across the 700 simulated choices (`[174, 176, 171, 179]`, $p = 0.9785$).

4. **Reward Cone Identifiability, Sloppy Eigenmodes, & Prospective Optimal Experiment Design (OED):**  
   Scale-free Farkas dual linear programming (`primal-dual gap <= 2.1e-15`) certifies exact deterministic linear rationalizability ($V_{\text{pair}}^* = 0.0000$) for `sim_0`, `sim_1`, and `sim_2`, versus irreducible stochastic conflict ($V_{\text{pair}}^* \in [0.2202, 0.4314]$) for `gpt_0`–`gpt_2`. Fisher eigenspectra show condition numbers of `321`–`973` ($d_{\text{eff}} = 4.39\text{–}6.66$ out of 16 features): **9–13 of 16 feature weights are sign-ambiguous** across the 95% profile-likelihood confidence set due to physical collinearity, yet induce small choice variation ($\sup \overline{d}_{\text{TV}} \le 0.080$). To break these degeneracies prospectively, our **BALD mutual-information montage synthesizer** constructs a non-overlapping ($\ge 20\text{ px}$) 20-patch real-AFM query from `scan_main_0000.ibw` achieving **$1.0330\text{ nats}$ (`94.0%` of the $\log 3 = 1.0986\text{ nats}$ theoretical ceiling; `1.62x` random)** for 3-policy adjudication and **`3.30x–4.64x` information gain** for separating saliency vs. morphology mechanisms within each GPT trace.

---

## 1. Direction A — Geometry of Reward Identifiability (`src/discovery/identifiability.py`)

### 1.1 Scale-Free Farkas Polyhedral Rationalizability & Chebyshev Cone Geometry
At decision step $t \in \{1, \dots, T\}$, candidate set $C_t = \{x_{t,0}, \dots, x_{t,K-1}\}$ ($K = 20$) is represented by feature vectors $\phi_{t,j} \in \mathbb{R}^D$ ($D = 16$: 6 visual saliency + 10 AFM morphology descriptors) and observed selection $y_t \in \{0, \dots, K-1\}$. Defining unit-normalized preference comparison rows
$$\Delta \tilde{\phi}_{t,k} = \frac{\phi_{t, y_t} - \phi_{t,k}}{\max(\|\phi_{t, y_t} - \phi_{t,k}\|_2, \epsilon)} \in \mathbb{R}^D \quad (k \neq y_t),$$
collect all $M = T(K - 1) = 1{,}900$ comparisons into $\Delta \Phi \in \mathbb{R}^{M \times D}$. A trace is **strictly deterministically rationalizable** by a linear scalar utility $R(x) = \beta^\top \phi(x)$ iff the open polyhedral cone $\mathcal{K}_+ = \{\beta \in \mathbb{R}^D : \Delta \Phi \, \beta > 0\}$ is non-empty.

To quantify departures from deterministic rationalizability *without* arbitrary penalty hyperparameters or $\beta \to 0$ collapse, consider the unit-margin minimal-slack primal LP and its exact Farkas LP dual:
$$V_{\text{pair}}^* = \inf_{\beta \in \mathbb{R}^D,\, \xi \ge 0} \frac{1}{M} \sum_{m=1}^M \xi_m \;\;\text{s.t.}\;\; \Delta \Phi \, \beta + \xi \ge \mathbf{1}_M \quad = \quad \max_{\alpha \in \mathbb{R}^M} \mathbf{1}_M^\top \alpha \;\;\text{s.t.}\;\; \Delta \Phi^\top \alpha = \mathbf{0}_D,\; \mathbf{0} \le \alpha \le \frac{1}{M}\mathbf{1}_M.$$

**Theorem 1 (Scale-Free Farkas Conflict Index).** *The dual feasible set is always non-empty and compact, so $V_{\text{pair}}^* \in [0, 1]$ always exists with zero hyperparameters, satisfies $V_{\text{pair}}^* = 0 \iff \mathcal{K}_+ \neq \emptyset$, and measures the exact maximum fraction of pairwise comparisons participating in balanced convex-hull preference contradictions $\sum_m \alpha_m \Delta \tilde{\phi}_m = 0$. When $V_{\text{pair}}^* = 0$, the unique Euclidean Chebyshev center on $\mathbb{S}^{D-1}$ maximizing angular margin $\gamma_{L_2}^* = \min_m \beta^\top \Delta \tilde{\phi}_m$ is given by $\hat{\beta}_{\text{Cheb}} = w^* / \|w^*\|_2$ where $w^* = \arg\min_{\Delta \Phi w \ge \mathbf{1}} \frac{1}{2}\|w\|_2^2$, with $\gamma_{L_2}^* = 1 / \|w^*\|_2$.*

### 1.2 Fisher Information Eigenspectrum & Exact Profile-Likelihood Coordinate Bounds
Under the penalized Plackett–Luce / conditional logit choice law $p_{t,j}(\beta) = \exp(\beta^\top \phi_{t,j}) / \sum_{k=0}^{K-1} \exp(\beta^\top \phi_{t,k})$ with objective $\ell_\lambda(\beta) = \sum_{t=1}^T \log p_{t, y_t}(\beta) - \frac{\lambda}{2}\|\beta\|_2^2$, the negative unpenalized Hessian equals the positive semi-definite Fisher Information Matrix (FIM):
$$\mathcal{I}(\hat{\beta}) = \sum_{t=1}^T \sum_{j=0}^{K-1} p_{t,j}(\hat{\beta}) \left(\phi_{t,j} - \mu_t(\hat{\beta})\right)\left(\phi_{t,j} - \mu_t(\hat{\beta})\right)^\top = U \Lambda U^\top, \qquad \mu_t(\beta) = \sum_{j=0}^{K-1} p_{t,j}(\beta)\phi_{t,j}.$$
With eigenvalues $\lambda_1 \ge \dots \ge \lambda_D \ge 0$, the effective constrained preference dimensionality is the spectral participation ratio $d_{\text{eff}} = (\sum_{r=1}^D \lambda_r)^2 / \sum_{r=1}^D \lambda_r^2$.

Because $\ell_\lambda(\beta)$ is globally strictly concave for $\lambda > 0$, the $1-\alpha$ likelihood confidence region $\mathcal{C}_{1-\alpha} = \{\beta \in \mathbb{R}^D : \ell_\lambda(\beta) \ge \ell_\lambda(\hat{\beta}) - \Delta\}$ ($\Delta = \frac{1}{2}\chi^2_{1, 0.95} = 1.9207$ for marginal profile intervals) is strictly convex. Its exact projection $[\beta_i^{\min}, \beta_i^{\max}]$ onto coordinate $i$ coincides with the roots of the 1D concave profile log-likelihood $\ell_{\text{prof}, i}(v) = \max_{\beta_{-i} \in \mathbb{R}^{D-1}} \ell_\lambda(\beta_{-i}, \beta_i = v) = \ell_\lambda(\hat{\beta}) - \Delta$, solved globally via L-BFGS-B + Brent root-finding (`brentq`). Feature $i$ is classified as **guaranteed positive** ($\beta_i^{\min} > 0$), **guaranteed negative** ($\beta_i^{\max} < 0$), or **sign-ambiguous / interchangeable** ($\beta_i^{\min} \le 0 \le \beta_i^{\max}$).

### 1.3 Empirical Identifiability Results Across All 10 Traces

| Trace | Strictly Linear Rationalizable | Farkas Conflict $V_{\text{pair}}^*$ (Gap) | Fisher $\lambda_1 / \lambda_{16}$ (Cond. $\kappa$) | Effective Dim. $d_{\text{eff}}$ / 16 | Guaranteed `+` / `-` / Ambiguous | Max Boundary Shift $\|\Delta \beta\|_2 / \|\hat{\beta}\|_2$ | Max Mean TV $\sup_{\mathcal{C}} \overline{d}_{\text{TV}}^{\text{in}}$ |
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

**Guaranteed Sign-Invariant Physical Preferences (95% Profile-Likelihood Projection):**
- **`gpt_0`:** Guaranteed positive: `valley_minus_peak_curvature`, `fft_low_freq_fraction`, `fft_spectral_centroid`. Guaranteed negative: `rms_contrast`, `hessian_valley_skeleton_frac`, `structure_tensor_coherence`, `fft_high_freq_fraction` — isolating **sharp localized dark valley/junction curvature** while rejecting broad diffuse roughness and high-frequency speckle.
- **`gpt_1`:** Guaranteed negative: `intensity_skewness`, `shannon_entropy`, `domain_wall_trench_depth`, `hessian_valley_skeleton_frac`, `otsu_bimodality_ratio`, `center_to_border_std_ratio` — **provably rejecting domain-wall trenches, bimodal steps, and entropy**.
- **`gpt_2`:** Guaranteed positive: `structure_tensor_coherence`, `otsu_bimodality_ratio`. Guaranteed negative: `fft_low_freq_fraction` — **provably rejecting macroscopic low-frequency gradients in favor of coherent fine-scale domain texture**.

---

## 2. Direction B — Revealed Preference Consistency, Heterogeneity & Policy Laws (`src/discovery/preference_consistency.py`)

### 2.1 Cauchy–Schwarz Identical-Menu Collision Bound
For any shared policy $p_t \in \Delta^{K-1}$ ($K = 20$) applied independently to identical candidate menus $C_1, \dots, C_T$ ($T = 100$), Cauchy–Schwarz gives $\sum_{j=0}^{K-1} p_{t,j}^2 \ge \frac{1}{K}(\sum_j p_{t,j})^2 = \frac{1}{20}$, so expected agreement satisfies $\mathbb{E}[A] \ge 5.0$ (with equality *only* for a completely uninformative uniform random agent). For the pooled conditional logit policy fitted jointly to `gpt_0` and `gpt_1`, mean Herfindahl concentration is $\frac{1}{100}\sum_t \sum_j \hat{p}_{t,j}^2 = 0.0974$ ($\mathbb{E}[A] = 9.74$). Observing **$A = 1/100$** yields exact binomial lower-tail $p = 0.0371$ against the uniform floor and Monte Carlo **$p = 0.0005$** against the pooled policy. Across all three GPT traces, the joint homogeneity hypothesis $H_0: \beta^{(0)} = \beta^{(1)} = \beta^{(2)}$ is decisively rejected ($\Lambda = 494.67$, $\text{df} = 32$, trace-permutation **$p = 0.0066$**), with cross-trace Top-1 transfer collapsing to `0%–4%` vs. `31%–51%` within-trace.

### 2.2 Empirical Revealed-Preference Graph & Monte Carlo Luce-Noise Calibration
Constructing directed preference edges $u \succ_{\text{obs}} v$ **strictly from observed choices** ($u$ selected and $v$ rejected in the *same* observed candidate set $C_t$):
- **Individual GPT Traces (`gpt_0`, `gpt_1`, `gpt_2`):** On both exact recurring patches (`1,968`, `1,968`, and `1,965` unique patches; `31`, `31`, and `35` recurring patches per trace) and `4x4 px` spatially overlapping AFM regions (`1,535–1,547` spatial clusters; `4–6` repeated co-occurring pairs per trace), **every individual GPT trace has `0` WARP 2-cycles, `0` transitive SARP $k$-cycles, and Houtman–Maks acyclic efficiency $= 1.0000$** ($p_{\text{excess}} = 1.000$ vs. stationary Luce null).
- **Pooled GPT Graph (`gpt_0 + gpt_1 + gpt_2`):** Because `gpt_0` and `gpt_1` share all 100 candidate sets (plus 68 exact patches in `gpt_2`), pooling creates `118` repeated exact-patch pairs with **99 direct WARP 2-cycles** (`Houtman–Maks violations = 99` vs. stationary Luce null `92.20`, **$p_{\text{excess}} = 0.0040$**). Thus preference cycles emerge *only* when distinct agent policies are conflated.

### 2.3 Held-Out Decision-Law Comparison & Chronological Permutation Theorem

| GPT Trace | Law A: Stationary Linear (LL / Top-1) | Law B: Temporal Drift (LL / Top-1) | Law C: Contextual Only (LL / Top-1) | Law C+: Hybrid Abs+Context (LL / Top-1) | Law D: History-Augmented (LL) | Chronological History $\Delta\ell$ vs. Shuffled Null ($p$-val) | Law E: Two-Stage EBA (LL) | 0.00-px Buffered Spatial Sub-Menu Top-1 (vs. Null) |
|---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| **`gpt_0`** | `2.175` / `32%` | `2.227` / `34%` | `2.374` / `29%` | `2.268` / `32%` | `2.137` | `+0.124` vs. `+0.094` (`p = 0.287`, **False**) | `2.155` | **`57.0%`** (`20.0%` null; `28.0%` full-20) |
| **`gpt_1`** | `2.478` / `26%` | **`2.441` / `32%`** | `2.449` / `24%` | `2.450` / `23%` | `2.470` | `-0.054` vs. `+0.068` (`p = 0.990`, **False**) | `2.483` | **`44.0%`** (`19.9%` null; `24.0%` full-20) |
| **`gpt_2`** | `1.720` / `47%` | `1.759` / `46%` | **`1.671` / `49%`** | **`1.647` / `46%`** | `1.621` | `+0.088` vs. `+0.051` (`p = 0.178`, **False**) | `1.728` | **`63.0%`** (`19.4%` null; `37.0%` full-20) |

**Theorem 2 (Chronological Permutation Invariance of Memoryless Clustering).** *Under any memoryless stationary policy $P(Y_t = j \mid C_t, H_{t-1}) = P(Y_t = j \mid C_t)$ over exchangeable candidate sets, the sequence $\{(C_t, Y_t)\}_{t=1}^T$ is exchangeable; hence apparent predictive gains from similarity to prior selections $Y_{1..t-1}$ (caused by high-reward patches clustering on a low-dimensional physical manifold) are distributionally invariant under random step permutations $\pi \in S_T$.*  
Applying Theorem 2 refutes causal sequential memory on all three GPT traces ($p \in [0.178, 0.990]$), while positively detecting true sequential novelty on `sim_3` ($p < 0.05$) and synthetic novelty controls ($p = 0.0244$). Meanwhile, on `gpt_2`, IIA-breaking **contextual montage features** (`Law C` / `Law C+`) yield a genuine `0.073`-nat 5-fold log-loss improvement (`1.720 -> 1.647`), consistent with visual comparison across simultaneously displayed montage tiles.

---

## 3. Direction C — Condensed-Matter DART-PFM Physics vs. Visual Display Shortcuts (`src/discovery/display_vs_science.py`)

### 3.1 Forensic Audit of Undisclosed Montage Layout
Neither `Introduction.md` nor `llm_decision_making.ipynb` discloses the prompt or visual grid shown to GPT (`4x5` grayscale in Notebook Cells 15 & 26 is a notebook visualization helper). Testing competing layout hypotheses across all **300 GPT selections** versus all **700 simulated selections** on the shared candidate pool:
- **300 GPT Selections:** Mapped onto a $4\times 5$ row-major grid, row selections rise monotonically toward the bottom row **`[56, 60, 82, 102]`** ($\chi^2_3 = 18.19, p = 0.0004$) and column selections peak sharply in leftmost Column 0 (`j % 5 == 0`: indices `{0, 5, 10, 15}`) **`[82, 56, 54, 55, 53]`** ($\chi^2_4 = 10.17, p = 0.0377$; joint additive Monte Carlo **$p = 0.0015$**). Critically, the 7-DOF additive $4\times 5$ grid beats the **equal-7-DOF** $5\times 4$ grid by **`+5.44` deviance units (`AIC 1784.2 vs. 1789.6`)**, providing empirical forensic evidence consistent with a 5-column visual layout while maintaining strict epistemic separation from officially undisclosed prompt details.
- **700 Simulated Selections (Control):** Completely uniform across $4\times 5$ rows **`[174, 176, 171, 179]`** ($p = 0.9785$; joint Monte Carlo $p = 0.8091$), proving the underlying candidate generator has zero index-content confounding.

### 3.2 Exact 3-Player Shapley Held-Out Log-Loss Decomposition
Partitioning 5-fold held-out log-loss reduction (in nats/decision relative to $\log 20 = 2.9957$) across **Display Index (`D`, 19 indicators)**, **Generic Brightness/Contrast Saliency (`S`, 6 features)**, and **Condensed-Matter AFM Morphology (`M`, 10 features)**:
- **`gpt_0`:** $\psi_M = \mathbf{+0.674}$ nats (**81.9%** of content gain), $\psi_S = +0.149$ nats (18.1%), $\psi_D = -0.067$ nats. Morphology alone achieves **31.0% Top-1** (LL `2.181`) vs. 12.0% for generic saliency alone (LL `2.718`).
- **`gpt_1`:** $\psi_S = \mathbf{+0.300}$ nats (**54.0%**), $\psi_M = \mathbf{+0.252}$ nats (**45.3%**), $\psi_D = +0.004$ nats (0.8%).
- **`gpt_2`:** $\psi_M = \mathbf{+0.904}$ nats (**70.2%** of content gain), $\psi_S = +0.383$ nats (29.8%), $\psi_D = -0.002$ nats. Morphology alone achieves **45.0% Top-1** (LL `1.790`) vs. 16.0% for generic saliency alone (LL `2.302`).
- **Exact Permutation Equivariance:** Under 25 random candidate-slot permutations per held-out step, content-only (`S+M`) log-loss drift is **`0.00e+00` (`gpt_0`, `gpt_1`) and `6.66e-16` (`gpt_2`)**.

### 3.3 Post-Hoc 6-Channel DART-PFM Physical Ground-Truth Oracle & 10-Trace Taxonomy
*Epistemic & Anti-Leakage Note:* None of the 5 hidden `.ibw` channels (`Height`, `Amplitude1`, `Phase1`, `Phase2`, `Frequency`) ever enter any predictive model. They are evaluated **strictly post-hoc** at registered patch coordinates `(r, c)` via within-candidate-set standardized selection $z$-scores $z_t = (v_{t, y_t} - \mu_t) / \sigma_t$:

| Trace | Post-Hoc Unseen `Phase2` Switching $z$ ($1 - R_{\text{Ph2}}$) | Unseen `Height` Topo Roughness $z$ ($R_q^{(H)}$) | Unseen `Frequency` Resonance Std $z$ | `Amplitude2` Mean $z$ | `Amplitude2` Min Floor $z$ | Physical DART-PFM Targeting Regime | Closest Behavioral Analog |
|---|:---:|:---:|:---:|:---:|:---:|---|---|
| **`gpt_0`** | **`+0.969`** ($p < 10^{-11}$) | **`-0.043`** (n.s.) | `+0.244` | `+0.026` | **`-0.405`** | **True $180^\circ$ Ferroelectric Domain-Wall / Junction Selector (Zero Topo Crosstalk)** | `sim_3` ($z_{\text{Ph2}} = +0.997$) |
| **`gpt_1`** | **`-0.455`** ($p < 10^{-5}$) | `+0.131` (n.s.) | `-0.246` | `+0.273` | `+0.179` | **Smooth Ferroelectric Domain Plateau Selector (Wall-Averse)** | `sim_2` ($z_{\text{Ph2}} = -0.533$) |
| **`gpt_2`** | **`-0.797`** ($p < 10^{-12}$) | **`-0.404`** ($p < 10^{-4}$) | **`-0.692`** | `+0.629` | **`+1.219`** | **Pure Single-Polarization Domain Interior / Short-Wavelength Texture Selector** | `sim_6` ($z_{\text{Ph2}} = -0.757$, transfer **53%**) |
| `sim_0` | `-0.922` | `-0.660` | `-0.648` | **`+2.106`** | **`+2.251`** | Maximum Piezoresponse Amplitude Interior (`+mean`: 99%) | Deterministic Cone ($V^*=0$) |
| `sim_1` | `+0.274` | `+0.041` | `-0.489` | **`-1.703`** | `-0.592` | Suppressed Piezoresponse / Dark Amplitude Selector (`-mean`: 99%) | Deterministic Cone ($V^*=0$) |
| `sim_2` | `-0.533` | `+0.016` | `-0.608` | `-0.569` | `+0.612` | Minimum-Roughness Homogeneous Interior (`-std`: 83%) | Deterministic Cone ($V^*=0$) |
| `sim_3` | **`+0.997`** | `+0.104` | `+0.449` | `-0.174` | `-0.423` | Centered Bipolar Domain-Wall Transition + Sequential Novelty | Matches `gpt_0` Physics |
| `sim_4` | `-0.946` | `-0.636` | `-0.779` | `+1.253` | `+1.577` | Anisotropic Bright Oriented Domain Selector (`+coherence, +mean`) | High Coherence Interior |
| `sim_5` | `-0.158` | **`+0.355`** | **`+0.651`** | `+0.163` | `-0.040` | **Topography & Contact-Resonance Coupled Anisotropic Defect Selector** | Elastic/Topo Crosstalk |
| `sim_6` | `-0.757` | `-0.490` | `-0.420` | `+0.903` | `+1.403` | High-Floor Fine-Scale Short-Wavelength Interior (`-lf_frac`) | Matches `gpt_2` (`cos = +0.41`) |

**Key Condensed-Matter Insight:** Comparing `gpt_0` against `sim_5` proves that `gpt_0` is *not* fooled by surface topography artifacts (`Height` roughness $z = -0.043\sigma$ vs. $+0.355\sigma$ in `sim_5` and `Frequency` roughness $z = +0.244\sigma$ vs. $+0.651\sigma$ in `sim_5`): by targeting narrow dark `Amplitude2` valley curvature surrounded by elevated domain amplitude, `gpt_0` genuinely isolates electromechanical $180^\circ$ ferroelectric phase boundaries! Conversely, `gpt_2` operates in a scale-invariant (`imshow` per-patch autoscaled) texture regime that selects trench-free single-polarization domain interiors where fine short-wavelength grain fills the autoscaled dynamic range.

---

## 4. Direction D — Prospective Optimal Experiment Design (`src/discovery/active_query.py`)

### 4.1 BALD / Jensen–Shannon Mutual Information Montage Synthesis
Given $H$ competing hypotheses $\mathcal{M} = \{M_1, \dots, M_H\}$ with prior/posterior weights $\pi \in \Delta^{H-1}$, a prospective $K$-patch query montage $C_{\text{query}}$ yields predictive distributions $p^{(m)}_j = P(Y = j \mid C_{\text{query}}, M_m)$ and mixture $\bar{p} = \sum_{m=1}^H \pi_m p^{(m)}$. We maximize the Bayesian Active Learning by Disagreement (BALD / generalized Jensen–Shannon) mutual information
$$I(Y; M \mid C_{\text{query}}) = H(\bar{p}) - \sum_{m=1}^H \pi_m H(p^{(m)}) = \sum_{m=1}^H \pi_m D_{\text{KL}}\!\left(p^{(m)} \,\|\, \bar{p}\right) \in \left[0, \min(\log K, \log H)\right]$$
over a dense bank of $1{,}600$ real $20\times 20$ `Amplitude2` windows on `scan_main_0000.ibw` subject to strict pairwise spatial non-overlap ($\|(r_a, c_a) - (r_b, c_b)\|_2 \ge 20\text{ px}$) via contrast-seeded greedy forward maximization + 1-swap local exchange.

### 4.2 Unperformed Prospective Experimental Recommendations & Sequential Validation
*(Epistemic Distinction: The montages below are **unperformed prospective experimental query recommendations** synthesized from real `scan_main_0000.ibw` windows to maximally adjudicate competing policies in a future autonomous microscopy query; sequential curves are validated against synthetic and empirical ground-truth oracles.)*

1. **Single-Query Adjudication of the 3 GPT Policies (`gpt_0` vs. `gpt_1` vs. `gpt_2`):**
   - **Synthesized Optimal 20-Patch Montage:** Achieves **$I(Y; M \mid C_{\text{opt}}^*) = 1.0330\text{ nats}$ (`1.490 bits`, `94.0%` of the theoretical upper bound $\log 3 = 1.0986\text{ nats}$)**, compared to $0.6375 \pm 0.089\text{ nats}$ for spatially non-overlapping random montages (**`1.62x` single-shot information gain**, Kemeny rank disagreement $= 0.560$).
   - **Disjoint Predicted Physical Targets in $C_{\text{opt}}^*$:**
     - Under `gpt_0` policy $\to$ Slot `#0` at scan `(r=138, c=48)` (sharp $180^\circ$ ferroelectric domain-wall junction, $P = 0.992$).
     - Under `gpt_1` policy $\to$ Slot `#3` at scan `(r=42, c=144)` (low-entropy smooth ferroelectric plateau).
     - Under `gpt_2` policy $\to$ Slot `#9` at scan `(r=210, c=54)` (trench-free high-floor fine-textured single domain).

2. **Within-Trace Mechanistic Disentanglement (`Saliency-Only` vs. `Morphology-Only` vs. `Joint MAP` vs. `Sloppy-Cone Boundary Witness`):**
   - **`gpt_0` Symmetry-Breaking Montage:** BALD $= \mathbf{0.4540\text{ nats}}$ vs. $0.1375\text{ nats}$ random (**`3.30x` gain**).
   - **`gpt_1` Symmetry-Breaking Montage:** BALD $= \mathbf{0.3627\text{ nats}}$ vs. $0.0781\text{ nats}$ random (**`4.64x` gain**, splitting 3/4 competing mechanisms onto distinct Top-1 winners).
   - **`gpt_2` Symmetry-Breaking Montage:** BALD $= \mathbf{0.4526\text{ nats}}$ vs. $0.1372\text{ nats}$ random (**`3.30x` gain**).

3. **Sequential Bayesian Active Identification Benchmark ($H = 10$ AFM Policy Ensemble, 60 Paired Trials):**
   - Across `gpt_0` and `sim_3` ground-truth oracles, BALD active querying collapses posterior entropy by $>75\%$ in **`1` query vs. `2` random queries (`2.00x` sample-efficiency speedup)**. By Query 5, active BALD reduces residual posterior entropy by **`26x–80x`** (`0.001–0.002` nats vs. `0.065–0.081` nats for random queries) and reaches **`100.0%` held-out test Top-1 agreement** with the oracle (vs. `95.7%–99.1%` for random queries).

---

## 5. Ground-Truth Synthetic Control Verification (`results/discovery/synthetic_ground_truth_validation.json`)

All four modules were validated on known synthetic ground-truth policies evaluated on real 20-patch AFM candidate sets:
- **Control 1 (Deterministic Cone Recovery):** Exact Farkas certification $V_{\text{pair}}^* = 0.0$, primal–dual gap $= 0.0$, Euclidean Chebyshev L2 center cosine similarity with true sparse morphology vector $= \mathbf{0.99997}$.
- **Control 2 (Collinear Pair Identifiability):** On a $r = 0.9999$ collinear feature pair (`cond = 29,572`), `identifiability.py` flags both collinear coordinates as `sign_ambiguous` (preventing false sign claims) while certifying both orthogonal features as `guaranteed_positive` and `guaranteed_negative`.
- **Control 3 (Contextual Oddball Recovery):** Recovers IIA-breaking within-montage outlier utility, cutting 5-fold held-out log-loss from `1.917` (stationary linear) to **`1.061`** (`law_c_contextual_only`).
- **Control 4 (Causal Sequential Novelty Recovery):** Chronological step-permutation test detects genuine sequential memory at **$p = 0.0244$** while properly rejecting false-positive memory on all memoryless agents.
