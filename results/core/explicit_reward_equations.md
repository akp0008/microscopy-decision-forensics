# Explicit Inferred Reward Equations (Challenge 1.3: Decision-Making Forensics)

**Author:** Ayush Kumar Pandey, Department of Physics, Indian Institute of Technology Roorkee, India

For every decision trace $g$, candidate choice probabilities follow the conditional-logit (Plackett–Luce) law:
$$P^{(g)}(j \mid C_t) = \frac{\exp\!\left(R^{(g)}(x_{t,j})\right)}{\sum_{k=1}^{20} \exp\!\left(R^{(g)}(x_{t,k})\right)}, \qquad R^{(g)}(x) = \sum_{m} \beta_m^{(g)} \, \tilde{\phi}_m(x),$$
where $\tilde{\phi}_m(x) = (\phi_m(x) - \mu_m)/\sigma_m$ is standardized strictly inside training folds. Descriptors prefixed `raw:` are computed on globally min–max normalized `[0, 1]` `Amplitude2` patches (`19.61 nm/px`); descriptors prefixed `ppn:` are computed after independent per-patch `[0, 1]` min–max autoscaling (matching default `matplotlib.axes.Axes.imshow(patch, cmap='gray')` rendering, evaluated on full 20-candidate sets against the 5.0% random baseline).

---

## 1. Actual GPT Decision Traces (`gpt_0`, `gpt_1`, `gpt_2`)

### Trace `gpt_0`

- **Distilled 5-term Closed-Form Utility** ($\lambda_2 = 0.003$):
  `R(x) = +1.415 * z(raw:grad_p90) -0.573 * z(raw:hess_ridge_index) -0.595 * z(ppn:morph_otsu_sep) -1.239 * z(raw:grad_edge_density_abs) +0.651 * z(raw:hess_valley_energy)`
- **Strict 5-Fold Blocked OOF Performance (5-term distilled):** Top-1 = **19.0%** (95% CI [12.0%, 27.0%]), Top-3 = **55.0%**, MRR = **0.400**, Choice Log-Loss = **2.522** (-15.8% vs random 2.996). *(Full 128-feature L2 Raw+PPN OOF: Top-1 = 30.0%, LL = 2.120.)*

| Term | Descriptor $\phi_m$ | Weight $\hat{\beta}_m$ | 95% Bootstrap CI | Sign Stable? | Physical Meaning (DART-PFM `Amplitude2`) |
|---|---|---:|---:|:---:|---|
| 1 | `raw:grad_p90` | `+1.415` | `[+1.078, +1.828]` | Yes | 90th-percentile interior gradient magnitude (sharp wall strength) |
| 2 | `raw:hess_ridge_index` | `-0.573` | `[-0.852, -0.308]` | Yes | Smoothed Hessian ridge/wall index (|l1|-|l2|)/(|l1|+|l2|) |
| 3 | `ppn:morph_otsu_sep` | `-0.595` | `[-0.806, -0.391]` | Yes | [Per-patch autoscaled imshow] Otsu bimodality separability (between-class / total variance) |
| 4 | `raw:grad_edge_density_abs` | `-1.239` | `[-1.587, -0.912]` | Yes | Edge-pixel fraction with |grad I| > 0.04 |
| 5 | `raw:hess_valley_energy` | `+0.651` | `[+0.263, +1.049]` | Yes | Mean positive Hessian eigenvalue max(l1, 0) (dark-trench strength) |

### Trace `gpt_1`

- **Distilled 5-term Closed-Form Utility** ($\lambda_2 = 0.1$):
  `R(x) = -0.400 * z(ppn:hess_valley_energy) +0.328 * z(ppn:int_p05) -0.617 * z(raw:hess_gauss_curv_abs) -0.397 * z(raw:int_skew) -0.395 * z(ppn:grad_edge_density_abs)`
- **Strict 5-Fold Blocked OOF Performance (5-term distilled):** Top-1 = **31.0%** (95% CI [22.0%, 40.0%]), Top-3 = **58.0%**, MRR = **0.481**, Choice Log-Loss = **2.380** (-20.6% vs random 2.996). *(Full 128-feature L2 Raw+PPN OOF: Top-1 = 35.0%, LL = 2.374.)*

| Term | Descriptor $\phi_m$ | Weight $\hat{\beta}_m$ | 95% Bootstrap CI | Sign Stable? | Physical Meaning (DART-PFM `Amplitude2`) |
|---|---|---:|---:|:---:|---|
| 1 | `ppn:hess_valley_energy` | `-0.400` | `[-0.660, -0.137]` | Yes | [Per-patch autoscaled imshow] Mean positive Hessian eigenvalue max(l1, 0) (dark-trench strength) |
| 2 | `ppn:int_p05` | `+0.328` | `[+0.137, +0.523]` | Yes | [Per-patch autoscaled imshow] 5th-percentile global Amplitude2 (dark domain-wall trench depth) |
| 3 | `raw:hess_gauss_curv_abs` | `-0.617` | `[-0.857, -0.392]` | Yes | Mean Gaussian curvature magnitude sqrt(|l1*l2|) |
| 4 | `raw:int_skew` | `-0.397` | `[-0.638, -0.162]` | Yes | Intensity skewness (<0: dark trench in bright domain; >0: bright peak) |
| 5 | `ppn:grad_edge_density_abs` | `-0.395` | `[-0.627, -0.137]` | Yes | [Per-patch autoscaled imshow] Edge-pixel fraction with |grad I| > 0.04 |

### Trace `gpt_2`

- **Distilled 5-term Closed-Form Utility** ($\lambda_2 = 0.1$):
  `R(x) = -0.704 * z(raw:psd_low_frac) +0.928 * z(ppn:glcm_dissimilarity) +0.543 * z(raw:aniso_orient_cos2) -0.447 * z(raw:hess_gauss_curv_abs) +0.243 * z(raw:int_kurt)`
- **Strict 5-Fold Blocked OOF Performance (5-term distilled):** Top-1 = **50.0%** (95% CI [40.0%, 60.0%]), Top-3 = **77.0%**, MRR = **0.661**, Choice Log-Loss = **1.623** (-45.8% vs random 2.996). *(Full 128-feature L2 Raw+PPN OOF: Top-1 = 49.0%, LL = 1.609.)*

| Term | Descriptor $\phi_m$ | Weight $\hat{\beta}_m$ | 95% Bootstrap CI | Sign Stable? | Physical Meaning (DART-PFM `Amplitude2`) |
|---|---|---:|---:|:---:|---|
| 1 | `raw:psd_low_frac` | `-0.704` | `[-0.985, -0.438]` | Yes | 2D PSD low-frequency power fraction (k <= 0.12 cyc/px, lambda > 163 nm) |
| 2 | `ppn:glcm_dissimilarity` | `+0.928` | `[+0.716, +1.146]` | Yes | [Per-patch autoscaled imshow] GLCM dissimilarity (mean |i-j| across adjacent pixels) |
| 3 | `raw:aniso_orient_cos2` | `+0.543` | `[+0.358, +0.750]` | Yes | Dominant orientation cos(2*theta) (+1: horiz/vert, -1: diag) |
| 4 | `raw:hess_gauss_curv_abs` | `-0.447` | `[-0.701, -0.222]` | Yes | Mean Gaussian curvature magnitude sqrt(|l1*l2|) |
| 5 | `raw:int_kurt` | `+0.243` | `[-0.053, +0.404]` | No | Excess kurtosis (heavy-tailed isolated defect vs smooth plateau) |

---

## 2. Simulated Benchmark Traces (`sim_0`–`sim_6`; Undisclosed Official Objectives)

| Trace | Distilled 5-Term OOF Top-1 | 5-Term OOF LL | Full L2 Raw+PPN Top-1 | Top-3 Dominant Terms in Distilled Utility |
|---|---:|---:|---:|---|
| `sim_0` | **93.0%** | 0.185 | 85.0% | `raw:int_mean` (+10.13), `raw:int_p05` (+1.99), `raw:rough_rq` (+1.04) |
| `sim_1` | **94.0%** | 0.153 | 88.0% | `raw:int_mean` (-6.78), `raw:tex_shannon_entropy_global` (-4.79), `ppn:int_p05` (-2.51) |
| `sim_2` | **92.0%** | 0.258 | 85.0% | `raw:tex_shannon_entropy_global` (-3.03), `raw:rough_rq` (-8.04), `raw:hess_valley_energy` (-3.29) |
| `sim_3` | **68.0%** | 0.862 | 62.0% | `raw:spat_center_to_border_grad` (+5.42), `ppn:glcm_dissimilarity` (-0.92), `raw:curv_laplacian_energy` (+0.41) |
| `sim_4` | **82.0%** | 0.449 | 70.0% | `raw:aniso_coherence` (+8.63), `raw:aniso_orient_cos2` (+6.78), `ppn:grad_p90` (+0.31) |
| `sim_5` | **90.0%** | 0.415 | 75.0% | `raw:aniso_coherence` (+6.32), `raw:aniso_orient_cos2` (-5.47), `raw:hess_ridge_index` (+0.82) |
| `sim_6` | **56.0%** | 1.393 | 57.0% | `raw:grad_to_std_ratio` (+1.20), `raw:psd_spectral_centroid` (+0.67), `raw:aniso_coherence` (+0.69) |
