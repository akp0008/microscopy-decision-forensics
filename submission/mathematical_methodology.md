# Mathematical Formulation & Forensic Methodology
**Microscopy Hackathon 3 — Challenge 1.3: Decision-Making Forensics**  
**Author:** Ayush Kumar Pandey — Department of Physics, Indian Institute of Technology Roorkee, India

---

## 1. Discrete-Choice Inverse Problem (Plackett–Luce / Conditional Logit)
At each decision step $t \in \{1, \dots, N\}$, the agent observes an ordered candidate set $C_t = (x_{t,1}, \dots, x_{t,K})$ of $K = 20$ AFM patches ($20 \times 20$ pixels, $392 \times 392\,\text{nm}$) and selects $y_t \in \{1, \dots, K\}$. Under a Plackett–Luce random-utility law,
$$P_\beta(j \mid C_t) = \frac{\exp\!\big(\beta^\top z(\phi(x_{t,j}))\big)}{\sum_{k \in M_t} \exp\!\big(\beta^\top z(\phi(x_{t,k}))\big)},$$
where $z(\phi(x)) = (\phi(x) - \mu_{\text{tr}}) \oslash \sigma_{\text{tr}}$ is standardized strictly on active training candidates.

## 2. Exact Nonnegative-Split L1/ElasticNet Optimization & Nonlinear Benchmarks
Minimizing the regularized choice NLL $\mathcal{L}(\beta) + \frac{\lambda_2}{2}\|\beta\|_2^2 + \lambda_1\|\beta\|_1$ for $\lambda_1 > 0$ decomposes $\beta = u - v$ ($u, v \ge 0$) so $\|\beta\|_1 = \mathbf{1}^\top(u+v)$ is smooth and linear, enabling bound-constrained `L-BFGS-B` to attain exact KKT sparsity 50×–100× faster than first-order FISTA. Nonlinear benchmarks comprise custom listwise-softmax LightGBM (exact gradient $p_{t,j} - \mathbb{1}[j=y_t]$, diagonal Hessian $\max(p_{t,j}(1-p_{t,j}), 10^{-6})$) and a 2-layer tanh Conditional MLP via analytic backpropagation + `L-BFGS-B`.

## 3. Cauchy–Schwarz Agreement Bound, Consistency & Temporal Controls
Under the null assumption of independent draws from a shared 20-way choice distribution $p_t$, Cauchy–Schwarz bounds expected exact-match agreement at $\mathbb{E}[\text{Agree}] = \frac{1}{N}\sum_t \sum_j p_{t,j}^2 \ge 1/K = 5\%$ (`9.74/100` under empirical pooled concentration). Observing `1/100` agreement between `gpt_0` and `gpt_1` does not mathematically disprove a shared stochastic policy, but provides strong statistical evidence against it ($p = 0.0371$ vs. 5% floor; $p = 0.0005$ vs. pooled concentration; 3-GPT permutation LRT `494.67`, $p = 0.0066$). Within individual GPT traces, no preference cycles are observed among sparse recurring/overlapping candidates (`0` cycles vs. `99/118` pairwise reversals when pooled, $p = 0.0040$), and chronological-permutation controls find no detectable sequential history dependence ($p = 0.18\text{–}0.99$).

## 4. Zero-Pixel-Overlap 4-Quadrant Spatial Cross-Validation
Partitioning the $256 \times 256$ scan at geometric `(128, 128)` with a 20-px boundary buffer restricts training steps ($y_t \in R_{-q}$) to the subpool $M_t = C_t \cap R_{-q}$. Under Luce IIA, conditioning training on $y_t \in R_{-q}$ is unbiased with verified **0.00-px overlap** between all training candidates (chosen and unchosen) and $R_q$. Headline spatial scores are evaluated on full 20-candidate sets against the `5.0%` random baseline (any regional sub-pool evaluation has a distinct `~19–20%` variable-$K$ random baseline and is never compared directly to full-20 accuracy).

## 5. Identifiability Geometry, Prospective Query Simulation & Tie-Invariant Equivariance
- **Linear-Feasibility Dual LP:** Minimizes scale-free pairwise margin slack across all $1,900$ within-step inequalities ($\text{gap} \le 2.1 \times 10^{-15}$). Zero slack on `sim_0..2` ($V^* = 0.0000$) contrasts with positive slack on `gpt_0..2` (`0.22–0.43`), indicating departure from deterministic linearity in the 16-feature basis (nonlinearity, context effects, omitted cues, or choice noise).
- **Fisher Spectrum & Profile Likelihood Bounds:** The Fisher matrix $I(\hat{\beta}) = \sum_t \Phi_t^\top(\text{diag}(p_t) - p_t p_t^\top)\Phi_t$ yields participation dimensions $d_{\text{eff}} = 6.66, 4.76, 4.39$; 95% profile bounds separate sign-invariant drivers from collinear ambiguities while confirming small predictive variation ($\sup \overline{d}_{\text{TV}} \le 0.080$ under `36%–68%` boundary shifts).
- **Model-Simulated Prospective Query Selection:** Selects non-overlapping (`>= 20 px`) 20-patch montages maximizing mutual information $I(Y; M \mid C_{\text{query}}) = H(p_{\text{mix}}) - \sum_m w_m H(p^{(m)})$ (`1.0330` nats = `94.0%` of $\ln 3$), evaluated solely with fitted models and synthetic oracles (actual GPT was not re-queried).
- **Exact Tie-Invariant Metrics & 66+62 AFM Basis:** Tie-averaged ranks (`scipy.stats.rankdata(..., method='average')`) ensure machine-precision equivariance ($\le 4.44 \times 10^{-16}$) and exact `5.0% / 15.0% / 0.1799` random baselines across 66 global + 62 per-patch-autoscaled AFM descriptors with strict in-fold $(R^{-1})_{jj}$ VIF pruning.
