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

## 3. Cauchy–Schwarz Heterogeneity Proof & Revealed-Preference Acyclicity
For any shared stochastic policy $p_t$ applied twice to identical candidate sets, $\mathbb{E}[\text{Agree}] = \frac{1}{N}\sum_t \sum_j p_{t,j}^2 \ge 1/K = 5\%$. Observing `1/100` agreement between `gpt_0` and `gpt_1` ($p = 0.0005$ vs. pooled Herfindahl expectation `9.74`; 3-GPT LRT `494.67`, $p = 0.0066$) refutes a single trace-invariant objective. Within-trace revealed-preference graphs are 100% SARP-acyclic (`0` cycles, Houtman–Maks `1.0000`), whereas pooling creates `99` WARP 2-cycles (`p = 0.0040`).

## 4. Luce-IIA Strictly Pixel-Disjoint 4-Quadrant Spatial CV
Partitioning the $256 \times 256$ scan at geometric `(128, 128)` with a 20-px boundary buffer restricts training steps ($y_t \in R_{-q}$) to the subpool $M_t = C_t \cap R_{-q}$. By Luce's IIA, $P_\beta(j \mid C_t, y_t \in R_{-q}) = \exp(R_\beta(x_{t,j})) / \sum_{k \in C_t \cap R_{-q}} \exp(R_\beta(x_{t,k}))$ is strictly unbiased with verified **0.00-px overlap** between all training candidates (chosen and unchosen) and $R_q$.

## 5. Reward Identifiability Geometry & Prospective BALD Active Query Design
- **Farkas Dual LP:** Minimizes scale-free pairwise margin slack across all $1,900$ within-step inequalities ($\text{gap} \le 2.1 \times 10^{-15}$), proving `sim_0..2` are exact ($V^* = 0.0000$) vs. irreducible conflict in `gpt_0..2` ($0.22\text{–}0.43$).
- **Fisher Spectrum & Profile Likelihood Bounds:** The Fisher Information Matrix $I(\hat{\beta}) = \sum_t \Phi_t^\top(\text{diag}(p_t) - p_t p_t^\top)\Phi_t$ yields participation dimension $d_{\text{eff}} = (\sum \lambda_k)^2 / \sum \lambda_k^2$ (`6.66, 4.76, 4.39`); 95% profile bounds $[\beta_j^{\min}, \beta_j^{\max}]$ over $\{\beta : \ell(\beta) \ge \ell(\hat{\beta}) - \frac{1}{2}\chi^2_{1,0.95}\}$ separate sign-invariant drivers from collinear ambiguities while confirming small predictive variation ($\sup \overline{d}_{\text{TV}} \le 0.080$).
- **BALD Optimal Query Selection:** Selects non-overlapping (`>= 20 px`) 20-patch candidate montages maximizing mutual information $I(Y; M \mid C_{\text{query}}) = H(\bar{p}) - \sum_m w_m H(p^{(m)})$ (`1.0330` nats = `94.0%` of $\ln 3$).
- **Exact Tie-Invariant Metrics & 66+62 AFM Basis:** Exact tie-averaged ranks (`scipy.stats.rankdata(..., method='average')`) ensure machine-precision equivariance ($\le 4.44 \times 10^{-16}$) and exact `5.0% / 15.0% / 0.1799` random baselines across 66 global-scale + 62 per-patch-autoscaled (`PPN`) AFM descriptors with strict in-fold $(R^{-1})_{jj}$ VIF pruning.
