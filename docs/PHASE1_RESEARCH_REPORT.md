# Phase 1: Research Report — ORCA (arXiv:2410.13735)

**Paper Title:** Generative Conformal Prediction with Optimized Coverage Allocation  
**Authors:** Minxing Zheng, Shixiang Zhu (Carnegie Mellon University)  
**Venue:** Advances in Neural Information Processing Systems (NeurIPS 2026)  
**arXiv:** [2410.13735](https://arxiv.org/abs/2410.13735)  
**Official Repository:** [github.com/Minxing-Zheng/ORCA](https://github.com/Minxing-Zheng/ORCA) (v1.0.0; legacy `pcp-vcr` tag)  
**Source Material Read:** Complete camera-ready LaTeX source ([main.tex](file:///d:/Projects/Neurips/ORCA-Reproduction/paper/latex_src/main.tex)) and PDF ([ORCA_2410.13735.pdf](file:///d:/Projects/Neurips/ORCA-Reproduction/paper/ORCA_2410.13735.pdf)).

---

## 1. Executive Summary & Central Claims

Conventional conformal prediction (CP) methods often produce overly conservative prediction sets when the conditional distribution $p(Y \mid X)$ is multimodal, skewed, or heterogeneous. The paper identifies two root causes: (i) limited expressiveness of point/quantile predictors, and (ii) simplistic scalar nonconformity scores that discard local distributional geometry.

**ORCA** (*Optimized Ranking and Coverage Allocation*) addresses both axes simultaneously via a three-stage generative conformal prediction framework:
1. **Stage 1 (Exploration with Sampling & Density Ranking):** Draw $K$ conditional samples $\{\hat{Y}_{i,k}\}_{k=1}^K \sim \hat{p}(\cdot \mid X_i)$ and rank them by local density using average $m$-nearest-neighbor ($m$-NN) distance (smallest distance = densest region = rank $r=1$).
2. **Stage 2 (Optimal Coverage Allocation):** On an exploration split $\mathcal{D}_{\text{explore}}$ ($n_1$ points), optimize a vector of rank-dependent radii $Q_r(\beta_r)$ to minimize a proxy volume $\sum_{r=1}^K Q_r(\beta_r)^d$ subject to covering at least $1 - \alpha$ of $\mathcal{D}_{\text{explore}}$. Reformulated as an exact Mixed-Integer Linear Program (**ORCA-MILP**) with two scalable approximations (**ORCA-LP** and **ORCA-Greedy**).
3. **Stage 3 (Split-Conformal Calibration):** Holding the rank-dependent threshold direction fixed, rescale all radii by a single scalar $t_\alpha$ computed on a disjoint calibration split $\mathcal{D}_{\text{calib}}$ ($n_2$ points) to guarantee exact finite-sample marginal coverage $\Pr(Y_{\text{test}} \in \hat{\mathcal{C}}_{\text{ORCA}}(X_{\text{test}})) \ge 1 - \alpha$.

### Central Claims in the Paper
1. **Exact MILP Equivalence (Theorem 3.2):** The quantile allocation problem (Eq. 4) is exactly equivalent to the MILP (Eq. 5), yielding a globally optimal Stage 2 solution.
2. **Exact Finite-Sample Validity (Theorem 3.3):** Under exchangeability of $\mathcal{D}_{\text{calib}}$ and $(X_{\text{test}}, Y_{\text{test}})$, ORCA guarantees $\Pr(Y_{\text{test}} \in \hat{\mathcal{C}}_{\text{ORCA}}(X_{\text{test}})) \ge 1 - \alpha$ regardless of whether Stage 2 is solved exactly (MILP) or approximately (LP, Greedy).
3. **Asymptotic Oracle Optimality (Proposition 3.4 & Theorem 3.5):** As $K, n_1, n_2 \to \infty$ (with $m \to \infty, m/K \to 0$), the $m$-NN ranking recovers the true density ordering and the ORCA prediction set converges in Lebesgue symmetric difference to the oracle $(1-\alpha)$ Highest-Density Region (HDR) $L_{\tau^\star}(x) = \{y : p(y \mid x) \ge \tau^\star(x)\}$.
4. **Empirical Efficiency Gains (Section 4 & Appendix E):**
   - **Synthetic (6 datasets, Table 2):** ORCA achieves nominal 90% coverage while attaining the smallest set size on 5 of 6 datasets (Circles, Moon, S-shape, Spiral, Roll) and outperforming PCP on all 6 (beating PCP by ~5%–17% in set size; second only to CDSplit on Mixture Gaussian).
   - **MNIST-VAE (Section 4.2 & Table 7):** Achieves nominal coverage with lower Off-Class Rate (OCR) than PCP across all 4 metrics (e.g., 0.16 vs. 0.22 in main text; 0.123 vs. 0.178 latent $\ell_2$, 0.019 vs. 0.062 learned latent metric in Table 7).
   - **Real Data (9 datasets, Table 3):** Achieves nominal 90% coverage and smallest set size on 8 of 9 datasets (Fb1, Fb2, Blog, MEPS 19/20/21, Bike, Temperature; CHR wins on Bio), with dramatic reductions on skewed/complex datasets (e.g., Blog: 3.61 vs. PCP 8.27; Fb1: 3.70 vs. PCP 7.79; Bike: $0.36 \times 10^{-3}$ vs. PCP $0.46 \times 10^{-3}$).
   - **Scalable Approximations (Table 6):** ORCA-Greedy matches ORCA-MILP efficiency on S-shape ($0.32$ vs. $0.32$ at $K=20$) while reducing Stage 2 runtime from $23.15\text{ s}$ to $0.06\text{ s}$ (and satisfies a $(1 + \log \tau)$ weighted partial set-cover approximation bound on the Stage 2 proxy).

---

## 2. Mathematical Formulation

### 2.1 Stage 1: Density-Proxy Ranking & Residual Vectors
Given holdout data $\mathcal{D} = \mathcal{D}_{\text{explore}} \cup \mathcal{D}_{\text{calib}}$ with $|\mathcal{D}_{\text{explore}}| = n_1$, $|\mathcal{D}_{\text{calib}}| = n_2$:
- For each $(X_i, Y_i)$, sample $\{\hat{Y}_{i,k}\}_{k=1}^K \sim \hat{p}(\cdot \mid X_i)$.
- Compute pairwise distances $D_i(k, l) = \|\hat{Y}_{i,k} - \hat{Y}_{i,l}\|$ and average $m$-nearest-neighbor distance:
  $$\bar{D}_{i,k} = \frac{1}{m} \sum_{l=1}^m D_i(k, (l)).$$
- Sort samples by increasing $\bar{D}_{i,k}$ (Eq. 2): $\bar{D}_{i,j(1)} \le \cdots \le \bar{D}_{i,j(K)}$, so $j(1)$ is in the highest-density region and $j(K)$ is most isolated.
- Form the ranked residual vector (Eq. 3):
  $$E_i = (E_{i,1}, \dots, E_{i,K}), \quad E_{i,r} = \|Y_i - \hat{Y}_{i,j(r)}\|.$$

### 2.2 Stage 2: Optimal Coverage Allocation & MILP Reformulation
Let $Q_r(\beta_r)$ denote the empirical $(1 - \beta_r)$-quantile of $\{E_{1,r}, \dots, E_{n_1,r}\}$, and $d = \dim(Y)$. The additive volume proxy optimization (Eq. 4) is:
$$\min_{\beta} \sum_{r=1}^K \bigl(Q_r(\beta_r)\bigr)^d \quad \text{s.t.} \quad \frac{1}{n_1} \sum_{i=1}^{n_1} \max_{r \in [K]} \mathbbm{1}\{E_{i,r} \le Q_r(\beta_r)\} \ge 1 - \alpha.$$

**Exact MILP (Eq. 5):** Let $E_{(1),r} \le \cdots \le E_{(n_1),r}$ be the order statistics of column $r$ (with $E_{(0),r} = 0$ in Appendix C). Define incremental costs $c_{r,\ell} = E_{(\ell),r}^d - E_{(\ell-1),r}^d$, coverage indicators $a_{i,r,\ell} = \mathbbm{1}\{E_{i,r} \le E_{(\ell),r}\}$, and quota $\tau = \lceil n_1(1-\alpha) \rceil$:
$$\min_{z, y} \sum_{r=1}^K \sum_{\ell=1}^{n_1} c_{r,\ell} z_{r,\ell}$$
$$\text{s.t.} \quad y_i \le \sum_{r=1}^K \sum_{\ell=1}^{n_1} a_{i,r,\ell} z_{r,\ell} \;\; (\forall i), \quad \sum_{i=1}^{n_1} y_i \ge \tau, \quad z_{r,\ell} \ge z_{r,\ell+1}, \quad z_{r,\ell}, y_i \in \{0, 1\}.$$

**Approximations (Appendix C):**
- **ORCA-LP:** Relax $z_{r,\ell}, y_i \in [0, 1]$, solve the LP, and scan threshold cutoffs $\gamma \in \{0, 1\} \cup \{\tilde{z}_{r,\ell}\}$ in decreasing order until $|U^{(\gamma)}| \ge \tau$.
- **ORCA-Greedy:** Jump-based weighted partial set cover. From current level vector $\ell$, iteratively select $(r^\star, h^\star) = \arg\max_{r, h > \ell_r} \frac{\Delta_{\text{cov}}(r, h)}{\Delta_{\text{cost}}(r, h)}$ until $|U(\ell)| \ge \tau$, followed by backward pruning to remove redundant level expansions.

### 2.3 Stage 3: Split-Conformal Calibration
Holding Stage 2 thresholds $Q_r(\hat{\beta}_r)$ fixed, compute scalar nonconformity scores on $\mathcal{D}_{\text{calib}}$ (Eq. 6):
$$S_i := \min_{r \in [K]} \frac{E_{i,r}}{Q_r(\hat{\beta}_r)}, \quad i \in \mathcal{D}_{\text{calib}}.$$
Compute the conformal scaling factor (Eq. 7):
$$t_\alpha := \min \left\{ \tau : \frac{1}{n_2 + 1} \sum_{i=1}^{n_2} \mathbbm{1}\{S_i \le \tau\} \ge 1 - \alpha \right\}.$$
Deploy final per-rank radii $R_r(\alpha) := t_\alpha \, Q_r(\hat{\beta}_r)$ and prediction set (Eq. 8):
$$\hat{\mathcal{C}}_{\text{ORCA}}(X_{\text{test}}) = \bigcup_{r=1}^K \left\{ y : \|y - \hat{Y}_{\text{test}, j(r)}\| \le R_r(\alpha) \right\}.$$

---

## 3. Experimental Setup, Datasets, Baselines & Metrics

### 3.1 Datasets
- **Synthetic (6 datasets, Table 2):** Circles, Moon, S-shape, Spiral, Roll (all 1D $X$, 1D $Y$), and Mixture Gaussian (2D $Y$). Note: `Unbalanced clusters` also appears in Figure 5 visualization. Split: $n_{\text{train}} = 3000$, $n_{\text{explore}} = 500$, $n_{\text{calib}} = 500$, $n_{\text{test}} = 1000$, averaged over 30 runs.
- **Semi-synthetic (MNIST-VAE):** $X \in \{0,\dots,9\}$, $Y =$ digit image, VAE latent dim 16, $K=40$, 30 runs.
- **Real-world (9 datasets, Table 1 & Table 3):** Blog ($d_x=280, N=52{,}397$), Fb1 ($53, 40{,}948$), Fb2 ($53, 81{,}311$), MEPS 19/20/21 ($139, \sim 16\text{k}$), Bio ($9, 45{,}730$), Temperature ($21, 7{,}590$), and NYC Bike ($d_x=11, d_y=2, N=735{,}502$). Split: $n_{\text{explore}} = 500$, $n_{\text{calib}} = 500$, $n_{\text{test}} = 1000$, remainder for training; 30 runs.

### 3.2 Base Generative Models & Hyperparameters
- **Target miscoverage:** $\alpha = 0.1$ (90% nominal coverage).
- **Sample count $K$:** $K = 20$ (all experiments except Bike $K = 50$ and MNIST $K = 40$).
- **Neighbor parameter $m$:** Paper states $m = \lceil \sqrt{K} \rceil$ (for $K=20$, $m=5$).
- **1D Base Model (Paper Appendix D.1):** Quantile Regression Forest (QRF) with 100 trees, `min_samples_leaf=50`, quantile grid $0.01, \dots, 0.99$.
- **Multivariate / Density Base Model:** Mixture Density Network (MDN) with 10 Gaussian components, dropout 0.2, hidden layers `(100, 100)`, 500 epochs (`cde` package).

### 3.3 Baselines
CQR (Romano et al., 2019), CHR (Sesia & Romano, 2021), DCP / DCP-CQR (Chernozhukov et al., 2021), DistSplit & CDSplit (Izbicki et al., 2020), PCP (Wang et al., 2023), CRD (Tumu et al., 2024), R2CCP (Guha et al., 2024).

### 3.4 Evaluation Metrics
1. **Marginal Coverage (`Cover`):** $\frac{1}{n_{\text{test}}} \sum_i \mathbbm{1}\{Y_i \in \hat{\mathcal{C}}(X_i)\}$.
2. **Worst-Slab Conditional Coverage (`Cond_Cover` / WSC):** Minimum empirical coverage over random projection slabs $a \le v^\top X \le b$ containing at least fraction $\delta$ of test points.
3. **Efficiency (`Eff`):** Mean Lebesgue measure $\mu(\hat{\mathcal{C}}(X_i))$ of the union of balls/intervals (overlapping regions merged).
4. **Off-Class Rate (`OCR`, MNIST only):** Probability that images from classes $\ne X$ appear in the prediction set.

---

## 4. Key Reference Numbers from the Paper

### Synthetic Benchmark (Table 2, mean $\pm$ SE over 30 runs, $\alpha=0.1, K=20$)
| Dataset | PCP Cover | PCP Eff | **ORCA Cover** | **ORCA Eff** | Best Other Eff |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Circles | $0.90\pm0.01$ | $0.68\pm0.31$ | $0.90\pm0.01$ | **$0.63\pm0.24$** | CDSplit $0.72\pm0.04$ |
| Moon | $0.90\pm0.01$ | $0.35\pm0.04$ | $0.90\pm0.02$ | **$0.29\pm0.04$** | CRD $0.33\pm0.03$ |
| S-shape | $0.90\pm0.02$ | $0.58\pm0.01$ | $0.90\pm0.01$ | **$0.51\pm0.05$** | CDSplit $1.16\pm0.11$ |
| Spiral | $0.90\pm0.01$ | $6.27\pm0.68$ | $0.90\pm0.01$ | **$5.96\pm0.57$** | CDSplit $10.67\pm0.98$ |
| Roll | $0.90\pm0.01$ | $4.67\pm0.57$ | $0.90\pm0.02$ | **$4.46\pm0.58$** | CDSplit $8.50\pm0.48$ |
| Mix-Gaussian | $0.90\pm0.01$ | $7.84\pm0.53$ | $0.90\pm0.02$ | $7.66\pm0.58$ | **CDSplit $6.89\pm0.19$** |

### Solver Runtime–Efficiency Tradeoff on S-shape (Table 6, 10 runs)
| Method | $K=10$ (s / Eff) | $K=15$ (s / Eff) | $K=20$ (s / Eff) | $K=25$ (s / Eff) |
| :--- | :---: | :---: | :---: | :---: |
| PCP | 0.00 / 0.75 | 0.00 / 0.48 | 0.00 / 0.37 | 0.00 / 0.34 |
| ORCA-MILP | 11.95 / 0.67 | 16.97 / 0.35 | 23.15 / 0.32 | 40.96 / 0.31 |
| ORCA-LP | 1.50 / 0.67 | 2.88 / 0.37 | 5.22 / 0.34 | 8.94 / 0.36 |
| ORCA-Greedy | 0.02 / 0.66 | 0.03 / 0.35 | 0.06 / 0.32 | 0.09 / 0.32 |

### Official Repository README Benchmark (S-shape, `QuantileNet`, $n=5000$, $n_{\text{calib}}=2000$, 5 runs)
| Method | Coverage | Set size | Runtime / run |
| :--- | :---: | :---: | :---: |
| ORCA-MILP (60s limit) | 0.913 | 0.521 | 61.0 s |
| ORCA-LP | 0.914 | 0.534 | 7.1 s |
| ORCA-Greedy | 0.910 | 0.493 | 4.7 s |
| PCP | 0.908 | 0.570 | < 0.1 s |
