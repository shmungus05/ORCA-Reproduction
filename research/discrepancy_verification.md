# Phase 2.1: Discrepancy Verification & Official Claim Audit

**Paper:** *Generative Conformal Prediction with Optimized Coverage Allocation (ORCA)* — Minxing Zheng & Shixiang Zhu (NeurIPS 2026, [arXiv:2410.13735](https://arxiv.org/abs/2410.13735))  
**Paper Source Verified:** [paper/latex_src/main.tex](file:///d:/Projects/Neurips/ORCA-Reproduction/paper/latex_src/main.tex)  
**Repository Audited (Unmodified):** [original_repo/](file:///d:/Projects/Neurips/ORCA-Reproduction/original_repo/) (commit `596d98b`, v1.0.0; legacy tag `pcp-vcr` at `d33ca38`)  
**Official Claim Source Verified:** [paper/hf_claim_2410.13735.json](file:///d:/Projects/Neurips/ORCA-Reproduction/paper/hf_claim_2410.13735.json) (fetched from `https://huggingface.co/spaces/Neurips-2026-MLIntern-Repro/papers`)

---

## Part 1: Official NeurIPS 2026 Hackathon Claim Verification (Task 2)

### Eligibility Status: **CONFIRMED ELIGIBLE**
`arXiv:2410.13735` is explicitly listed in the official NeurIPS 2026 ML Intern Reproduction Hackathon claim list (`Neurips-2026-MLIntern-Repro/papers`, entry `data/p/2410.13735.json`).

### Verbatim Official Central Claim
> *"At alpha = 0.1 with all methods at ~0.90 marginal coverage, ORCA's mean prediction-set size is 3.61 ± 1.27 on Blog, 3.70 ± 1.75 on Fb1 and 5.68 ± 1.62 on Fb2, versus 8.27 ± 0.21, 7.79 ± 0.28 and 9.35 ± 0.21 for the best baseline (PCP), roughly a 39-56% reduction."*
>
> — **Source:** Table 3 (Appendix F.2), page 22 ([main.tex#L1197-L1210](file:///d:/Projects/Neurips/ORCA-Reproduction/paper/latex_src/main.tex#L1197-L1210))

### Official Falsification Criterion & Task Rules
- **Task:** *"Reproduce this comparison under the paper's stated conditions. Record the reported and measured metrics, repetitions, exact configurations and scope deviations. Do not substitute a reduced experiment for the full result without labeling it."*
- **Falsified if:** *"On Blog, Fb1 or Fb2, ORCA's mean set size at ~0.90 test coverage is not clearly smaller than PCP's (difference within the reported standard errors), or ORCA reaches the smaller size only with marginal coverage below ~0.89."*
- **Important Note on Author Code:** The Space entry lists `"code": false` (*"No official code was found, so implement the method from the paper."*), likely because `Minxing-Zheng/ORCA` v1.0.0 was published after the claim database was compiled. We have the official repository, which implements ORCA and PCP directly, though it does **not** include the real-world Blog/Fb1/Fb2 data loaders.
- **Implication for Our Workflow:**
  1. **Synthetic S-shape** (designed in `reproduction_protocol.md` and `experiment_matrix.csv`) is our **Phase 4A controlled verification & ablation benchmark**—it directly tests the official repository's exact claims (README table, Table 2 S-shape, Table 4, Table 5, Table 6) and isolates all six discrepancies below. We will explicitly label it as a **synthetic verification benchmark**, never as a substitute for Table 3.
  2. **Real Data (Blog, Fb1, Fb2 — Table 3)** is the **official hackathon central claim** (Phase 4B) that we must reproduce under the paper's stated QRF + 30-run conditions to earn a full, unreduced hackathon verdict.

---

## Part 2: Line-by-Line Verification of the Six Discrepancies (Task 1)

### Discrepancy 1: Asymmetric `with_zero` Default Across Solvers
- **Classification:** **CONFIRMED DISCREPANCY**
- **What the paper specifies:**
  - In [main.tex#L261-L290](file:///d:/Projects/Neurips/ORCA-Reproduction/paper/latex_src/main.tex#L261-L290) (Eq. 5 MILP), $z_{r,\ell} \in \{0, 1\}$ with $z_{r,\ell} \ge z_{r,\ell+1}$ allows $z_{r,1} = 0$ (all indicators zero for rank $r$, giving zero cost).
  - In [main.tex#L626](file:///d:/Projects/Neurips/ORCA-Reproduction/paper/latex_src/main.tex#L626) (Proof of Theorem 3.2): *"define $\ell_r^\star = 0$ if all $z_{r,\ell} = 0$."*
  - In [main.tex#L785-L786](file:///d:/Projects/Neurips/ORCA-Reproduction/paper/latex_src/main.tex#L785-L786) (Proof of Theorem 3.5): asymptotic convergence to the oracle HDR relies on setting $q_r(\beta^\star_{K,r}) = 0$ for low-density ranks.
  - In [main.tex#L810-L816](file:///d:/Projects/Neurips/ORCA-Reproduction/paper/latex_src/main.tex#L810-L816) (Appendix C): explicitly sets $E_{(0),r} = 0$ and $a_{i,r,0} = 0$ for **all** three solvers (MILP, LP in Alg. 2 [main.tex#L884](file:///d:/Projects/Neurips/ORCA-Reproduction/paper/latex_src/main.tex#L884), and Greedy in Alg. 3 [main.tex#L944](file:///d:/Projects/Neurips/ORCA-Reproduction/paper/latex_src/main.tex#L944)).
- **What the repository implements:**
  - `build_levels(E, with_zero=False)` ([orca/optimize.py#L56](file:///d:/Projects/Neurips/ORCA-Reproduction/original_repo/orca/optimize.py#L56)) and `build_levels_and_idx(E, with_zero=False)` ([orca/optimize.py#L70](file:///d:/Projects/Neurips/ORCA-Reproduction/original_repo/orca/optimize.py#L70)) default to `with_zero=False`.
  - `solve_orca_milp(..., with_zero=False, ...)` ([orca/optimize.py#L338](file:///d:/Projects/Neurips/ORCA-Reproduction/original_repo/orca/optimize.py#L338)) and `solve_orca_lp(..., with_zero=False, ...)` ([orca/optimize.py#L401](file:///d:/Projects/Neurips/ORCA-Reproduction/original_repo/orca/optimize.py#L401)) default to `with_zero=False`.
  - `solve_orca_greedy(..., with_zero=True, ...)` ([orca/optimize.py#L517](file:///d:/Projects/Neurips/ORCA-Reproduction/original_repo/orca/optimize.py#L517)) defaults to `with_zero=True`.
  - In [scripts/run_pipeline.py#L63-L64](file:///d:/Projects/Neurips/ORCA-Reproduction/original_repo/scripts/run_pipeline.py#L63-L64) and [#L197-L201](file:///d:/Projects/Neurips/ORCA-Reproduction/original_repo/scripts/run_pipeline.py#L197-L201), `--with-zero` defaults to `False`, so MILP and LP run with `with_zero=False`, while Greedy **hardcodes** `kwargs["with_zero"] = True`.
- **Affects theoretical validity guarantee?** **No.** Stage 3 split-conformal calibration (`ORCA.calibrate` in [orca/conformal.py#L165-L180](file:///d:/Projects/Neurips/ORCA-Reproduction/original_repo/orca/conformal.py#L165-L180)) explicitly handles `thresholds == 0` by assigning ratio `0.0` if `E == 0` else `inf`, and prevents `inf * 0` NaNs. Finite-sample marginal coverage $\ge 1 - \alpha$ holds either way.
- **Affects efficiency, fairness, or reproducibility?** **Yes — high impact on fairness and efficiency.** Under default CLI flags (including the README table), ORCA-Greedy can turn off sparse ranks (radius 0) while ORCA-MILP and ORCA-LP are forced to pay at least $\min_i E_{i,r} > 0$ on every rank. This creates an unfair comparison favoring Greedy over MILP/LP.
- **Decision:** **Preserve original code unmodified; run a controlled comparison** testing `with_zero=False` vs. `with_zero=True` **consistently across all solvers** (MILP, LP, Greedy).

---

### Discrepancy 2: Density-Ranking Neighbor Parameter (`ceil(K/3)` vs. `ceil(sqrt(K))`)
- **Classification:** **CONFIRMED DISCREPANCY** (default value); **POSSIBLE SUBTLE DISCREPANCY** (self-distance counting in paper text).
- **What the paper specifies:**
  - [main.tex#L414](file:///d:/Projects/Neurips/ORCA-Reproduction/paper/latex_src/main.tex#L414) (Section 4): *"We set $K=20$ for experiments, except $K=50$ for the bike dataset, and set $m=\lceil\sqrt{K}\rceil$ for $m$-nearest-neighbor distances."* For $K=20$, $m = \lceil\sqrt{20}\rceil = 5$.
  - [main.tex#L546-L553](file:///d:/Projects/Neurips/ORCA-Reproduction/paper/latex_src/main.tex#L546-L553) (Appendix A): computes $\bar{D}_{i,k} = \frac{1}{m}\sum_{l=1}^m D_i(k,(l))$. (When $\tilde{Y} = \hat{Y}$, $D_i(k,(1)) = 0$ is self-distance, so summing $l=1\dots m$ uses $m-1$ non-self neighbors unless self is excluded.)
  - [main.tex#L1292-L1301](file:///d:/Projects/Neurips/ORCA-Reproduction/paper/latex_src/main.tex#L1292-L1301) (Table 5 sensitivity): on S-shape, $m=4$ gives `-0.199` (worse than PCP) while $m=7$ jumps to `+0.264` and $m=10$ peaks at `+0.318`.
- **What the repository implements:**
  - `rank_samples_by_density(Y_hat, k_neighbor=None)` ([orca/sampling.py#L79-L80](file:///d:/Projects/Neurips/ORCA-Reproduction/original_repo/orca/sampling.py#L79-L80)) defaults to `k_neighbor = math.ceil(K / 3)` ($m = 7$ for $K = 20$; $m = 17$ for $K = 50$).
  - [orca/sampling.py#L88](file:///d:/Projects/Neurips/ORCA-Reproduction/original_repo/orca/sampling.py#L88): `proxy = np.sort(pairwise, axis=1)[:, : k_neighbor + 1].mean(axis=1)` includes self-distance `0.0` at index 0 plus `k_neighbor` non-self neighbors (scaling the mean by $k/(k+1)$, which does not change the rank permutation).
  - Note: Legacy `pcp-vcr` tag `functions.py` (`PCP_VCR.rank`, line 18) defaulted to `k_neighbor=5`, and `main.py` (line 55) used `k_neighbor=4` for `n_sample=10` ($\lceil\sqrt{10}\rceil=4$).
- **Affects theoretical validity guarantee?** **No.** Any fixed deterministic ranking rule applied identically to calibration and test clouds preserves exchangeability.
- **Affects efficiency, fairness, or reproducibility?** **Yes — high impact on efficiency and reproducibility.** Table 5 shows a dramatic jump between $m=4$ and $m=7$, so $m=5$ vs. $m=7$ can materially change ORCA's efficiency gain over PCP.
- **Decision:** **Run a controlled ablation** comparing `k_neighbor = 5` ($\lceil\sqrt{20}\rceil$, paper text) vs. `k_neighbor = 7` ($\lceil 20/3 \rceil$, repo default).

---

### Discrepancy 3: Base 1D Generative Model (`QuantileNet` vs. `QuantileForest`)
- **Classification:** **CONFIRMED DISCREPANCY**
- **What the paper specifies:**
  - [main.tex#L414](file:///d:/Projects/Neurips/ORCA-Reproduction/paper/latex_src/main.tex#L414) (Section 4) and [main.tex#L1021-L1022](file:///d:/Projects/Neurips/ORCA-Reproduction/paper/latex_src/main.tex#L1021-L1022) (Appendix D.1): *"For conditional distribution estimation in the 1-dimensional case, we implemented quantile regression forests (QRF) with 100 trees, a minimum of 50 samples per node split, and a quantile grid ranging from 1% to 99%. The trained model serves as the base model for CQR, CHR, DCP, DistSplit, CRD, PCP, and ORCA."*
- **What the repository implements:**
  - [orca/models.py#L76-L238](file:///d:/Projects/Neurips/ORCA-Reproduction/original_repo/orca/models.py#L76-L238) implements `QuantileNet` (2-hidden-layer PyTorch MLP with pinball loss and orthogonal initialization).
  - [orca/models.py#L241-L298](file:///d:/Projects/Neurips/ORCA-Reproduction/original_repo/orca/models.py#L241-L298) implements `QuantileForest` wrapping `quantile_forest.RandomForestQuantileRegressor` with defaults `n_estimators=120, min_samples_leaf=40` (vs. paper's `100` trees and `min_samples_leaf=50`).
  - [scripts/run_pipeline.py#L100-L115](file:///d:/Projects/Neurips/ORCA-Reproduction/original_repo/scripts/run_pipeline.py#L100-L115) hardcodes `models.QuantileNet(..., num_hidden=256, num_epochs=500, lr=5e-3)` and provides **no CLI flag** to run `QuantileForest`.
- **Affects theoretical validity guarantee?** **No.** ORCA's validity holds for any black-box conditional sampler.
- **Affects efficiency, fairness, or reproducibility?** **Yes — major impact on reproducibility and efficiency.** Different conditional samplers produce different sample clouds and residuals (see paper Table 4 [main.tex#L1265-L1275](file:///d:/Projects/Neurips/ORCA-Reproduction/paper/latex_src/main.tex#L1265-L1275), where QRF leaf size alone shifts ORCA efficiency on S-shape from `0.11` to `3.99`).
- **Decision:** **Run a controlled comparison** between `QuantileNet` (repo default) and `QuantileForest(n_estimators=100, min_samples_leaf=50)` (paper QRF setting) on S-shape, and use QRF (`100` trees, `min_samples_leaf=50`) for the official Table 3 real-data claim.

---

### Discrepancy 4: Exploration Coverage Quota $\tau$
- **Classification:** **CONFIRMED DISCREPANCY**
- **What the paper specifies:**
  - [main.tex#L270](file:///d:/Projects/Neurips/ORCA-Reproduction/paper/latex_src/main.tex#L270) (Section 3.2) and [main.tex#L818](file:///d:/Projects/Neurips/ORCA-Reproduction/paper/latex_src/main.tex#L818) (Appendix C): $\tau = \lceil n_1 (1 - \alpha) \rceil$ (e.g., $\tau = 450$ for $n_1 = 500, \alpha = 0.1$; $\tau = 900$ for $n_1 = 1000, \alpha = 0.1$).
- **What the repository implements:**
  - `coverage_target(n, alpha)` ([orca/optimize.py#L98-L104](file:///d:/Projects/Neurips/ORCA-Reproduction/original_repo/orca/optimize.py#L98-L104)): `int(min(n, math.ceil((n + 1) * (1.0 - alpha))))` (e.g., $\tau = 451$ for $n_1 = 500, \alpha = 0.1$; $\tau = 901$ for $n_1 = 1000, \alpha = 0.1$).
- **Affects theoretical validity guarantee?** **No.** Stage 3 calibration uses the finite-sample conformal quantile $\lceil (n_2 + 1)(1 - \alpha) \rceil$ in `conformal_quantile` ([orca/conformal.py#L33-L44](file:///d:/Projects/Neurips/ORCA-Reproduction/original_repo/orca/conformal.py#L33-L44)), which guarantees validity regardless of $\tau$ in Stage 2.
- **Affects efficiency, fairness, or reproducibility?** **Negligible.** Covers 1 additional exploration point (+0.1%–0.2%) before Stage 3 rescaling.
- **Decision:** **Preserve** the repository's `coverage_target` in reproduction runs and explicitly document the +1 quota offset in our logs/reports.

---

### Discrepancy 5: Missing Baselines, Datasets, and Experimental Scripts
- **Classification:** **CONFIRMED DISCREPANCY** (repository scope vs. paper scope)
- **What the paper specifies:**
  - 6 synthetic benchmarks (Table 2: Circles, Moon, S-shape, Spiral, Roll, 2D Mixture Gaussian) + Unbalanced clusters (Fig. 5).
  - 9 real-world datasets (Table 1 & Table 3: Blog, Fb1, Fb2, MEPS 19–21, Bio, Temperature, NYC Bike).
  - Semi-synthetic MNIST-VAE with 4 metrics & OCR (Section 4.2, Table 7).
  - 8 baselines: CQR, CHR, DCP/DCP-CQR, DistSplit, CDSplit, CRD, R2CCP, PCP.
  - Multivariate MDN sampler (`cde` package) for Mixture Gaussian and NYC Bike.
- **What the repository implements:**
  - Only `ORCA` (MILP/LP/Greedy) and `PCP` ([orca/conformal.py](file:///d:/Projects/Neurips/ORCA-Reproduction/original_repo/orca/conformal.py)).
  - 8 synthetic generators ([orca/data.py#L30-L39](file:///d:/Projects/Neurips/ORCA-Reproduction/original_repo/orca/data.py#L30-L39)), but [scripts/run_pipeline.py#L110-L114](file:///d:/Projects/Neurips/ORCA-Reproduction/original_repo/scripts/run_pipeline.py#L110-L114) exits with an error for `dimension_y != 1` (no multivariate sampler included).
  - Zero real-world data loaders, zero MNIST code, zero other baselines, zero sensitivity scripts.
- **Affects theoretical validity guarantee?** **No.**
- **Affects efficiency, fairness, or reproducibility?** **High impact on full-paper reproducibility.** The official hackathon claim (Table 3: Blog, Fb1, Fb2) cannot be run with `original_repo` alone without writing external dataset loaders (in our separate `reproduction/` directory).
- **Decision:** **Preserve `original_repo/` untouched.** Use `original_repo` as the verified ORCA/PCP engine, and write separate, clearly labeled scripts in `reproduction/` for S-shape ablations and (when approved) the Blog/Fb1/Fb2 Table 3 claim.

---

### Discrepancy 6: Additional Subtle Implementation Details

| # | Detail | Paper Specification | Repository Implementation | Status | Validity Impact? | Efficiency / Repro Impact? | Action |
| :--- | :--- | :--- | :--- | :--- | :---: | :---: | :--- |
| **6a** | **CP-SAT cost scaling & stopping criteria** | Exact MILP with continuous costs $c_{r,\ell}$ ([main.tex#L262-L290](file:///d:/Projects/Neurips/ORCA-Reproduction/paper/latex_src/main.tex#L262-L290)) | `_solve_milp_cpsat` ([optimize.py#L260-L309](file:///d:/Projects/Neurips/ORCA-Reproduction/original_repo/orca/optimize.py#L260-L309)): `cost_scale=10**6` (`int64` rounding), `relative_gap_limit=0.01` (1% gap), `time_limit=180s` (`120s` in CLI, `60s` in README), warm-started by `greedy_warm_start` | **Confirmed** | No | Moderate: 1% gap or 60s timeout can stop before exact optimum; `10**6` scaling is safe for 1D S-shape but could quantize very small 2D residuals ($\sim 10^{-3}$ squared) | Preserve & log CP-SAT `status`, `wall_time`, `best_bound`, and `objective_total` |
| **6b** | **Tighter LP relaxation constraint** | Eq. (10b) ([main.tex#L861](file:///d:/Projects/Neurips/ORCA-Reproduction/paper/latex_src/main.tex#L861)): $y_i \le \sum_r \sum_\ell a_{i,r,\ell} z_{r,\ell}$ | `solve_orca_lp` ([optimize.py#L417-L451](file:///d:/Projects/Neurips/ORCA-Reproduction/original_repo/orca/optimize.py#L417-L451)): sums only `z[(r, idx_mat[i, r])]` per rank (the smallest covering level) | **Confirmed** | No | Positive: strictly tighter, mathematically cleaner LP relaxation | Preserve (document as improvement) |
| **6c** | **Post-solve threshold tightening** | Backward pruning specified only for Greedy (Alg. 3, [main.tex#L984-L995](file:///d:/Projects/Neurips/ORCA-Reproduction/paper/latex_src/main.tex#L984-L995)) | `tighten_thresholds` ([optimize.py#L230-L253](file:///d:/Projects/Neurips/ORCA-Reproduction/original_repo/orca/optimize.py#L230-L253)) enabled by default (`tighten=True`) for MILP, LP, and Greedy | **Confirmed** | No | Minor positive: removes discrete slack without violating exploration quota | Preserve & document |
| **6d** | **Shared quantile draws across rows** | Not discussed in paper | `QuantileNet.sample` / `QuantileForest.sample` ([models.py#L203-L226](file:///d:/Projects/Neurips/ORCA-Reproduction/original_repo/orca/models.py#L203-L226), [#L283-L298](file:///d:/Projects/Neurips/ORCA-Reproduction/original_repo/orca/models.py#L283-L298)): `shared_quantile_draw=True` draws one $u_k \sim U(0,1)$ shared across all rows | **Confirmed** | No (exchangeable conditioned on $u_{1:K}$) | Minor: introduces cross-row coupling in sample clouds, potentially affecting run-to-run variance | Preserve default; note in logs |
| **6e** | **Train-once pool re-split vs. independent runs** | Section 4.1 ([main.tex#L420](file:///d:/Projects/Neurips/ORCA-Reproduction/paper/latex_src/main.tex#L420)): $n_{\text{train}}=3000$, 500 explore / 500 calib / 1000 test, "30 independent runs" | `run_pipeline.py` ([run_pipeline.py#L46-L53](file:///d:/Projects/Neurips/ORCA-Reproduction/original_repo/scripts/run_pipeline.py#L46-L53), [#L94-L151](file:///d:/Projects/Neurips/ORCA-Reproduction/original_repo/scripts/run_pipeline.py#L94-L151)): defaults $n=4000, n_{\text{train}}=2000$, 500/500/1000, `n_exp=5`, trains model **once** and re-splits pool | **Confirmed** (sizes & reps); **Possible** (retraining) | No | Moderate: affects variance and mean error bars | Explicitly compare 5 vs. 30 runs and paper splits (`n_train=3000`) vs. repo defaults (`n_train=2000`) |
| **6f** | **Debiased WSC split & 1D set-size clipping** | Appendix D.3 ([main.tex#L1054-L1074](file:///d:/Projects/Neurips/ORCA-Reproduction/paper/latex_src/main.tex#L1054-L1074)): writes in-sample WSC formula; no 1D clipping mentioned | `worst_slab_coverage` ([metrics.py#L117-L163](file:///d:/Projects/Neurips/ORCA-Reproduction/original_repo/orca/metrics.py#L117-L163)) uses 25%/75% split (`test_size=0.75`); `region_size` ([metrics.py#L65-L81](file:///d:/Projects/Neurips/ORCA-Reproduction/original_repo/orca/metrics.py#L65-L81)) clips 1D union length to `ref.max()-ref.min()` | **Confirmed** | No | Positive for WSC (removes in-sample optimistic bias); negligible for 1D clipping | Preserve & document |
