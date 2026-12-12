# Phase 2: Code Audit — Official ORCA Repository (`Minxing-Zheng/ORCA`)

**Audited Commit:** `596d98b` (`HEAD -> main`, v1.0.0 "Release ORCA (NeurIPS 2026)")  
**Local Mirror (Unmodified):** [original_repo/](file:///d:/Projects/Neurips/ORCA-Reproduction/original_repo/)  
**Legacy Tag:** `pcp-vcr` (`d33ca38`, earlier prototype `functions.py` / `main.py` / `tutorial.ipynb`)

---

## 1. Repository Architecture & File Inventory

The official v1.0.0 release is a clean, modular Python package (`orca-conformal`) with 7 core modules, 2 scripts, and 1 walkthrough notebook:

| File | Role | Lines |
| :--- | :--- | :---: |
| [orca/data.py](file:///d:/Projects/Neurips/ORCA-Reproduction/original_repo/orca/data.py) | Stage 0: 8 synthetic dataset generators (`s-shape`, `circles`, `moon`, `roll`, `spiral`, `unbalance`, `balance`, `mix-gaussian`) and train/pool/cal/test splitters | 186 |
| [orca/models.py](file:///d:/Projects/Neurips/ORCA-Reproduction/original_repo/orca/models.py) | Stage 1: `QuantileNet` (PyTorch multi-quantile MLP with pinball loss & inverse-CDF sampling) and `QuantileForest` (optional `quantile-forest` wrapper) | 298 |
| [orca/sampling.py](file:///d:/Projects/Neurips/ORCA-Reproduction/original_repo/orca/sampling.py) | Stage 2: Sample generation, $m$-NN local density ranking, and residual matrix construction (`l1`, `l2`, `linf`) | 150 |
| [orca/optimize.py](file:///d:/Projects/Neurips/ORCA-Reproduction/original_repo/orca/optimize.py) | Stage 3: Coverage allocation solvers (`solve_orca_milp` via OR-Tools CP-SAT, `solve_orca_lp` via GLOP + cutoff binary search, `solve_orca_greedy` via rank-jump set cover), greedy warm start, and threshold tightening | 584 |
| [orca/conformal.py](file:///d:/Projects/Neurips/ORCA-Reproduction/original_repo/orca/conformal.py) | Stage 4: Finite-sample `conformal_quantile`, `split_exploration_calibration`, `PCP`, and `ORCA` classes | 199 |
| [orca/metrics.py](file:///d:/Projects/Neurips/ORCA-Reproduction/original_repo/orca/metrics.py) | Evaluation: exact 1D union-of-intervals length, multi-D Sobol Monte-Carlo volume (`region_size`), `coverage_rate`, debiased `worst_slab_coverage` (WSC), and `summarize` | 176 |
| [orca/plotting.py](file:///d:/Projects/Neurips/ORCA-Reproduction/original_repo/orca/plotting.py) | Stage 5: Publication-style matplotlib figures (`plot_dataset`, `plot_prediction_sets_1d`, `plot_radius_by_rank`, `plot_coverage_efficiency`) | 348 |
| [scripts/run_pipeline.py](file:///d:/Projects/Neurips/ORCA-Reproduction/original_repo/scripts/run_pipeline.py) | End-to-end CLI benchmark script (trains `QuantileNet` once, repeats conformal splits `--n-exp` times, writes `runs__*.csv`, `summary__*.csv`, `config__*.json`) | 253 |
| [scripts/make_figures.py](file:///d:/Projects/Neurips/ORCA-Reproduction/original_repo/scripts/make_figures.py) | Renders coverage/efficiency dot-plots from `summary__*.csv` | 90 |
| [notebooks/orca_toy.ipynb](file:///d:/Projects/Neurips/ORCA-Reproduction/original_repo/notebooks/orca_toy.ipynb) | Interactive step-by-step walkthrough on `s-shape` | 26 cells |

### Dependencies ([pyproject.toml](file:///d:/Projects/Neurips/ORCA-Reproduction/original_repo/pyproject.toml), [requirements.txt](file:///d:/Projects/Neurips/ORCA-Reproduction/original_repo/requirements.txt))
- **Python:** `>=3.9`
- **Core:** `numpy>=1.24,<2.0`, `pandas>=2.0`, `scipy>=1.10`, `scikit-learn>=1.3`, `torch>=2.0`, `matplotlib>=3.7`, `ortools>=9.7`
- **Optional:** `quantile-forest>=1.3` (needed for `QuantileForest`), `jupyter>=1.0`

---

## 2. Equation-to-Code Mapping

| Paper Equation / Concept | Code Location | Fidelity |
| :--- | :--- | :--- |
| Eq. (2) $m$-NN density ranking $\bar{D}_{i,j(1)} \le \dots \le \bar{D}_{i,j(K)}$ | [sampling.py#L57-L90](file:///d:/Projects/Neurips/ORCA-Reproduction/original_repo/orca/sampling.py#L57-L90) | Matches structure; default `k_neighbor = ceil(K/3)` differs from paper's `ceil(sqrt(K))` |
| Eq. (3) Ranked residual vector $E_{i,r} = \|Y_i - \hat{Y}_{i,j(r)}\|$ | [sampling.py#L93-L123](file:///d:/Projects/Neurips/ORCA-Reproduction/original_repo/orca/sampling.py#L93-L123) | Exact match (`l1`, `l2`, `linf`) |
| Eq. (4) Proxy objective $\sum_r Q_r(\beta_r)^d$ | [optimize.py#L117-L118](file:///d:/Projects/Neurips/ORCA-Reproduction/original_repo/orca/optimize.py#L117-L118) | Exact match |
| Eq. (5) Exact MILP formulation | [optimize.py#L260-L394](file:///d:/Projects/Neurips/ORCA-Reproduction/original_repo/orca/optimize.py#L260-L394) | Compressed CP-SAT reformulation using integer level variables `j[r]` + `AddElement` cost table + `cost_scale=1e6` + `relative_gap_limit=0.01` + greedy warm start |
| Appendix C Eq. (10) & Alg. 2 (`ORCA-LP`) | [optimize.py#L401-L510](file:///d:/Projects/Neurips/ORCA-Reproduction/original_repo/orca/optimize.py#L401-L510) | **Tighter** LP constraint than paper (uses only `z[r, idx_mat[i, r]]` instead of summing over all $\ell$ with $a_{i,r,\ell}=1$); uses binary search over cutoffs + optional `tighten_thresholds` |
| Appendix C Alg. 3 (`ORCA-Greedy`) | [optimize.py#L517-L576](file:///d:/Projects/Neurips/ORCA-Reproduction/original_repo/orca/optimize.py#L517-L576) | Exact match to jump-based partial set cover + backward pruning |
| Eq. (6) Calibration score $S_i = \min_r E_{i,r} / Q_r(\hat{\beta}_r)$ | [conformal.py#L165-L169](file:///d:/Projects/Neurips/ORCA-Reproduction/original_repo/orca/conformal.py#L165-L169) | Exact match + safe handling of $Q_r = 0$ (`0.0` if $E_{i,r}=0$ else `inf`) |
| Eq. (7) Conformal quantile $t_\alpha$ | [conformal.py#L33-L44](file:///d:/Projects/Neurips/ORCA-Reproduction/original_repo/orca/conformal.py#L33-L44) | Exact finite-sample $\lceil (1-\alpha)(m+1) \rceil$-th order statistic |
| Eq. (8) Prediction set $\bigcup_r \mathcal{B}_r(X; R_r(\alpha))$ | [conformal.py#L173-L193](file:///d:/Projects/Neurips/ORCA-Reproduction/original_repo/orca/conformal.py#L173-L193) | Exact match + safe handling of `inf * 0` |
| Appendix B PCP baseline | [conformal.py#L55-L84](file:///d:/Projects/Neurips/ORCA-Reproduction/original_repo/orca/conformal.py#L55-L84) | Exact match |
| Appendix D.3 WSC (`Cond_Cover`) | [metrics.py#L117-L163](file:///d:/Projects/Neurips/ORCA-Reproduction/original_repo/orca/metrics.py#L117-L163) | Debiased 25%/75% split WSC (better practice than in-sample formula written in Appendix D.3) |
| Appendix D.3 Efficiency (`Eff`) | [metrics.py#L30-L106](file:///d:/Projects/Neurips/ORCA-Reproduction/original_repo/orca/metrics.py#L30-L106) | Exact interval union for 1D (clipped to `ref.max()-ref.min()`); Sobol Monte-Carlo for $d_y > 1$ |

---

## 3. Critical Discrepancies & Implementation Issues Identified

### Issue 1 (High Impact): Asymmetric `with_zero` Default Across Solvers
- **Paper (Appendix C & Theorem 3.5):** Sets $E_{(0),r} = 0$ so all solvers can turn off low-density ranks (radius 0).
- **Code ([optimize.py#L338](file:///d:/Projects/Neurips/ORCA-Reproduction/original_repo/orca/optimize.py#L338), [optimize.py#L401](file:///d:/Projects/Neurips/ORCA-Reproduction/original_repo/orca/optimize.py#L401), [optimize.py#L517](file:///d:/Projects/Neurips/ORCA-Reproduction/original_repo/orca/optimize.py#L517), [run_pipeline.py#L197-L201](file:///d:/Projects/Neurips/ORCA-Reproduction/original_repo/scripts/run_pipeline.py#L197-L201)):**
  - `solve_orca_milp` and `solve_orca_lp` default to `with_zero=False`.
  - `solve_orca_greedy` defaults to `with_zero=True`, AND `run_pipeline.py` explicitly overrides `kwargs["with_zero"] = True` for `greedy` even when `--with-zero` is not passed!
- **Impact:** Under default CLI settings (including the README benchmark), **ORCA-Greedy can assign zero radius to sparse ranks while ORCA-MILP and ORCA-LP cannot**, giving ORCA-Greedy an unfair structural advantage over MILP/LP. We must test both `with_zero=False` and `with_zero=True` consistently across all solvers during verification.

### Issue 2 (High Impact): Default $m$-NN Parameter Mismatch (`ceil(K/3)` vs. `ceil(sqrt(K))`)
- **Paper (Section 4):** Specifies $m = \lceil \sqrt{K} \rceil$ ($m=5$ for $K=20$).
- **Code ([sampling.py#L80](file:///d:/Projects/Neurips/ORCA-Reproduction/original_repo/orca/sampling.py#L80)):** Defaults to `k_neighbor = math.ceil(K / 3)` ($m=7$ for $K=20$).
- **Note:** Paper Table 5 (`tab:sens-m`) actually shows $m=4$ performs *worse* than PCP (`-0.199`) while $m=7$ jumps to `+0.264`! Thus the repo's default `ceil(K/3) = 7` aligns with the empirical sweet spot in Table 5 rather than the text's `ceil(sqrt(K)) = 5`. We should test $m=5$ vs. $m=7$ explicitly.

### Issue 3 (High Impact): Default 1D Base Model Mismatch (`QuantileNet` vs. `QuantileForest`)
- **Paper (Appendix D.1):** Uses **Quantile Regression Forest (QRF)** (`100` trees, `min_samples_leaf=50`) for all 1D synthetic and real datasets.
- **Code ([run_pipeline.py#L100](file:///d:/Projects/Neurips/ORCA-Reproduction/original_repo/scripts/run_pipeline.py#L100)):** Hardcodes `QuantileNet` (2-layer MLP, `hidden=256`, `epochs=500`). `QuantileForest` exists in [models.py#L241](file:///d:/Projects/Neurips/ORCA-Reproduction/original_repo/orca/models.py#L241) (with `n_estimators=120, min_samples_leaf=40`), but is not selectable via `run_pipeline.py`.

### Issue 4 (Medium Impact): Coverage Target Quota $\tau$ Difference
- **Paper (Section 3.2, Appendix C):** $\tau = \lceil n_1 (1 - \alpha) \rceil$ (e.g., $450$ for $n_1=500, \alpha=0.1$).
- **Code ([optimize.py#L104](file:///d:/Projects/Neurips/ORCA-Reproduction/original_repo/orca/optimize.py#L104)):** `coverage_target(n, alpha) = min(n, ceil((n + 1) * (1 - alpha)))` (e.g., $451$ for $n_1=500, \alpha=0.1$). Does not affect Stage 3 validity, only slightly tightens Stage 2 exploration coverage.

### Issue 5 (Medium Impact): Missing Baselines, Real Datasets, Multivariate Sampler, and MNIST-VAE
- **Included in official repo:** `ORCA` (MILP/LP/Greedy), `PCP`, 7 synthetic 1D datasets + 1 synthetic 2D (`mix-gaussian`), `QuantileNet`, `QuantileForest`.
- **Not included in official repo:**
  - Baselines: CQR, CHR, DCP/DCP-CQR, DistSplit, CDSplit, CRD, R2CCP.
  - Multivariate generative model (MDN) — `run_pipeline.py` exits with an error on `mix-gaussian` (`dimension_y != 1`).
  - Real-world datasets (Blog, Fb1, Fb2, MEPS 19–21, Bio, Temperature, NYC Bike) and MNIST-VAE experiment.
  - Sensitivity analysis scripts (Tables 4, 5, 6, 7 and Figure 6).

### Issue 6 (Low Impact / Subtle Implementation Details)
1. **CP-SAT Integer Scaling & Gap Limit ([optimize.py#L262-L309](file:///d:/Projects/Neurips/ORCA-Reproduction/original_repo/orca/optimize.py#L262-L309)):** Uses `cost_scale = 10**6` (truncating differences $< 10^{-6}$, fine for standard scales but watch out for very small residuals like NYC Bike $\sim 10^{-3}$ where $r^2 \sim 10^{-6}$!) and `relative_gap_limit = 0.01` (1% MIP gap, so CP-SAT may stop before exact optimality).
2. **`shared_quantile_draw=True` ([models.py#L203-L226](file:///d:/Projects/Neurips/ORCA-Reproduction/original_repo/orca/models.py#L203-L226)):** Draws a single vector of $K$ uniform quantiles shared across all rows of $X$. Conditioned on those $K$ draws, calibration and test points remain exchangeable, so finite-sample marginal validity still holds, though test-set variance across repetitions may differ from independent draws (`shared_quantile_draw=False`).
3. **1D Set-Size Clipping ([metrics.py#L65-L81](file:///d:/Projects/Neurips/ORCA-Reproduction/original_repo/orca/metrics.py#L65-L81)):** Clips each test point's union length to `reference_data.max() - reference_data.min()`.
4. **Train-Once vs. Retrain-Per-Run ([run_pipeline.py#L4-L6](file:///d:/Projects/Neurips/ORCA-Reproduction/original_repo/scripts/run_pipeline.py#L4-L6)):** `run_pipeline.py` trains the generative model once and re-splits the evaluation pool `n_exp` times. Default CLI uses `n=4000, n_train=2000, n_calib=1000, n_test=1000, n_exp=5`, whereas Paper Section 4.1 uses `n_train=3000, n_calib=1000 (500/500), n_test=1000, n_exp=30`.
5. **Version Pin Constraint:** `pyproject.toml` pins `numpy>=1.24,<2.0` (important to respect in Phase 3 environment setup to avoid NumPy 2.x incompatibilities with older `ortools` or `quantile-forest`).
