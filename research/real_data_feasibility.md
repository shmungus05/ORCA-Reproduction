# Preliminary Feasibility Report: Official Hackathon Central Claim (Table 3 Real Data)

**Official Central Claim (`arXiv:2410.13735`, Table 3, p. 22):**
> *"At alpha = 0.1 with all methods at ~0.90 marginal coverage, ORCA's mean prediction-set size is 3.61 ± 1.27 on Blog, 3.70 ± 1.75 on Fb1 and 5.68 ± 1.62 on Fb2, versus 8.27 ± 0.21, 7.79 ± 0.28 and 9.35 ± 0.21 for the best baseline (PCP), roughly a 39–56% reduction."*

**Official Falsification Criterion:**
> *"On Blog, Fb1 or Fb2, ORCA's mean set size at ~0.90 test coverage is not clearly smaller than PCP's (difference within the reported standard errors), or ORCA reaches the smaller size only with marginal coverage below ~0.89."*

---

## 1. Exact Dataset Sources, Versions & Availability

All three required datasets are **publicly available** both from the UCI Machine Learning Repository and in the exact pre-packaged CSV format used by the PCP/CHR conformal prediction benchmark suite (`Zhendong-Wang/Probabilistic-Conformal-Prediction/data/`, verified via GitHub API):

| Dataset | Paper Table 1 Specs (`#Features`, `d_y`, `#Samples`) | Verified Public File (`Probabilistic-Conformal-Prediction/data/`) | Raw UCI Origin | Obtainable? |
| :--- | :---: | :--- | :--- | :---: |
| **Blog Feedback (`Blog`)** | `280`, `1`, `52,397` | `blogData_train.csv` (~65.1 MB, no header; cols `0..279` = `X`, col `-1` = `y`) | UCI ID 304 (Buza, 2014) | **Yes (Direct)** |
| **Facebook Comment Volume 1 (`Fb1`)** | `53`, `1`, `40,948` | `facebook_1.csv` (cols `0..52` = `X`, col `53` = `y`) | UCI ID 363 (Singh et al., 2015, Variant 1) | **Yes (Direct)** |
| **Facebook Comment Volume 2 (`Fb2`)** | `53`, `1`, `81,311` | `facebook_2.csv` (cols `0..52` = `X`, col `53` = `y`) | UCI ID 363 (Singh et al., 2015, Variant 2) | **Yes (Direct)** |

*Verification plan in Phase 4B:* After downloading these CSVs into a local `data/` directory (outside `original_repo/`), we will programmatically assert that row counts and feature counts match Paper Table 1 (`52,397 × 280`, `40,948 × 53`, `81,311 × 53`) and record SHA-256 checksums.

---

## 2. Dataset Preprocessing & Target Transformations

Because the ORCA paper states in Appendix D.1 ([main.tex#L1022](file:///d:/Projects/Neurips/ORCA-Reproduction/paper/latex_src/main.tex#L1022)) and Section 4 ([main.tex#L409](file:///d:/Projects/Neurips/ORCA-Reproduction/paper/latex_src/main.tex#L409)) that it uses the public `chr` and `Probabilistic-Conformal-Prediction` implementations, we inspected the exact reference loader ([pcp_dataset_reference.py](file:///d:/Projects/Neurips/ORCA-Reproduction/paper/pcp_dataset_reference.py#L150-L174)) and runner ([pcp_main_reference.py](file:///d:/Projects/Neurips/ORCA-Reproduction/paper/pcp_main_reference.py#L55-L108)):

1. **Target variable ($Y$): NO log transformation, NO target scaling.**
   - In `pcp_dataset_reference.py`, `y = np.log(1 + y - min(y))` is **explicitly commented out** for `facebook_1` and `facebook_2`, and never applied to `blog_data`.
   - This is corroborated by the scale of the reported set sizes in ORCA Table 3 (e.g., CQR `14.78–18.31`, PCP `7.79–9.35`, ORCA `3.61–5.68`), which are in raw comment-count units.
   - Tiny Gaussian tie-breaking jitter is added in `pcp_main_reference.py` line 56: `Y += 1e-6 * np.random.normal(size=Y.shape)` (important because raw comment counts have many exact zeros!).
2. **Feature matrix ($X$): Standard scaling fit ONLY on `X_train`.**
   - `StandardScaler().fit(X_train)` applied to `X_train`, `X_calib`, and `X_test` (zero test/calibration leakage; note that QRF is invariant to monotonic feature scaling, so `StandardScaler` does not alter tree splits, though keeping it matches the reference pipeline).

---

## 3. Base Model (QRF), Data Splitting & Random Seeds

- **Base Model ([main.tex#L1022](file:///d:/Projects/Neurips/ORCA-Reproduction/paper/latex_src/main.tex#L1022)):** Quantile Regression Forest (`QuantileForest` backed by `quantile-forest`):
  - `n_estimators = 100`
  - `min_samples_leaf = 50`
  - Quantile grid: `np.arange(0.01, 1.0, 0.01)` (99 quantiles)
- **Data Splits ([main.tex#L456](file:///d:/Projects/Neurips/ORCA-Reproduction/paper/latex_src/main.tex#L456)):**
  - `n_explore = 500`, `n_calib = 500` (1,000 total holdout; PCP receives full 1,000 holdout in `original_repo`, ORCA splits 500/500), `n_test = 1,000`, and **all remaining samples for training** (`Blog`: `50,397` train; `Fb1`: `38,948` train; `Fb2`: `79,311` train).
- **Hyperparameters:** $\alpha = 0.1$, $K = 20$, $m = \lceil \sqrt{20} \rceil = 5$ (plus sensitivity check at repo default $m = 7$), `with_zero = True` (consistent across solvers).
- **Repetitions & Random Seeds:** 30 runs with deterministic per-run seeds (`0..29`).
  - *Important protocol note:* In `pcp_main_reference.py`, each seed performs an independent `train_test_split` and retrains QRF from scratch. We should check single-run QRF training time on our CPU first before committing to 30 independent QRF retrains vs. documenting any compute constraints.

---

## 4. Compatibility with Official ORCA & PCP Implementations

Can `original_repo/orca/` process Blog, Fb1, and Fb2 directly? **YES, with two practical caveats:**

1. **Core ORCA/PCP pipeline is 100% compatible:**
   - `orca.models.QuantileForest` accepts arbitrary `X` feature dimensions (280 for Blog, 53 for Fb1/Fb2) and scalar `Y`, and exposes `.sample(X, n_sample=20, rng=...)`.
   - `orca.sampling.build_sample_matrices`, `orca.optimize` (`milp`, `lp`, `greedy`), `orca.conformal` (`ORCA`, `PCP`), and `orca.metrics` (`region_size`, `worst_slab_coverage`, `summarize`) all work directly on 1D responses of any feature dimension `d_x`.
2. **Two performance/memory caveats on our 8-core / 15.4 GB RAM CPU laptop:**
   - **Caveat A (`QuantileForest` training speed & `n_jobs`):** `orca.models.QuantileForest` defaults to `n_jobs=1` and `n_estimators=120, min_samples_leaf=40`. Training 100 trees on `79,311 × 53` (`Fb2`) or `50,397 × 280` (`Blog`) with `n_jobs=1` may take ~30–120 seconds per run; passing `n_jobs=4` or `n_jobs=-1` (supported directly by `QuantileForest.__init__`) will speed this up significantly while keeping RAM under ~3–4 GB.
   - **Caveat B (`QuantileForest.sample` when `shared_quantile_draw=True`):** Each call to `self.model.predict(X, quantiles=u_k)` predicts for `2,000` holdout+test rows (`n_calib + n_test`) 20 times — this is fast (~1–3 s total).
   - **Caveat C (Stage 2 Solver Runtime):** With `n_explore = 500, K = 20`:
     - `ORCA-Greedy`: ~0.1–1 s per run (~30 s for 30 runs).
     - `ORCA-LP`: ~2–5 s per run (~2 min for 30 runs).
     - `ORCA-MILP`: ~20–60 s per run (~10–30 min for 30 runs per dataset).
     - Therefore, a **1-run timing pilot** on Blog, Fb1, and Fb2 is strongly recommended before launching 30 runs.

---

## 5. Additional Code Needed in `reproduction/` (Outside `original_repo/`)

To keep `original_repo/` completely untouched while reproducing Table 3 cleanly, we will need to build only three lightweight modules in `reproduction/`:
1. `reproduction/data_real.py`: Automated downloader (with SHA-256 verification), CSV loader for `Blog`, `Fb1`, `Fb2`, tie-breaking jitter (`1e-6`), and `StandardScaler` fit on `X_train` only.
2. `reproduction/run_s_shape_suite.py`: Reproducible runner for `experiment_matrix.csv` (`E01`–`E10`), supporting both `QuantileNet` and `QuantileForest`, explicit `k_neighbor`, consistent `with_zero`, and full logging of CP-SAT status/bounds/gaps.
3. `reproduction/run_real_table3.py`: Reproducible runner for the official Table 3 central claim (`Blog`, `Fb1`, `Fb2`, QRF `100` trees / `min_samples_leaf=50`, 30 runs, ORCA vs. PCP), saving per-run CSVs, summary tables (mean ± SE), configs, and full logs.

---

## 6. Feasibility Verdict: **HIGHLY FEASIBLE**

All three real-world datasets (`Blog`, `Fb1`, `Fb2`) are directly obtainable in the exact benchmark format, require no GPU, and are natively compatible with `original_repo`'s `QuantileForest` + `ORCA` + `PCP` modules. The main resource constraint is CPU time for 30-run QRF retraining and `ORCA-MILP` solves, which we will benchmark with a fast 1-run pilot before requesting approval for the full 30-run sweeps.
