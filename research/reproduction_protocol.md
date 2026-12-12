# Phase 2.1: Reproduction & Controlled Ablation Protocol (Synthetic S-Shape)
# Phase 2.1 (Revised): Reproduction & Controlled Ablation Protocol (Synthetic S-Shape)

> **Scope Label (Hackathon Transparency Rule):**
> This protocol covers the **synthetic S-shape verification and controlled ablation study** (comparing the repository's default pipeline against the paper's exact synthetic configuration, Table 2, Table 4, Table 5, Table 6, and the README benchmark). It is **NOT** a substitute for the official NeurIPS 2026 Hackathon central claim (Table 3 real-world datasets: Blog, Fb1, Fb2), which will be reproduced separately in Phase 4B once this controlled verification confirms the behavior of the ORCA engine and its discrepancies.
> **Scope & Priority Clarification (Hackathon Transparency Rule):**
> - **Primary Official Hackathon Claim (Phase 4B):** **Table 3 (Real Data — Blog, Fb1, Fb2)** comparing ORCA against PCP over 30 runs at $\alpha = 0.1$ (~90% marginal coverage). See [real_data_feasibility.md](file:///d:/Projects/Neurips/ORCA-Reproduction/research/real_data_feasibility.md) for the feasibility analysis.
> - **Controlled Verification & Diagnostic Benchmark (Phase 4A — this document):** Synthetic **S-shape** experiments (`E01`–`E10`) designed to audit the official repository's behavior, isolate confirmed paper-vs-code discrepancies (`with_zero`, $m$-NN, `QuantileNet` vs. `QuantileForest`, solver variants, run count), and validate our pipeline before running expensive 30-run real-data experiments.
> - **Explicit Labeling Rule:** None of the synthetic S-shape experiments are a substitute for the official Table 3 claim, and none of the 5-run pilots (`E04`) or partial-solver runs (`E08`) will be labeled as a complete Table 2 reproduction.

---

## 1. Side-by-Side Comparison: Repository Default vs. Exact Paper Configuration
## 1. Protocol Audit: Three Critical Verification Checks

| Parameter | Configuration A: Repo README Baseline | Configuration B: Exact Paper Synthetic Setup (Table 2 / Sec. 4.1) |
| :--- | :--- | :--- |
| **Dataset** | `s-shape` (`sklearn.datasets.make_s_curve`, `noise=0.01`) | `s-shape` (`sklearn.datasets.make_s_curve`, `noise=0.01`) |
| **Total samples $n$** | `5,000` (README cmd) / `4,000` (CLI default) | `5,000` ($3000 + 500 + 500 + 1000$) |
| **Training split $n_{\text{train}}$** | `2,000` | `3,000` |
| **Exploration split $n_1$** | `1,000` (README `--n-calib 2000`) / `500` (CLI default) | `500` (`n_calib = 1000`, split 50/50) |
| **Calibration split $n_2$** | `1,000` (README) / `500` (CLI default) | `500` (PCP gets full `1,000` for conservative comparison) |
| **Test split $n_{\text{test}}$** | `1,000` | `1,000` |
| **Base generative model** | `QuantileNet` (MLP, `hidden=256`, `epochs=500`, `lr=5e-3`, `dropout=0.1`, `batch_size=512`) | `QuantileForest` (QRF, `n_estimators=100`, `min_samples_leaf=50`, quantile grid `0.01..0.99`) |
| **Sample count $K$** | `20` | `20` |
| **Density-ranking neighbors $m$** | `7` (`ceil(K / 3)`, `sampling.py` default) | `5` (`ceil(sqrt(K))`, Paper Section 4) |
| **Target miscoverage $\alpha$** | `0.10` (90% nominal coverage) | `0.10` (90% nominal coverage) |
| **Solvers evaluated** | `PCP`, `ORCA-MILP`, `ORCA-LP`, `ORCA-Greedy` | `PCP`, `ORCA-MILP`, `ORCA-LP`, `ORCA-Greedy` |
| **`with_zero` setting** | Asymmetric default (`False` for MILP/LP; `True` hardcoded for Greedy) | `True` consistently across all ORCA solvers (matches Paper Appendix C) |
| **MILP solver settings** | CP-SAT, `time_limit=60s` (README) / `120s` (CLI), `relative_gap_limit=0.01`, `num_search_workers=8` | CP-SAT, `time_limit=60s` (or `120s`), `relative_gap_limit=0.01`, `tighten=True` |
| **Random seeds** | Base `seed=0`; pool sampling `seed+7`; split `seed+1000+exp`; expl/cal `split_seed+99` | Base `seed=0`; deterministic per-run seeds `1000..1029` (logged in CSV/JSON) |
| **Repetitions (`n_exp`)** | `5` runs (re-splitting pool on trained model) | `30` runs (matching Table 2 & Table 6 SE reporting) |
| **Evaluation metrics** | Marginal Coverage (`coverage`), WSC (`wsc_coverage`, $\delta=0.2, M=100$), Mean/Median Set Size (`size_mean`, `size_median`), Runtime (`runtime_sec`), `scale_q`, `proxy_obj`, `solver_status` | Same full metric suite + Mean $\pm$ SE across 30 runs + PCP/ORCA efficiency ratio |
Before running any experiment, we checked the exact wording of [paper/latex_src/main.tex](file:///d:/Projects/Neurips/ORCA-Reproduction/paper/latex_src/main.tex) against [original_repo/](file:///d:/Projects/Neurips/ORCA-Reproduction/original_repo/) on three subtle experimental-protocol questions:

---
### Check 1: Does PCP use the full 1,000-point holdout while ORCA uses 500 exploration + 500 calibration?
- **Paper ([main.tex#L200](file:///d:/Projects/Neurips/ORCA-Reproduction/paper/latex_src/main.tex#L200), [#L420](file:///d:/Projects/Neurips/ORCA-Reproduction/paper/latex_src/main.tex#L420), [#L456](file:///d:/Projects/Neurips/ORCA-Reproduction/paper/latex_src/main.tex#L456)):** States that holdout $\mathcal{D} = \mathcal{D}_{\text{explore}} \cup \mathcal{D}_{\text{calib}}$ uses $500$ exploration + $500$ calibration points ($1{,}000$ total holdout), plus $1{,}000$ test points. It does **not** explicitly state whether PCP is calibrated on all $1{,}000$ holdout points or only the $500$ calibration points.
- **Official Repo ([scripts/run_pipeline.py#L161-L166](file:///d:/Projects/Neurips/ORCA-Reproduction/original_repo/scripts/run_pipeline.py#L161-L166), [#L188-L190](file:///d:/Projects/Neurips/ORCA-Reproduction/original_repo/scripts/run_pipeline.py#L188-L190); [notebooks/orca_toy.ipynb](file:///d:/Projects/Neurips/ORCA-Reproduction/original_repo/notebooks/orca_toy.ipynb) Cells 18–19):** **YES, confirmed in code.** PCP is calibrated on the **full** holdout (`E_cal_raw`, size `n_calib`, e.g., `1,000` or `2,000`), while ORCA splits `E_cal_rank` 50/50 into exploration (`E1`, size `n_calib/2`) and calibration (`E2`, size `n_calib/2`). The repository explicitly notes this favors the PCP baseline (making the comparison conservative in PCP's favor).

## 2. Published Reference Values (S-Shape, $\alpha = 0.1, K = 20$)
### Check 2: Do the paper's 30 runs retrain the base model independently or reuse a single trained model?
- **Paper ([main.tex#L420](file:///d:/Projects/Neurips/ORCA-Reproduction/paper/latex_src/main.tex#L420)):** States *"Models are trained on 3,000 points; we use 500 for exploration, 500 for calibration, and 1,000 for testing. Results are averaged over 30 independent runs."* It does **not** explicitly state whether the base model is retrained on each run.
- **Official Repo v1.0.0 ([scripts/run_pipeline.py#L4-L6](file:///d:/Projects/Neurips/ORCA-Reproduction/original_repo/scripts/run_pipeline.py#L4-L6), [#L94-L151](file:///d:/Projects/Neurips/ORCA-Reproduction/original_repo/scripts/run_pipeline.py#L94-L151)):** Explicitly trains the base model **ONCE** on `idx_train`, generates samples once over `idx_pool`, and re-splits `idx_pool` into calibration/test `--n-exp` times.
- **Legacy `pcp-vcr` Tag (`main.py` lines 35–46):** Regenerated the synthetic dataset and retrained the FlexCode model from scratch on **every** repetition `exp`.
- **Verdict:** **Ambiguous in the paper; confirmed train-once in v1.0.0 vs. retrain-per-run in legacy `pcp-vcr`.** In our reproduction scripts, we must explicitly log whether a run uses **train-once pool resampling** (matching `run_pipeline.py`) or **independent per-run data/model splits** (matching literal "30 independent runs").

We will compare our reproduced measurements against **all four** published S-shape reference points:
### Check 3: Do `run_pipeline.py`'s seeds and splits genuinely match an independent-run protocol?
- **No — confirmed difference.** In `run_pipeline.py`, when `n = 5000`, `n_train = 3000`, `n_calib = 1000`, `n_test = 1000`, the evaluation pool `idx_pool` has size `5000 - 3000 = 2000`, which equals `n_calib + n_test = 2000`. Thus every repetition draws the **exact same 2,000 holdout points** and only permutes their assignment to exploration/calibration/test (and reuses the same trained model and pre-drawn sample cloud `mats`). That measures **conformal-split variance**, not full **independent-run variance**. We will document this distinction explicitly in every experiment log.

1. **Official Repository README (`QuantileNet`, $n=5000, n_{\text{calib}}=2000$, 5 runs, `milp-time-limit=60s`):**
   - `ORCA-MILP`: Coverage `0.913`, Size `0.521`, Runtime `61.0 s`
   - `ORCA-LP`: Coverage `0.914`, Size `0.534`, Runtime `7.1 s`
   - `ORCA-Greedy`: Coverage `0.910`, Size `0.493`, Runtime `4.7 s`
   - `PCP`: Coverage `0.908`, Size `0.570`, Runtime `< 0.1 s`
2. **Paper Table 2 (`QuantileForest` QRF 100 trees / `#leaf=50`, $n_{\text{train}}=3000$, 500/500/1000, 30 runs):**
   - `ORCA`: Cover `0.90 ± 0.01`, Cond_Cover `0.83 ± 0.04`, Eff **`0.51 ± 0.05`**
   - `PCP`: Cover `0.90 ± 0.02`, Cond_Cover `0.84 ± 0.03`, Eff `0.58 ± 0.01`
3. **Paper Table 4 (QRF Misspecification on S-shape):**
   - `#leaf=50`: Cov `0.90`, CondCov `0.85`, Eff(ORCA) `0.21`, Ratio ORCA/PCP `0.87`
   - `#leaf=100`: Cov `0.90`, CondCov `0.87`, Eff(ORCA) `0.52`, Ratio ORCA/PCP `0.85`
4. **Paper Table 6 (Runtime–Efficiency Tradeoff on S-shape, $K=20$, 10 runs):**
   - `PCP`: `0.00 s / 0.37` | `ORCA-MILP`: `23.15 s / 0.32` | `ORCA-LP`: `5.22 s / 0.34` | `ORCA-Greedy`: `0.06 s / 0.32`
### Check 4: Which ORCA solver produced the published Table 2 (and Table 3) `ORCA` numbers?
- **Unresolved in the paper text:**
  - Algorithm 1 ([main.tex#L183](file:///d:/Projects/Neurips/ORCA-Reproduction/paper/latex_src/main.tex#L183)) writes: *"Solve optimization problem (4) (via MILP (5)) to obtain threshold $Q_r(\hat\beta_r)$ for each $r$."*
  - However, Table 2 ([main.tex#L1136](file:///d:/Projects/Neurips/ORCA-Reproduction/paper/latex_src/main.tex#L1136)) and Table 3 ([main.tex#L1195](file:///d:/Projects/Neurips/ORCA-Reproduction/paper/latex_src/main.tex#L1195)) label the column simply **`ORCA`**, without explicitly stating whether those runs used `ORCA-MILP`, `ORCA-LP`, or `ORCA-Greedy` (and Appendix G, [main.tex#L1308](file:///d:/Projects/Neurips/ORCA-Reproduction/paper/latex_src/main.tex#L1308), recommends `ORCA-Greedy` as a practical default).
  - Consequently, `E08` (which runs `PCP`, `ORCA-LP`, and `ORCA-Greedy` for 30 runs without `ORCA-MILP`) **must NOT be called a complete Table 2 reproduction** until the solver identity is verified or `ORCA-MILP` is also evaluated.

*(Note: Notice that even inside the paper itself, Table 2 reports S-shape ORCA Eff = `0.51` while Table 4 `#leaf=50` reports `0.21` and Table 6 reports `0.32`—likely due to noise level or dataset scale differences across sub-experiments. Recording both absolute set size AND the relative ratio `Eff(ORCA) / Eff(PCP)` is therefore critical for fair verification!)*

---

## 3. Controlled Ablation Plan (Task 4)
## 2. Unresolved Internal Paper Discrepancy: S-Shape Absolute Efficiency (Table 2 vs. Table 4 vs. Table 6)

Every ablation changes **one factor at a time** while holding the data split, random seeds, and trained model identical so differences are strictly attributable to the tested variable.
Across the paper itself, three separate tables report S-shape efficiency at $\alpha = 0.1, K = 20$ with notably different absolute set sizes:
- **Table 2 ([main.tex#L1151](file:///d:/Projects/Neurips/ORCA-Reproduction/paper/latex_src/main.tex#L1151), 30 runs):** `ORCA Eff = 0.51 ± 0.05`, `PCP Eff = 0.58 ± 0.01` (ratio `ORCA/PCP = 0.879`).
- **Table 4 ([main.tex#L1271](file:///d:/Projects/Neurips/ORCA-Reproduction/paper/latex_src/main.tex#L1271), QRF `#leaf = 50`):** `ORCA Eff = 0.21`, ratio `ORCA/PCP = 0.87` (implying `PCP Eff ≈ 0.24`), whereas `#leaf = 100` gives `ORCA Eff = 0.52`, ratio `0.85`.
- **Table 6 ([main.tex#L1321-L1324](file:///d:/Projects/Neurips/ORCA-Reproduction/paper/latex_src/main.tex#L1321-L1324), 10 runs, $K = 20$):** `PCP = 0.37`, `ORCA-MILP = 0.32`, `ORCA-LP = 0.34`, `ORCA-Greedy = 0.32` (ratio `ORCA/PCP = 0.865`).
- **Official Repo README (`QuantileNet`, $n=5000, n_{\text{calib}}=2000$, 5 runs):** `PCP = 0.570`, `ORCA-MILP = 0.521`, `ORCA-LP = 0.534`, `ORCA-Greedy = 0.493` (ratios `0.865–0.937`).

### Essential Ablations (Must Run)
1. **A1 — `with_zero` Fairness Ablation (`False` vs. `True` consistently across MILP, LP, Greedy):**
   - *Why essential:* Directly tests Discrepancy 1. Resolves whether ORCA-Greedy beats ORCA-MILP in the README simply because Greedy had `with_zero=True` hardcoded while MILP/LP had `with_zero=False`.
2. **A2 — Neighbor Parameter Ablation (`m = 5` vs. `m = 7`):**
   - *Why essential:* Directly tests Discrepancy 2 ($\lceil\sqrt{20}\rceil = 5$ in paper vs. $\lceil 20/3 \rceil = 7$ in code). Paper Table 5 predicts a sharp sensitivity around small $m$.
3. **A3 — Base Model Ablation (`QuantileNet` vs. `QuantileForest` QRF):**
   - *Why essential:* Directly tests Discrepancy 3 (`QuantileNet` in `run_pipeline.py` vs. QRF `100` trees / `min_samples_leaf=50` in Paper Appendix D.1). Also validates our `QuantileForest` pipeline before applying it to the official Blog/Fb1/Fb2 real-data claim.
4. **A4 — Solver Comparison (`PCP` vs. `ORCA-MILP` vs. `ORCA-LP` vs. `ORCA-Greedy`):**
   - *Why essential:* Directly tests the paper's efficiency-vs-runtime claim (Table 6) and verifies that all three ORCA solvers maintain ~90% coverage while improving set size over PCP.
**Status: UNRESOLVED.** The paper does not state why Table 2 (`0.51`), Table 4 `#leaf=50` (`0.21`), and Table 6 (`0.32`) differ in absolute scale while sharing a very consistent relative ratio (`ORCA/PCP ≈ 0.85–0.88`). We will **not** invent an explanation; instead, we will record both absolute `size_mean` AND the relative ratio `Eff(ORCA) / Eff(PCP)` in all our verification tables and investigate empirically in Phase 5.

### Optional / Extended Ablations (Recommended for Statistical Rigor)
5. **A5 — Repetition Count Ablation (`5 runs` vs. `30 runs`):**
   - *Why optional (but high value):* Tests whether the 5-run README benchmark has high variance compared to the paper's 30-run protocol. Fast for `PCP`, `ORCA-LP`, and `ORCA-Greedy` (~1–3 minutes total for 30 runs); for `ORCA-MILP`, 30 runs at 60s limit would take up to ~30 minutes, so we can run 30 runs for `PCP`/`LP`/`Greedy` and 5–10 runs (or 30 runs with 30s/60s cap) for `MILP` depending on CPU speed observed in Phase 3.
---

## 3. Side-by-Side Configuration: Repository Default vs. Paper Synthetic Setup

| Parameter | Repo README Baseline (`E01`) | Paper Synthetic Setup (`E04` pilot / `E08`–`E10`) |
| :--- | :--- | :--- |
| **Dataset** | `s-shape` (`make_s_curve`, `noise=0.01`) | `s-shape` (`make_s_curve`, `noise=0.01`) |
| **Splits ($n_{\text{train}}/n_1/n_2/n_{\text{test}}$)** | `2000 / 1000 / 1000 / 1000` ($n=5000$) | `3000 / 500 / 500 / 1000` ($n=5000$) |
| **Base generative model** | `QuantileNet` (`hidden=256`, `epochs=500`, `lr=5e-3`) | `QuantileForest` (`n_estimators=100`, `min_samples_leaf=50`, `0.01..0.99`) |
| **$K$ and $m$** | $K=20$, $m=7$ (`ceil(K/3)`) | $K=20$, $m=5$ (`ceil(sqrt(K))`) |
| **$\alpha$** | `0.10` | `0.10` |
| **`with_zero`** | Asymmetric (`False` MILP/LP; `True` Greedy) | Consistent (`True` across all ORCA solvers) |
| **Repetitions** | `5` runs (train-once pool resampling) | `5` runs (`E04` pilot) / `30` runs (`E08`–`E10`) |
| **Solvers** | `PCP`, `ORCA-MILP`, `ORCA-LP`, `ORCA-Greedy` | `PCP`, `ORCA-MILP`, `ORCA-LP`, `ORCA-Greedy` (see `experiment_matrix.csv`) |

---

## 4. Expected Computational Requirements (CPU-Only Laptop Estimate)
## 4. Controlled Ablations Summary (`research/experiment_matrix.csv`)

All S-shape experiments run cleanly on CPU (no GPU required):
- **`QuantileNet` training** (`n_train=2000–3000`, `hidden=256`, 500 epochs): ~5–15 seconds on CPU.
- **`QuantileForest` training** (`n_train=3000`, 100 trees, `min_samples_leaf=50`): ~1–3 seconds on CPU.
- **Stage 2 Solvers (per run, $n_1=500$ to $1000, K=20$):**
  - `PCP`: `< 0.05 s`
  - `ORCA-Greedy`: `~0.1 – 5 s`
  - `ORCA-LP` (GLOP): `~2 – 8 s`
  - `ORCA-MILP` (CP-SAT): capped at `60 s` per run (the main runtime bottleneck).
- **Total Estimated Wall-Clock Budget for Full S-Shape Matrix (`experiment_matrix.csv`):**
  - Core baseline + essential ablations (5 runs each for MILP, 5–30 runs for LP/Greedy/PCP): **~15–25 minutes total** on a standard multi-core CPU.
  - Full 30-run MILP sweep (optional): add **~20–30 minutes** (only run with explicit user approval).
- **Essential Diagnostics & Pilots:**
  - `E01`–`E03`: Repo README baseline + consistent `with_zero=False` vs. `with_zero=True` across MILP, LP, and Greedy.
  - `E04`: **5-run pilot** of the Paper Table 2 QRF configuration (`m=5`, `with_zero=True`, 3000/500/500/1000) — explicitly labeled a **pilot**, not a complete Table 2 reproduction.
  - `E05`: Controlled `m=5` vs. `m=7` comparison on the Paper QRF setup.
  - `E06`: Controlled `QuantileNet` vs. `QuantileForest` comparison on identical 3000/500/500/1000 splits.
  - `E08`: 30-run stability test for `PCP`, `ORCA-LP`, and `ORCA-Greedy` on the Paper QRF setup — explicitly labeled as **partial-solver stability test** (does not claim complete Table 2 reproduction because Table 2's exact solver—MILP vs. LP vs. Greedy—is unresolved in the paper).
- **Optional Extended Experiments:** `E07` (`QuantileNet` `m=7`), `E09` (30-run fast solvers at `m=7`), `E10` (30-run `ORCA-MILP`, ~25 min).
