# ORCA Reproduction Checklist

## Phase 1 & 2: Research, Audit & Planning
- [x] Download and read complete camera-ready ORCA paper (`arXiv:2410.13735`, LaTeX + PDF)
- [x] Clone unmodified official repository (`Minxing-Zheng/ORCA`, commit `596d98b`) into `original_repo/`
- [x] Verify official NeurIPS 2026 ML Intern Reproduction Hackathon claim list (`Neurips-2026-MLIntern-Repro/papers`)
- [x] Confirm `arXiv:2410.13735` eligibility and extract verbatim Table 3 central claim (Blog, Fb1, Fb2)
- [x] Verify all 6 paper-vs-repository discrepancies with exact file paths, function names, and line numbers (`research/discrepancy_verification.md`)
- [x] Design S-shape reproduction protocol separating Repo Default vs. Exact Paper setup (`research/reproduction_protocol.md`)
- [x] Build structured experiment and ablation matrix (`research/experiment_matrix.csv`)
- [ ] **User Approval Gate:** Approve Phase 2.1 plan and authorize Phase 3 (Environment Setup)

## Phase 3: Reproducible Environment Setup (Pending Approval)
- [ ] Audit local hardware (CPU cores, RAM, GPU availability, Python version)
- [ ] Create isolated virtual environment (`.venv/`)
- [ ] Install pinned core dependencies (`numpy>=1.24,<2.0`, `pandas`, `scipy`, `scikit-learn`, `torch`, `matplotlib`, `ortools`)
- [ ] Install optional `quantile-forest>=1.3` (required for Paper's QRF model & Table 3 real-data claim)
- [ ] Save exact frozen environment (`environment/requirements_frozen.txt` and hardware spec JSON)
- [ ] Run fast smoke test of unmodified `original_repo/scripts/run_pipeline.py` (1 run, small `n`) to verify execution

## Phase 4A: Synthetic S-Shape Verification & Controlled Ablations (Pending Approval)
- [ ] Keep `original_repo/` strictly unmodified; write all experiment runners in `reproduction/`
- [ ] Run `E01_repo_readme` (exact README command) and compare against README table
- [ ] Run `E02` & `E03` (`with_zero=False` vs. `True` consistently across MILP/LP/Greedy)
- [ ] Run `E04`, `E05`, `E06` (Paper QRF setup, `m=5` vs. `m=7`, `QuantileNet` vs. `QuantileForest`)
- [ ] Run `E08` (30-run statistical stability for PCP/LP/Greedy) and optional `E07`/`E09`/`E10` if approved
- [ ] Preserve all raw CSVs, solver statuses, CP-SAT gaps/bounds, random seeds, configs, and stdout logs in `results/`

## Phase 4B: Official Hackathon Central Claim — Real Data (Table 3: Blog, Fb1, Fb2)
- [ ] Acquire public UCI datasets (Blog Feedback, Facebook Comment Volume Fb1 & Fb2) and verify sample/feature counts against Paper Table 1
- [ ] Implement clean, documented data loaders in `reproduction/datasets/`
- [ ] Run 30-run QRF (`100` trees, `min_samples_leaf=50`) ORCA vs. PCP comparison at $\alpha=0.1, K=20$ on Blog, Fb1, and Fb2
- [ ] Evaluate against official falsification criterion (~0.90 marginal coverage and clearly smaller mean set size than PCP)

## Phases 5–9: Verification, Analysis, Explorer App, Publication & Submission
- [ ] Phase 5: Discrepancy investigation & scientifically justified reproduction verdict
- [ ] Phase 6: Publication-ready tables, visualizations, and sensitivity plots
- [ ] Phase 7: Build original Gradio app (*ORCA Research Explorer*) backed by real logged results
- [ ] Phase 8: Package public Hugging Face Space (after explicit user approval)
- [ ] Phase 9: Finalize hackathon submission package and auditable workflow record
