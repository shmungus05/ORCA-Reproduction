# ORCA Reproduction — NeurIPS 2026 ML Intern Reproduction Hackathon

Independent reproduction, code audit, and verification workspace for:

> **Generative Conformal Prediction with Optimized Coverage Allocation (ORCA)**  
> Minxing Zheng & Shixiang Zhu (Carnegie Mellon University), NeurIPS 2026 ([arXiv:2410.13735](https://arxiv.org/abs/2410.13735))

## Repository Structure

- `original_repo/` — Unmodified official repository ([Minxing-Zheng/ORCA](https://github.com/Minxing-Zheng/ORCA), pinned at commit `596d98b`, v1.0.0) linked as a git submodule.
- `docs/` — Phase 1 Research Report (`PHASE1_RESEARCH_REPORT.md`) and Phase 2 Code Audit (`PHASE2_CODE_AUDIT.md`).
- `research/` — Phase 2.1 discrepancy verification (`discrepancy_verification.md`), revised reproduction protocol (`reproduction_protocol.md`), experiment matrix (`experiment_matrix.csv`), checklist (`reproduction_checklist.md`), and Table 3 real-data feasibility study (`real_data_feasibility.md`).
- `reproduction/` — Separate reproduction & verification scripts (`inspect_env.py`, `smoke_test_phase3.py`), kept strictly distinct from `original_repo/`.
- `environment/` — Frozen package versions (`requirements_frozen.txt`) and local hardware specification (`hardware_info.json`).
- `logs/` — Full installation and Phase 3 smoke-test execution logs.
- `paper/` — Downloaded camera-ready PDF, arXiv LaTeX source, official NeurIPS 2026 hackathon claim JSON (`hf_claim_2410.13735.json`), and reference dataset loaders.

## Environment Reproduction

```bash
python -m venv .venv
# Activate .venv, then install:
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -r environment/requirements_frozen.txt
python reproduction/smoke_test_phase3.py
```
