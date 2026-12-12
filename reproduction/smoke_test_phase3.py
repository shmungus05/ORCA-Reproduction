"""Phase 3 Smoke Test: verify OR-Tools, quantile-forest, QuantileNet, and all ORCA solvers.

Does NOT modify original_repo/. Uses tiny problem sizes for fast verification (<15s).
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "original_repo"))

import numpy as np
from ortools.linear_solver import pywraplp
from ortools.sat.python import cp_model

from orca import conformal, data, metrics, models, sampling


def main():
    t_start = time.time()
    report = {"status": "running", "checks": {}}

    # 1. Verify OR-Tools backends directly
    glop = pywraplp.Solver.CreateSolver("GLOP")
    assert glop is not None, "OR-Tools GLOP solver unavailable"
    cp = cp_model.CpModel()
    x = cp.NewIntVar(0, 10, "x")
    cp.Maximize(x)
    cp_solver = cp_model.CpSolver()
    cp_status = cp_solver.Solve(cp)
    assert cp_status == cp_model.OPTIMAL and cp_solver.Value(x) == 10
    report["checks"]["ortools_glop"] = "OK"
    report["checks"]["ortools_cpsat"] = "OK"
    print("[check] OR-Tools GLOP & CP-SAT: OK")

    # 2. Generate tiny synthetic s-shape dataset
    X, Y = data.generate_synthetic("s-shape", n=600, noise=0.01, seed=0)
    idx_train, idx_pool = data.train_pool_split(len(X), n_train=300, seed=0)
    idx_cal, idx_test = data.sample_cal_test_from_pool(idx_pool, n_calib=200, n_test=100, seed=1000)

    # 3. Verify QuantileNet + all 3 ORCA solvers + PCP
    t0 = time.time()
    qnet = models.QuantileNet(
        num_features=X.shape[1],
        num_hidden=64,
        num_epochs=50,
        batch_size=128,
        random_state=0,
        verbose=False,
    )
    qnet.fit(X[idx_train], Y[idx_train].ravel())
    qnet_sec = round(time.time() - t0, 3)
    print(f"[check] QuantileNet fit: OK ({qnet_sec}s, final loss={qnet.loss_history[-1]:.5f})")

    mats_qnet = sampling.build_sample_matrices(
        qnet, X[idx_pool], Y[idx_pool], n_sample=10, rng=np.random.default_rng(7), k_neighbor=4
    )
    pool_pos = {int(g): i for i, g in enumerate(idx_pool)}
    cal_pos = np.array([pool_pos[int(i)] for i in idx_cal])
    test_pos = np.array([pool_pos[int(i)] for i in idx_test])
    expl_idx, cal_idx = conformal.split_exploration_calibration(len(idx_cal), seed=1099)

    E1 = mats_qnet["E"][cal_pos][expl_idx]
    E2 = mats_qnet["E"][cal_pos][cal_idx]
    E_test_rank = mats_qnet["E"][test_pos]
    Yhat_test_rank = mats_qnet["Y_hat_ranked"][test_pos]

    pcp = conformal.PCP(alpha=0.1, dimension_y=1)
    pcp.calibrate(mats_qnet["E_unranked"][cal_pos])
    pcp_cov = float(pcp.coverage(mats_qnet["E_unranked"][test_pos]).mean())
    pcp_size = float(
        metrics.region_size(
            mats_qnet["Y_hat"][test_pos], pcp.radius, reference_data=Y, dimension_y=1
        ).mean()
    )
    solver_results = {
        "PCP": {"coverage": round(pcp_cov, 4), "size_mean": round(pcp_size, 4)}
    }
    print(f"[smoke/QNet] PCP         coverage={pcp_cov:.3f} size={pcp_size:.4f}")

    for solver_name in ("milp", "lp", "greedy"):
        t_s = time.time()
        kwargs = {"with_zero": True}
        if solver_name == "milp":
            kwargs["time_limit"] = 15.0
        orca = conformal.ORCA(alpha=0.1, dimension_y=1, solver=solver_name, **kwargs)
        orca.fit_calibrate(E1, E2)
        cov = float(orca.coverage(E_test_rank).mean())
        size = float(
            metrics.region_size(
                Yhat_test_rank, orca.radius, reference_data=Y, dimension_y=1
            ).mean()
        )
        dt = round(time.time() - t_s, 3)
        solver_results[f"ORCA-{solver_name.upper()}"] = {
            "coverage": round(cov, 4),
            "size_mean": round(size, 4),
            "scale_q": round(float(orca.scale), 4),
            "runtime_sec": dt,
            "status": str(orca.solver_result["details"].get("status", "ok")),
        }
        print(
            f"[smoke/QNet] ORCA-{solver_name.upper():<6} coverage={cov:.3f} "
            f"size={size:.4f} scale={orca.scale:.4f} ({dt}s)"
        )

    report["checks"]["qnet_smoke"] = {"train_sec": qnet_sec, "results": solver_results}

    # 4. Verify QuantileForest (quantile-forest package) + ORCA-Greedy + PCP
    t0 = time.time()
    qrf = models.QuantileForest(n_estimators=20, min_samples_leaf=20, random_state=0)
    qrf.fit(X[idx_train], Y[idx_train].ravel())
    qrf_sec = round(time.time() - t0, 3)
    mats_qrf = sampling.build_sample_matrices(
        qrf, X[idx_pool], Y[idx_pool], n_sample=10, rng=np.random.default_rng(7), k_neighbor=4
    )
    E1_q = mats_qrf["E"][cal_pos][expl_idx]
    E2_q = mats_qrf["E"][cal_pos][cal_idx]
    orca_qrf = conformal.ORCA(alpha=0.1, dimension_y=1, solver="greedy", with_zero=True)
    orca_qrf.fit_calibrate(E1_q, E2_q)
    qrf_cov = float(orca_qrf.coverage(mats_qrf["E"][test_pos]).mean())
    qrf_size = float(
        metrics.region_size(
            mats_qrf["Y_hat_ranked"][test_pos], orca_qrf.radius, reference_data=Y, dimension_y=1
        ).mean()
    )
    report["checks"]["qrf_smoke"] = {
        "train_sec": qrf_sec,
        "coverage": round(qrf_cov, 4),
        "size_mean": round(qrf_size, 4),
    }
    print(f"[smoke/QRF ] ORCA-GREEDY coverage={qrf_cov:.3f} size={qrf_size:.4f} (train {qrf_sec}s)")

    report["status"] = "PASSED"
    report["total_sec"] = round(time.time() - t_start, 3)

    out_path = ROOT / "logs" / "phase3_smoke_test_results.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\n[DONE] Phase 3 smoke test PASSED in {report['total_sec']}s -> {out_path}")


if __name__ == "__main__":
    main()
