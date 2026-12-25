"""Benchmark C++17 vs Python PTDF/LODF, N-1 contingency screening, and ADMM vs HiGHS scaling."""

from __future__ import annotations

import json
from pathlib import Path
import time
import numpy as np

from nodal_grid.admm_oracle import (
    build_single_hour_dcopf_qp,
    extract_lmp_from_admm,
    solve_admm_qp,
    solve_admm_qp_python,
    solve_single_hour_dcopf_highs,
)
from nodal_grid.networks import build_ieee30_network, build_scalable_meshed_grid
from nodal_grid.physics import (
    CPP_AVAILABLE,
    compute_ptdf_lodf,
    compute_ptdf_lodf_python,
    screen_n1_contingencies,
    screen_n1_contingencies_python,
)


def _median_ms(fn, repeats: int = 5) -> tuple[float, object]:
    # Warm-up once
    out = fn()
    times = []
    for _ in range(repeats):
        t0 = time.perf_counter()
        out = fn()
        times.append((time.perf_counter() - t0) * 1000.0)
    return float(np.median(times)), out


def run_cpp_benchmarks(output_path: Path) -> dict:
    if not CPP_AVAILABLE:
        raise RuntimeError("C++17 extension _grid_core is required for C++ benchmarks.")

    rng = np.random.default_rng(2026)

    # 1. N-1 Screening & PTDF/LODF scaling across 5 grid sizes
    grid_specs = [
        ("IEEE-30", build_ieee30_network()),
        ("Meshed-57", build_scalable_meshed_grid(57, seed=11)),
        ("Meshed-118", build_scalable_meshed_grid(118, seed=22)),
        ("Meshed-200", build_scalable_meshed_grid(200, seed=33)),
        ("Meshed-300", build_scalable_meshed_grid(300, seed=44)),
    ]

    n1_rows = []
    m_states = 120  # e.g., 5 scenarios x 24 hours
    for label, net in grid_specs:
        ptdf_cpp_ms, sens_cpp = _median_ms(lambda n=net: compute_ptdf_lodf(n, use_cpp=True), repeats=3)
        ptdf_py_ms, py_tup = _median_ms(
            lambda n=net: compute_ptdf_lodf_python(n.n_buses, n.from_bus, n.to_bus, n.reactance, n.slack_bus),
            repeats=3,
        )
        max_ptdf_diff = float(np.max(np.abs(sens_cpp.ptdf - py_tup[0])))
        max_lodf_diff = float(np.max(np.abs(sens_cpp.lodf - py_tup[1])))

        # Generate stressed base flows across M states
        p_injs = rng.normal(0.0, 22.0, size=(m_states, net.n_buses))
        p_injs -= p_injs.mean(axis=1, keepdims=True)
        flows = p_injs @ sens_cpp.ptdf.T

        cpp_ms, res_cpp = _median_ms(
            lambda f=flows, s=sens_cpp, n=net: screen_n1_contingencies(f, s, n.rate_emerg, tol=1e-4, max_cuts=256, use_cpp=True),
            repeats=5,
        )
        # Fewer Python repeats on large grids so benchmark finishes quickly
        py_rep = 5 if net.n_buses <= 118 else 2
        py_ms, res_py = _median_ms(
            lambda f=flows, s=sens_cpp, n=net: screen_n1_contingencies_python(f, s.lodf, n.rate_emerg, s.is_bridge, tol=1e-4, max_cuts=256),
            repeats=py_rep,
        )
        assert res_cpp["total_violations"] == res_py["total_violations"]
        max_viol_diff = abs(float(res_cpp["max_violation_mw"]) - float(res_py["max_violation_mw"]))
        n_checks = int(m_states * net.n_lines * max(0, int(np.sum(~sens_cpp.is_bridge)) - 1))

        n1_rows.append({
            "network": label,
            "n_buses": net.n_buses,
            "n_lines": net.n_lines,
            "non_bridge_lines": int(np.sum(~sens_cpp.is_bridge)),
            "m_states": m_states,
            "total_contingency_checks": n_checks,
            "total_violations": int(res_cpp["total_violations"]),
            "ptdf_cpp_ms": ptdf_cpp_ms,
            "ptdf_py_ms": ptdf_py_ms,
            "max_ptdf_diff": max_ptdf_diff,
            "max_lodf_diff": max_lodf_diff,
            "n1_cpp_ms": cpp_ms,
            "n1_py_ms": py_ms,
            "n1_speedup": float(py_ms / max(cpp_ms, 1e-6)),
            "n1_throughput_mchecks_per_sec": float((n_checks / 1e6) / max(cpp_ms / 1000.0, 1e-9)),
            "max_viol_diff": max_viol_diff,
        })

    # 2. ADMM C++17 vs Python ADMM vs HiGHS Exact LP & Warm-Start Rolling Re-dispatch
    admm_rows = []
    for label, net in grid_specs[:3]:  # IEEE-30, Meshed-57, Meshed-118
        sens = compute_ptdf_lodf(net, use_cpp=True)
        load_t0 = net.base_load * 0.90
        ren_t0 = net.ren_cap * 0.45

        # Quadratic DC-OPF (cold & warm-start C++ vs Python ADMM)
        prob_qp0 = build_single_hour_dcopf_qp(net, sens, load_t0, ren_t0, use_quadratic=True)
        r_cpp0 = solve_admm_qp(
            prob_qp0["q_diag"], prob_qp0["c"], prob_qp0["a_csr"], prob_qp0["l"], prob_qp0["u"],
            use_cpp=True, rho=0.5, max_iter=5000, eps_abs=1e-5, eps_rel=1e-5,
        )
        r_py0 = solve_admm_qp_python(
            prob_qp0["q_diag"], prob_qp0["c"], prob_qp0["a_csr"], prob_qp0["l"], prob_qp0["u"],
            rho=0.5, max_iter=5000, eps_abs=1e-5, eps_rel=1e-5,
        )
        parity_x_diff = float(np.max(np.abs(r_cpp0["x"] - r_py0["x"])))
        parity_obj_diff = abs(float(r_cpp0["objective"]) - float(r_py0["objective"]))

        # Rolling 5-minute perturbation (+2% load, -3% renewable)
        load_t1 = load_t0 * 1.02
        ren_t1 = ren_t0 * 0.97
        prob_qp1 = build_single_hour_dcopf_qp(net, sens, load_t1, ren_t1, use_quadratic=True)
        cpp_cold_ms, r_cold = _median_ms(
            lambda p=prob_qp1: solve_admm_qp(
                p["q_diag"], p["c"], p["a_csr"], p["l"], p["u"],
                use_cpp=True, rho=0.5, max_iter=5000, eps_abs=1e-5, eps_rel=1e-5,
            ),
            repeats=5,
        )
        cpp_warm_ms, r_warm = _median_ms(
            lambda p=prob_qp1, r0=r_cpp0: solve_admm_qp(
                p["q_diag"], p["c"], p["a_csr"], p["l"], p["u"],
                use_cpp=True, rho=0.5, max_iter=5000, eps_abs=1e-5, eps_rel=1e-5,
                x0=r0["x"], z0=r0["z"], y0=r0["y"],
            ),
            repeats=5,
        )

        # Pure LP comparison: C++17 ADMM vs SciPy/HiGHS exact LP
        prob_lp = build_single_hour_dcopf_qp(net, sens, load_t0, ren_t0, use_quadratic=False)
        admm_lp_ms, r_admm_lp = _median_ms(
            lambda p=prob_lp: solve_admm_qp(
                p["q_diag"], p["c"], p["a_csr"], p["l"], p["u"],
                use_cpp=True, rho=1.0, max_iter=10000, eps_abs=1e-7, eps_rel=1e-7,
            ),
            repeats=3,
        )
        highs_lp_ms, r_highs = _median_ms(
            lambda n=net, s=sens, l=load_t0, r=ren_t0: solve_single_hour_dcopf_highs(n, s, l, r),
            repeats=5,
        )
        lmp_admm = extract_lmp_from_admm(sens, r_admm_lp["y"], prob_lp["line_row_start"])
        lmp_mae = float(np.mean(np.abs(lmp_admm - r_highs["lmp"])))
        rel_obj_gap_pct = float(100.0 * abs(r_admm_lp["objective"] - r_highs["objective"]) / max(abs(r_highs["objective"]), 1e-9))

        admm_rows.append({
            "network": label,
            "n_buses": net.n_buses,
            "n_vars": int(prob_qp0["c"].shape[0]),
            "n_constraints": int(prob_qp0["l"].shape[0]),
            "qp_cpp_cold_ms": cpp_cold_ms,
            "qp_cpp_warm_ms": cpp_warm_ms,
            "qp_py_cold_ms": float(r_py0["elapsed_ms"]),
            "qp_cpp_vs_py_speedup": float(r_py0["elapsed_ms"] / max(cpp_cold_ms, 1e-6)),
            "qp_warm_speedup": float(cpp_cold_ms / max(cpp_warm_ms, 1e-6)),
            "qp_cold_iters": int(r_cold["iterations"]),
            "qp_warm_iters": int(r_warm["iterations"]),
            "qp_parity_max_x_diff": parity_x_diff,
            "qp_parity_obj_diff": parity_obj_diff,
            "lp_admm_cpp_ms": admm_lp_ms,
            "lp_highs_ms": highs_lp_ms,
            "lp_admm_iters": int(r_admm_lp["iterations"]),
            "lp_admm_converged": bool(r_admm_lp["converged"]),
            "lp_rel_obj_gap_pct": rel_obj_gap_pct,
            "lp_lmp_mae_usd": lmp_mae,
        })

    payload = {
        "cpp_available": CPP_AVAILABLE,
        "n1_screening_scaling": n1_rows,
        "admm_vs_highs": admm_rows,
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return payload


if __name__ == "__main__":
    res = run_cpp_benchmarks(Path("reports/cpp_benchmark.json"))
    print("N-1 Screening Scaling:")
    for r in res["n1_screening_scaling"]:
        print(
            f"  {r['network']:10s} | L={r['n_lines']:3d} | C++ {r['n1_cpp_ms']:6.3f} ms vs Py {r['n1_py_ms']:8.2f} ms "
            f"| {r['n1_speedup']:6.1f}x | {r['n1_throughput_mchecks_per_sec']:.1f} Mchk/s"
        )
    print("ADMM vs HiGHS:")
    for r in res["admm_vs_highs"]:
        print(
            f"  {r['network']:10s} | QP C++ cold {r['qp_cpp_cold_ms']:.2f}ms warm {r['qp_cpp_warm_ms']:.2f}ms "
            f"(vs Py {r['qp_py_cold_ms']:.1f}ms = {r['qp_cpp_vs_py_speedup']:.1f}x) | LP gap {r['lp_rel_obj_gap_pct']:.4f}%"
        )
