"""Tests for DC power flow physics, Sherman-Morrison LODF, and C++17 vs Python parity."""

from __future__ import annotations

import numpy as np
import pytest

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
    verify_post_contingency_exact,
)


def test_cpp_extension_compiled_and_loaded() -> None:
    assert CPP_AVAILABLE is True, "C++17 pybind11 extension _grid_core must be built and importable."


@pytest.mark.parametrize("net_builder", [build_ieee30_network, lambda: build_scalable_meshed_grid(57, seed=11)])
def test_ptdf_lodf_cpp_vs_python_parity(net_builder) -> None:
    net = net_builder()
    sens_cpp = compute_ptdf_lodf(net, use_cpp=True)
    ptdf_py, lodf_py, bridge_py = compute_ptdf_lodf_python(
        net.n_buses, net.from_bus, net.to_bus, net.reactance, net.slack_bus
    )
    assert np.max(np.abs(sens_cpp.ptdf - ptdf_py)) < 1e-11
    assert np.max(np.abs(sens_cpp.lodf - lodf_py)) < 1e-11
    assert np.array_equal(sens_cpp.is_bridge, bridge_py)
    # Slack column of PTDF must be identically zero
    assert np.max(np.abs(sens_cpp.ptdf[:, net.slack_bus])) < 1e-14


def test_lodf_matches_exact_physical_line_removal_all_non_bridge_lines() -> None:
    """Verify Sherman-Morrison LODF equals physically removing each line and re-solving KVL/KCL."""
    net = build_ieee30_network()
    sens = compute_ptdf_lodf(net, use_cpp=True)

    rng = np.random.default_rng(2026)
    p_inj = rng.normal(0.0, 15.0, size=net.n_buses)
    p_inj -= np.mean(p_inj)  # exact zero-sum balanced injections
    base_flows = sens.ptdf @ p_inj

    non_bridge_lines = np.where(~sens.is_bridge)[0]
    assert non_bridge_lines.size >= 35, "IEEE 30-bus should have >= 35 non-bridge lines."

    for out_k in non_bridge_lines:
        pred_post = base_flows + sens.lodf[:, int(out_k)] * base_flows[int(out_k)]
        exact_post = verify_post_contingency_exact(net, p_inj, int(out_k))
        max_err = float(np.max(np.abs(pred_post - exact_post)))
        assert max_err < 1e-10, f"LODF mismatch on outage line {out_k}: {max_err}"


def test_n1_screening_cpp_vs_python_exact_parity() -> None:
    net = build_ieee30_network()
    sens = compute_ptdf_lodf(net, use_cpp=True)
    rng = np.random.default_rng(99)

    # Create 48 stressed injection profiles so multiple N-1 violations trigger
    p_injs = rng.normal(0.0, 28.0, size=(48, net.n_buses))
    p_injs -= p_injs.mean(axis=1, keepdims=True)
    flows = p_injs @ sens.ptdf.T

    res_cpp = screen_n1_contingencies(flows, sens, net.rate_emerg, tol=1e-4, max_cuts=200, use_cpp=True)
    res_py = screen_n1_contingencies_python(flows, sens.lodf, net.rate_emerg, sens.is_bridge, tol=1e-4, max_cuts=200)

    assert res_cpp["total_violations"] == res_py["total_violations"]
    assert res_cpp["total_violations"] > 0
    assert abs(res_cpp["max_violation_mw"] - res_py["max_violation_mw"]) < 1e-11
    assert np.array_equal(res_cpp["m_idx"], res_py["m_idx"])
    assert np.array_equal(res_cpp["mon_line"], res_py["mon_line"])
    assert np.array_equal(res_cpp["out_line"], res_py["out_line"])
    assert np.array_equal(res_cpp["sign"], res_py["sign"])
    assert np.max(np.abs(res_cpp["violation_mw"] - res_py["violation_mw"])) < 1e-11


def test_admm_cpp_vs_python_parity_and_highs_agreement() -> None:
    net = build_ieee30_network()
    sens = compute_ptdf_lodf(net, use_cpp=True)
    load_bus = net.base_load * 0.92
    ren_avail = net.ren_cap * np.array([0.45, 0.38, 0.55, 0.50])

    # 1. Quadratic DC-OPF: exact C++17 vs Python ADMM parity
    prob_qp = build_single_hour_dcopf_qp(net, sens, load_bus, ren_avail, use_quadratic=True)
    res_cpp = solve_admm_qp(
        prob_qp["q_diag"], prob_qp["c"], prob_qp["a_csr"], prob_qp["l"], prob_qp["u"],
        use_cpp=True, max_iter=5000, eps_abs=1e-6, eps_rel=1e-6,
    )
    res_py = solve_admm_qp_python(
        prob_qp["q_diag"], prob_qp["c"], prob_qp["a_csr"], prob_qp["l"], prob_qp["u"],
        max_iter=5000, eps_abs=1e-6, eps_rel=1e-6,
    )
    assert res_cpp["converged"] and res_py["converged"]
    assert res_cpp["iterations"] == res_py["iterations"]
    assert np.max(np.abs(res_cpp["x"] - res_py["x"])) < 1e-9
    assert np.max(np.abs(res_cpp["y"] - res_py["y"])) < 1e-8
    assert abs(res_cpp["objective"] - res_py["objective"]) / abs(res_py["objective"]) < 1e-10

    # 2. Pure LP DC-OPF: verify C++17 ADMM agrees with exact HiGHS LP objective & LMPs
    prob_lp = build_single_hour_dcopf_qp(net, sens, load_bus, ren_avail, use_quadratic=False)
    res_admm_lp = solve_admm_qp(
        prob_lp["q_diag"], prob_lp["c"], prob_lp["a_csr"], prob_lp["l"], prob_lp["u"],
        use_cpp=True, rho=1.0, max_iter=8000, eps_abs=1e-7, eps_rel=1e-7,
    )
    res_highs = solve_single_hour_dcopf_highs(net, sens, load_bus, ren_avail)
    rel_obj_gap = abs(res_admm_lp["objective"] - res_highs["objective"]) / abs(res_highs["objective"])
    assert rel_obj_gap < 1e-3, f"ADMM vs HiGHS objective gap too large: {rel_obj_gap}"

    lmp_admm = extract_lmp_from_admm(sens, res_admm_lp["y"], prob_lp["line_row_start"])
    lmp_highs = res_highs["lmp"]
    assert np.mean(np.abs(lmp_admm - lmp_highs)) < 1e-2


def test_admm_warm_start_accelerates_rolling_redispatch() -> None:
    net = build_ieee30_network()
    sens = compute_ptdf_lodf(net, use_cpp=True)
    load_t0 = net.base_load * 0.90
    ren_t0 = net.ren_cap * np.array([0.40, 0.35, 0.50, 0.45])
    p0 = build_single_hour_dcopf_qp(net, sens, load_t0, ren_t0, use_quadratic=True)
    r0 = solve_admm_qp(p0["q_diag"], p0["c"], p0["a_csr"], p0["l"], p0["u"], use_cpp=True, eps_abs=1e-6, eps_rel=1e-6)
    assert r0["converged"]

    # 5-minute rolling perturbation (+2.5% load, -3% wind)
    load_t1 = load_t0 * 1.025
    ren_t1 = ren_t0 * 0.97
    p1 = build_single_hour_dcopf_qp(net, sens, load_t1, ren_t1, use_quadratic=True)
    r_cold = solve_admm_qp(p1["q_diag"], p1["c"], p1["a_csr"], p1["l"], p1["u"], use_cpp=True, eps_abs=1e-6, eps_rel=1e-6)
    r_warm = solve_admm_qp(
        p1["q_diag"], p1["c"], p1["a_csr"], p1["l"], p1["u"], use_cpp=True,
        eps_abs=1e-6, eps_rel=1e-6, x0=r0["x"], z0=r0["z"], y0=r0["y"],
    )
    assert r_cold["converged"] and r_warm["converged"]
    assert r_warm["iterations"] < r_cold["iterations"]
    assert abs(r_warm["objective"] - r_cold["objective"]) / abs(r_cold["objective"]) < 2e-4
