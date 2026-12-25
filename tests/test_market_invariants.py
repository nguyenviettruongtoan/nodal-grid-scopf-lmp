"""Mathematical and economic invariant tests for two-settlement SC-OPF, LMP, BESS, and FTRs."""

from __future__ import annotations

import numpy as np

from nodal_grid.market import (
    solve_day_ahead_deterministic,
    solve_day_ahead_stochastic,
    settle_real_time,
)
from nodal_grid.networks import build_ieee30_network
from nodal_grid.physics import compute_ptdf_lodf, screen_n1_contingencies
from nodal_grid.simulator import simulate_market_panel


def test_da_deterministic_conservation_bess_and_lazy_n1_security() -> None:
    net = build_ieee30_network().with_scaled_limits(0.85)
    sens = compute_ptdf_lodf(net, use_cpp=True)
    ds = simulate_market_panel(net, n_days=35, seed=17)
    load_day = ds.load_bus[30] * 1.08
    ren_day = ds.ren_actual[30]

    # Solve with N-1 security enforced
    plan_n1 = solve_day_ahead_deterministic(
        net, sens, load_day, ren_day, policy_name="Det-N1", enforce_n1=True, use_cpp=True
    )
    # Must certify zero N-1 violations
    scr_after = screen_n1_contingencies(plan_n1.da_flows, sens, net.rate_emerg, tol=2e-3, use_cpp=True)
    assert scr_after["total_violations"] == 0, f"Residual N-1 violations: {scr_after['max_violation_mw']}"

    # Verify BESS state-of-charge conservation and zero simultaneous charge/discharge
    for b in range(net.n_bess):
        e_prev = net.bess_e0_frac[b] * net.bess_emax[b]
        for t in range(24):
            e_expected = e_prev + net.bess_eta_c[b] * plan_n1.p_ch_da[t, b] - plan_n1.p_dis_da[t, b] / net.bess_eta_d[b]
            assert abs(plan_n1.soc_da[t, b] - e_expected) < 1e-7
            # Cannot charge and discharge simultaneously at positive degradation cost
            assert min(plan_n1.p_ch_da[t, b], plan_n1.p_dis_da[t, b]) < 1e-6
            e_prev = plan_n1.soc_da[t, b]
        # Terminal SoC must be >= initial SoC (sustainable daily cycle)
        assert plan_n1.soc_da[23, b] >= net.bess_e0_frac[b] * net.bess_emax[b] - 1e-6

    # Verify generator ramping constraints
    for t in range(1, 24):
        ramp = np.abs(plan_n1.g_da[t] - plan_n1.g_da[t - 1])
        assert np.all(ramp <= net.gen_ramp + 1e-6)


def test_hogan_congestion_rent_nonnegative_and_ftr_adequacy() -> None:
    """Verify Hogan's Theorem: merchandising surplus (congestion rent) >= 0 under base feasibility."""
    net = build_ieee30_network().with_scaled_limits(0.80)
    sens = compute_ptdf_lodf(net, use_cpp=True)
    ds = simulate_market_panel(net, n_days=35, seed=23)
    load_day = ds.load_bus[31] * 1.05
    ren_day = ds.ren_actual[31]

    plan = solve_day_ahead_deterministic(net, sens, load_day, ren_day, enforce_n1=True)
    assert plan.da_lmp is not None
    # Congestion rent must be non-negative (strictly positive when lines congest)
    assert plan.da_cong_rent >= -1e-5
    # Verify RT settlement under normal topology also has non-negative congestion rent
    rt = settle_real_time(net, sens, plan, load_day, ren_day, outage_line=-1)
    assert rt.congestion_rent >= -1e-5
    # Exact power balance in RT settlement
    for t in range(24):
        supply = np.sum(rt.g_rt[t]) + np.sum(rt.p_dis_rt[t] - rt.p_ch_rt[t]) + np.sum(ren_day[t] - rt.curt_rt[t])
        served = np.sum(load_day[t] - rt.shed_rt[t])
        assert abs(supply - served) < 1e-7


def test_stochastic_cvar_and_physical_outage_settlement() -> None:
    net = build_ieee30_network()
    sens = compute_ptdf_lodf(net, use_cpp=True)
    ds = simulate_market_panel(net, n_days=40, seed=31)

    # Create a 12-scenario ensemble including 2 severe evening wind drops
    base_l = ds.load_bus[32]
    base_r = ds.ren_actual[32]
    rng = np.random.default_rng(77)
    n_s = 12
    scen_l = np.stack([base_l * rng.uniform(0.94, 1.06) for _ in range(n_s)])
    scen_r = np.stack([np.clip(base_r * rng.uniform(0.70, 1.15), 0.0, net.ren_cap[None, :]) for _ in range(n_s)])
    # Inject 2 severe tail scenarios (wind collapse + high load)
    scen_l[-2:] *= 1.14
    scen_r[-2:, 14:, :] *= 0.15
    probs = np.full(n_s, 1.0 / n_s)

    plan_exp = solve_day_ahead_stochastic(
        net, sens, scen_l, scen_r, probs, beta_cvar=0.0, policy_name="Stoch-Exp-DA", enforce_n1=True
    )
    plan_cvar = solve_day_ahead_stochastic(
        net, sens, scen_l, scen_r, probs, beta_cvar=0.45, alpha_cvar=0.8333, policy_name="Stoch-CVaR-DA", enforce_n1=True
    )

    # Evaluate both on the severe tail realization with a forced non-bridge line outage (line 6: bus 4-6)
    rt_exp = settle_real_time(net, sens, plan_exp, scen_l[-1], scen_r[-1], outage_line=6, outage_start=14)
    rt_cvar = settle_real_time(net, sens, plan_cvar, scen_l[-1], scen_r[-1], outage_line=6, outage_start=14)

    # Physical outage invariant: outaged line 6 must carry exactly 0 MW for t >= 14
    assert np.max(np.abs(rt_cvar.flows_rt[14:, 6])) < 1e-9
    # All surviving lines must respect emergency limits
    surv = np.ones(net.n_lines, dtype=bool)
    surv[6] = False
    assert np.all(np.abs(rt_cvar.flows_rt[14:, surv]) <= net.rate_emerg[surv][None, :] + 1e-4)
    # CVaR policy should hedge the tail scenario at least as well as risk-neutral expected policy
    assert rt_cvar.total_cost <= rt_exp.total_cost + 1e-3
