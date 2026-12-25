"""Ablation studies (N-0 vs N-1, Copula vs Indep, BESS vs No-BESS) & stress sensitivity sweeps."""

from __future__ import annotations

import json
from pathlib import Path
import time
import numpy as np

from nodal_grid.forecasting import CausalSpatioTemporalForecaster
from nodal_grid.market import (
    settle_real_time,
    solve_day_ahead_deterministic,
    solve_day_ahead_stochastic,
)
from nodal_grid.networks import build_ieee30_network
from nodal_grid.physics import compute_ptdf_lodf
from nodal_grid.simulator import simulate_market_panel
from nodal_grid.stats import bootstrap_cvar_ci, bootstrap_mean_ci, paired_comparison


def run_ablations_and_stress(output_path: Path) -> dict:
    t0 = time.perf_counter()
    net = build_ieee30_network()
    sens = compute_ptdf_lodf(net, use_cpp=True)
    non_bridge_pool = np.array([0, 4, 6, 9, 17, 30], dtype=np.int32)
    non_bridge_pool = non_bridge_pool[~sens.is_bridge[non_bridge_pool]]

    # Shared paired evaluation panel: 4 seeds x 10 days = 40 matched days for crisp ablations
    seeds = [101, 202, 303, 404]
    eval_start = 90
    n_eval = 10

    # Pre-simulate paired datasets & forecasts
    stress_days = []
    normal_days = []
    for seed in seeds:
        ds_s = simulate_market_panel(
            net, n_days=eval_start + n_eval, seed=seed + 1000,
            stress_eval_start=eval_start, stress_mode=True, non_bridge_candidates=non_bridge_pool,
        )
        ds_n = simulate_market_panel(
            net, n_days=eval_start + n_eval, seed=seed,
            stress_eval_start=eval_start, stress_mode=False, non_bridge_candidates=non_bridge_pool,
        )
        fc_cop = CausalSpatioTemporalForecaster(net, n_scenarios=16, mode="copula")
        fc_ind = CausalSpatioTemporalForecaster(net, n_scenarios=16, mode="independent")
        for off in range(n_eval):
            d = eval_start + off
            stress_days.append((
                seed, d, ds_s.load_bus[d], ds_s.ren_actual[d],
                int(ds_s.rt_outage_line[d]), int(ds_s.rt_outage_start[d]),
                fc_cop.forecast_day(ds_s, d, seed=seed),
                fc_ind.forecast_day(ds_s, d, seed=seed),
            ))
            normal_days.append((
                seed, d, ds_n.load_bus[d], ds_n.ren_actual[d],
                int(ds_n.rt_outage_line[d]), int(ds_n.rt_outage_start[d]),
                fc_cop.forecast_day(ds_n, d, seed=seed),
            ))

    # --- ABLATION 1: N-0 vs N-1 Security Enforcement under Forced Peak Corridor Outages & FTR Adequacy ---
    # Force a major congested corridor outage on every one of the 40 paired peak days on tightened grid (0.85x)
    net_tight = net.with_scaled_limits(0.85)
    sens_tight = compute_ptdf_lodf(net_tight, use_cpp=True)
    n0_costs, n1_costs = [], []
    n0_sheds, n1_sheds = [], []
    n0_ftr, n1_ftr = [], []
    n0_inad, n1_inad = 0, 0

    for idx_i, (seed, d, real_l, real_r, _ol, _os, b_cop, _b_ind) in enumerate(stress_days):
        forced_line = int(non_bridge_pool[idx_i % len(non_bridge_pool)])
        forced_start = 15

        plan_n0 = solve_day_ahead_deterministic(
            net_tight, sens_tight, b_cop.point_load_bus, b_cop.point_ren,
            policy_name="DA-N0", enforce_n1=False, use_cpp=True,
        )
        plan_n1 = solve_day_ahead_deterministic(
            net_tight, sens_tight, b_cop.point_load_bus, b_cop.point_ren,
            policy_name="DA-N1", enforce_n1=True, use_cpp=True,
        )

        # Build each plan's simultaneously feasible DA FTR injection profile
        def _ftr_inj(pl):
            inj = -b_cop.point_load_bus.copy()
            for g in range(net_tight.n_gens):
                inj[:, net_tight.gen_bus[g]] += pl.g_da[:, g]
            for r in range(net_tight.n_ren):
                inj[:, net_tight.ren_bus[r]] += b_cop.point_ren[:, r]
            for b in range(net_tight.n_bess):
                inj[:, net_tight.bess_bus[b]] += pl.p_dis_da[:, b] - pl.p_ch_da[:, b]
            inj[:, net_tight.slack_bus] -= inj.sum(axis=1)
            return inj

        rt_n0 = settle_real_time(net_tight, sens_tight, plan_n0, real_l, real_r, forced_line, forced_start, _ftr_inj(plan_n0))
        rt_n1 = settle_real_time(net_tight, sens_tight, plan_n1, real_l, real_r, forced_line, forced_start, _ftr_inj(plan_n1))

        n0_costs.append(rt_n0.total_cost); n1_costs.append(rt_n1.total_cost)
        n0_sheds.append(rt_n0.shed_mwh); n1_sheds.append(rt_n1.shed_mwh)
        n0_ftr.append(rt_n0.ftr_adequacy_ratio); n1_ftr.append(rt_n1.ftr_adequacy_ratio)
        if rt_n0.ftr_adequacy_ratio < 0.999:
            n0_inad += 1
        if rt_n1.ftr_adequacy_ratio < 0.999:
            n1_inad += 1

    ablation_n1 = {
        "n_days": len(stress_days),
        "n0_cost": bootstrap_mean_ci(np.array(n0_costs), seed=42),
        "n1_cost": bootstrap_mean_ci(np.array(n1_costs), seed=42),
        "n0_shed_mwh": bootstrap_mean_ci(np.array(n0_sheds), seed=42),
        "n1_shed_mwh": bootstrap_mean_ci(np.array(n1_sheds), seed=42),
        "n0_ftr_ratio": bootstrap_mean_ci(np.array(n0_ftr), seed=42),
        "n1_ftr_ratio": bootstrap_mean_ci(np.array(n1_ftr), seed=42),
        "n0_ftr_inadequacy_rate": float(n0_inad / len(stress_days)),
        "n1_ftr_inadequacy_rate": float(n1_inad / len(stress_days)),
        "paired_n1_minus_n0_cost": paired_comparison(np.array(n1_costs), np.array(n0_costs), seed=42),
        "paired_n1_minus_n0_shed": paired_comparison(np.array(n1_sheds), np.array(n0_sheds), seed=42),
    }

    # --- ABLATION 2: Spatio-Temporal Copula vs Independent Marginals in Stoch-CVaR-DA ---
    cop_costs, ind_costs = [], []
    cop_sheds, ind_sheds = [], []
    for _seed, _d, real_l, real_r, ol, os_h, b_cop, b_ind in stress_days:
        pl_cop = solve_day_ahead_stochastic(
            net, sens, b_cop.scen_load_bus, b_cop.scen_ren, b_cop.scen_probs,
            beta_cvar=0.35, alpha_cvar=0.875, policy_name="CVaR-Copula", enforce_n1=True,
        )
        pl_ind = solve_day_ahead_stochastic(
            net, sens, b_ind.scen_load_bus, b_ind.scen_ren, b_ind.scen_probs,
            beta_cvar=0.35, alpha_cvar=0.875, policy_name="CVaR-Indep", enforce_n1=True,
        )
        rt_cop = settle_real_time(net, sens, pl_cop, real_l, real_r, ol, os_h)
        rt_ind = settle_real_time(net, sens, pl_ind, real_l, real_r, ol, os_h)
        cop_costs.append(rt_cop.total_cost); ind_costs.append(rt_ind.total_cost)
        cop_sheds.append(rt_cop.shed_mwh); ind_sheds.append(rt_ind.shed_mwh)

    ablation_copula = {
        "n_days": len(stress_days),
        "copula_cost": bootstrap_mean_ci(np.array(cop_costs), seed=42),
        "indep_cost": bootstrap_mean_ci(np.array(ind_costs), seed=42),
        "copula_cvar95_cost": bootstrap_cvar_ci(np.array(cop_costs), tail_alpha=0.95, seed=42),
        "indep_cvar95_cost": bootstrap_cvar_ci(np.array(ind_costs), tail_alpha=0.95, seed=42),
        "copula_shed_mwh": bootstrap_mean_ci(np.array(cop_sheds), seed=42),
        "indep_shed_mwh": bootstrap_mean_ci(np.array(ind_sheds), seed=42),
        "paired_copula_minus_indep_cost": paired_comparison(np.array(cop_costs), np.array(ind_costs), seed=42),
        "paired_copula_minus_indep_shed": paired_comparison(np.array(cop_sheds), np.array(ind_sheds), seed=42),
    }

    # --- ABLATION 3: Utility-Scale BESS vs No-BESS Grid ---
    net_nobess = net.without_bess()
    bess_res = {}
    for reg_lbl, day_list in (("normal", normal_days), ("stress", stress_days)):
        w_cost, wo_cost = [], []
        w_shed, wo_shed = [], []
        w_curt, wo_curt = [], []
        w_lmp_pk, wo_lmp_pk = [], []
        w_arb = []
        for item in day_list:
            real_l, real_r, ol, os_h, b_cop = item[2], item[3], item[4], item[5], item[6]
            pl_w = solve_day_ahead_stochastic(
                net, sens, b_cop.scen_load_bus, b_cop.scen_ren, b_cop.scen_probs,
                beta_cvar=0.35, alpha_cvar=0.875, policy_name="With-BESS", enforce_n1=True,
            )
            pl_wo = solve_day_ahead_stochastic(
                net_nobess, sens, b_cop.scen_load_bus, b_cop.scen_ren, b_cop.scen_probs,
                beta_cvar=0.35, alpha_cvar=0.875, policy_name="No-BESS", enforce_n1=True,
            )
            rt_w = settle_real_time(net, sens, pl_w, real_l, real_r, ol, os_h)
            rt_wo = settle_real_time(net_nobess, sens, pl_wo, real_l, real_r, ol, os_h)
            w_cost.append(rt_w.total_cost); wo_cost.append(rt_wo.total_cost)
            w_shed.append(rt_w.shed_mwh); wo_shed.append(rt_wo.shed_mwh)
            w_curt.append(rt_w.curt_mwh); wo_curt.append(rt_wo.curt_mwh)
            w_lmp_pk.append(rt_w.lmp_peak); wo_lmp_pk.append(rt_wo.lmp_peak)
            w_arb.append(rt_w.bess_arb_profit)

        bess_res[reg_lbl] = {
            "n_days": len(day_list),
            "with_bess_cost": bootstrap_mean_ci(np.array(w_cost), seed=42),
            "no_bess_cost": bootstrap_mean_ci(np.array(wo_cost), seed=42),
            "with_bess_shed_mwh": bootstrap_mean_ci(np.array(w_shed), seed=42),
            "no_bess_shed_mwh": bootstrap_mean_ci(np.array(wo_shed), seed=42),
            "with_bess_curt_mwh": bootstrap_mean_ci(np.array(w_curt), seed=42),
            "no_bess_curt_mwh": bootstrap_mean_ci(np.array(wo_curt), seed=42),
            "with_bess_lmp_peak": bootstrap_mean_ci(np.array(w_lmp_pk), seed=42),
            "no_bess_lmp_peak": bootstrap_mean_ci(np.array(wo_lmp_pk), seed=42),
            "bess_arb_profit": bootstrap_mean_ci(np.array(w_arb), seed=42),
            "paired_with_minus_no_cost": paired_comparison(np.array(w_cost), np.array(wo_cost), seed=42),
        }

    # --- SENSITIVITY 1: CVaR Risk-Aversion Frontier (beta in {0.0, 0.15, 0.35, 0.60, 0.85}) ---
    betas = [0.0, 0.15, 0.35, 0.60, 0.85]
    cvar_frontier = []
    for beta in betas:
        norm_c, str_c, str_sh = [], [], []
        for item in normal_days[:24]:
            real_l, real_r, ol, os_h, b_cop = item[2], item[3], item[4], item[5], item[6]
            pl = solve_day_ahead_stochastic(
                net, sens, b_cop.scen_load_bus, b_cop.scen_ren, b_cop.scen_probs,
                beta_cvar=beta, alpha_cvar=0.875, policy_name=f"CVaR-{beta:.2f}", enforce_n1=True,
            )
            rt = settle_real_time(net, sens, pl, real_l, real_r, ol, os_h)
            norm_c.append(rt.total_cost)
        for item in stress_days[:24]:
            real_l, real_r, ol, os_h, b_cop = item[2], item[3], item[4], item[5], item[6]
            pl = solve_day_ahead_stochastic(
                net, sens, b_cop.scen_load_bus, b_cop.scen_ren, b_cop.scen_probs,
                beta_cvar=beta, alpha_cvar=0.875, policy_name=f"CVaR-{beta:.2f}", enforce_n1=True,
            )
            rt = settle_real_time(net, sens, pl, real_l, real_r, ol, os_h)
            str_c.append(rt.total_cost)
            str_sh.append(rt.shed_mwh)

        cvar_frontier.append({
            "beta": beta,
            "normal_mean_cost": bootstrap_mean_ci(np.array(norm_c), seed=42),
            "stress_mean_cost": bootstrap_mean_ci(np.array(str_c), seed=42),
            "stress_cvar95_cost": bootstrap_cvar_ci(np.array(str_c), tail_alpha=0.95, seed=42),
            "stress_shed_mwh": bootstrap_mean_ci(np.array(str_sh), seed=42),
        })

    # --- SENSITIVITY 2: Transmission Thermal Bottleneck Sweep (0.75, 0.85, 1.00, 1.15) ---
    bottleneck_rows = []
    for scale in (0.75, 0.85, 1.00, 1.15):
        net_s = net.with_scaled_limits(scale)
        sens_s = compute_ptdf_lodf(net_s, use_cpp=True)
        costs_s, cong_s, lmp_std_s, curt_s, arb_s, shed_s = [], [], [], [], [], []
        for item in normal_days[:24]:
            real_l, real_r, ol, os_h, b_cop = item[2], item[3], item[4], item[5], item[6]
            pl = solve_day_ahead_stochastic(
                net_s, sens_s, b_cop.scen_load_bus, b_cop.scen_ren, b_cop.scen_probs,
                beta_cvar=0.35, alpha_cvar=0.875, policy_name=f"Lim-{scale:.2f}", enforce_n1=True,
            )
            rt = settle_real_time(net_s, sens_s, pl, real_l, real_r, ol, os_h)
            costs_s.append(rt.total_cost)
            cong_s.append(rt.congestion_rent)
            lmp_std_s.append(rt.lmp_spatial_std)
            curt_s.append(rt.curt_mwh)
            arb_s.append(rt.bess_arb_profit)
            shed_s.append(rt.shed_mwh)

        bottleneck_rows.append({
            "limit_scale": scale,
            "total_cost": bootstrap_mean_ci(np.array(costs_s), seed=42),
            "congestion_rent": bootstrap_mean_ci(np.array(cong_s), seed=42),
            "lmp_spatial_std": bootstrap_mean_ci(np.array(lmp_std_s), seed=42),
            "curt_mwh": bootstrap_mean_ci(np.array(curt_s), seed=42),
            "bess_arb_profit": bootstrap_mean_ci(np.array(arb_s), seed=42),
            "shed_mwh": bootstrap_mean_ci(np.array(shed_s), seed=42),
        })

    payload = {
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "ablation_n0_vs_n1": ablation_n1,
        "ablation_copula_vs_indep": ablation_copula,
        "ablation_bess_vs_nobess": bess_res,
        "sensitivity_cvar_frontier": cvar_frontier,
        "sensitivity_thermal_bottleneck": bottleneck_rows,
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return payload


if __name__ == "__main__":
    out = run_ablations_and_stress(Path("reports/ablations_stress.json"))
    print(f"Completed ablations & stress sweeps in {out['elapsed_sec']}s")
    a1 = out["ablation_n0_vs_n1"]
    print(f"  N-0 vs N-1 (Outage Stress): Cost N0=${a1['n0_cost']['mean']:,.1f} vs N1=${a1['n1_cost']['mean']:,.1f} | Shed N0={a1['n0_shed_mwh']['mean']:.2f} vs N1={a1['n1_shed_mwh']['mean']:.2f} MWh | FTR Inad: N0={a1['n0_ftr_inadequacy_rate']*100:.1f}% vs N1={a1['n1_ftr_inadequacy_rate']*100:.1f}%")
    a2 = out["ablation_copula_vs_indep"]
    print(f"  Copula vs Indep (Stress): Cost Cop=${a2['copula_cost']['mean']:,.1f} vs Ind=${a2['indep_cost']['mean']:,.1f} | CVaR95 Cop=${a2['copula_cvar95_cost']['cvar']:,.1f} vs Ind=${a2['indep_cvar95_cost']['cvar']:,.1f}")
    a3 = out["ablation_bess_vs_nobess"]["stress"]
    print(f"  BESS vs No-BESS (Stress): Cost With=${a3['with_bess_cost']['mean']:,.1f} vs No=${a3['no_bess_cost']['mean']:,.1f} | Shed With={a3['with_bess_shed_mwh']['mean']:.2f} vs No={a3['no_bess_shed_mwh']['mean']:.2f} MWh")
