"""Main multi-seed two-settlement rolling electricity market benchmark (Normal & Stress regimes)."""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
import json
import os
from pathlib import Path
import time
import numpy as np
import pandas as pd

from nodal_grid.forecasting import CausalSpatioTemporalForecaster
from nodal_grid.market import (
    settle_real_time,
    solve_day_ahead_deterministic,
    solve_day_ahead_stochastic,
)
from nodal_grid.networks import build_ieee30_network
from nodal_grid.physics import compute_ptdf_lodf
from nodal_grid.simulator import simulate_market_panel
from nodal_grid.stats import (
    bootstrap_cvar_ci,
    bootstrap_mean_ci,
    holm_bonferroni,
    paired_comparison,
)


def _run_seed_regime(args: tuple[str, bool, int, int, int]) -> tuple[list[dict], dict | None]:
    """Worker for one (regime, seed) pair — completely deterministic and isolated."""
    regime_name, is_stress, n_eval_days, eval_start, seed = args
    os.environ["OPENBLAS_NUM_THREADS"] = "1"

    net = build_ieee30_network()
    sens = compute_ptdf_lodf(net, use_cpp=True)
    non_bridge_pool = np.array([0, 4, 6, 9, 17, 30], dtype=np.int32)
    non_bridge_pool = non_bridge_pool[~sens.is_bridge[non_bridge_pool]]

    ds = simulate_market_panel(
        net,
        n_days=eval_start + n_eval_days,
        seed=seed + (1000 if is_stress else 0),
        stress_eval_start=eval_start,
        stress_mode=is_stress,
        non_bridge_candidates=non_bridge_pool,
    )
    fc = CausalSpatioTemporalForecaster(net, n_scenarios=16, mode="copula")

    rows: list[dict] = []
    best_replay: dict | None = None

    for d_offset in range(n_eval_days):
        day_idx = eval_start + d_offset
        bundle = fc.forecast_day(ds, day_idx=day_idx, seed=seed)
        real_l = ds.load_bus[day_idx]
        real_r = ds.ren_actual[day_idx]
        out_line = int(ds.rt_outage_line[day_idx])
        out_start = int(ds.rt_outage_start[day_idx])

        plan_det = solve_day_ahead_deterministic(
            net, sens, bundle.point_load_bus, bundle.point_ren,
            policy_name="Det-DA", enforce_n1=True, use_cpp=True,
        )
        da_ftr_inj = -bundle.point_load_bus.copy()
        for g in range(net.n_gens):
            da_ftr_inj[:, net.gen_bus[g]] += plan_det.g_da[:, g]
        for r in range(net.n_ren):
            da_ftr_inj[:, net.ren_bus[r]] += bundle.point_ren[:, r]
        for b in range(net.n_bess):
            da_ftr_inj[:, net.bess_bus[b]] += plan_det.p_dis_da[:, b] - plan_det.p_ch_da[:, b]
        da_ftr_inj[:, net.slack_bus] -= da_ftr_inj.sum(axis=1)

        plan_res = solve_day_ahead_deterministic(
            net, sens, bundle.point_load_bus, bundle.point_ren,
            policy_name="Reserve-DA", enforce_n1=True,
            reserve_req=2.0 * bundle.net_load_std, use_cpp=True,
        )
        plan_exp = solve_day_ahead_stochastic(
            net, sens, bundle.scen_load_bus, bundle.scen_ren, bundle.scen_probs,
            beta_cvar=0.0, policy_name="Stoch-Exp-DA", enforce_n1=True, use_cpp=True,
        )
        plan_cvar = solve_day_ahead_stochastic(
            net, sens, bundle.scen_load_bus, bundle.scen_ren, bundle.scen_probs,
            beta_cvar=0.35, alpha_cvar=0.875, policy_name="Stoch-CVaR-DA",
            enforce_n1=True, use_cpp=True,
        )
        plan_perf = solve_day_ahead_deterministic(
            net, sens, real_l, real_r,
            policy_name="Perfect-Info", enforce_n1=True, use_cpp=True,
        )

        rt_by_pol = {}
        for pl in (plan_det, plan_res, plan_exp, plan_cvar, plan_perf):
            rt = settle_real_time(
                net, sens, pl, real_l, real_r,
                outage_line=out_line, outage_start=out_start,
                da_ftr_inj=da_ftr_inj,
            )
            rt_by_pol[pl.policy] = rt
            rows.append({
                "regime": regime_name,
                "seed": seed,
                "day_idx": day_idx,
                "outage_line": out_line,
                "outage_start": out_start if out_line >= 0 else -1,
                "policy": pl.policy,
                "total_cost": rt.total_cost,
                "da_cost": rt.da_cost,
                "rt_bal_cost": rt.rt_bal_cost,
                "shed_cost": rt.shed_cost,
                "curt_cost": rt.curt_cost,
                "shed_mwh": rt.shed_mwh,
                "curt_mwh": rt.curt_mwh,
                "bess_arb_profit": rt.bess_arb_profit,
                "bess_throughput_mwh": rt.bess_throughput_mwh,
                "congestion_rent": rt.congestion_rent,
                "ftr_obligation": rt.ftr_obligation,
                "ftr_adequacy_ratio": rt.ftr_adequacy_ratio,
                "lmp_mean": rt.lmp_mean,
                "lmp_peak": rt.lmp_peak,
                "lmp_spatial_std": rt.lmp_spatial_std,
                "max_line_util": rt.max_line_util,
                "n1_cuts_added": pl.n1_cuts_added,
            })

        if seed == 101:
            score = (1000.0 if out_line >= 0 else 0.0) + float(rt_by_pol["Det-DA"].shed_mwh) + 0.01 * float(rt_by_pol["Det-DA"].congestion_rent)
            if best_replay is None or score > best_replay["_score"]:
                best_replay = {
                    "_score": score,
                    "regime": regime_name,
                    "seed": seed,
                    "day_idx": day_idx,
                    "outage_line": out_line,
                    "outage_start": out_start if out_line >= 0 else -1,
                    "load_total_24h": [round(float(x), 2) for x in real_l.sum(axis=1)],
                    "wind_avail_24h": [
                        round(float(np.sum(real_r[h, [i for i, t in enumerate(net.ren_type) if t == "wind"]])), 2)
                        for h in range(24)
                    ],
                    "solar_avail_24h": [
                        round(float(np.sum(real_r[h, [i for i, t in enumerate(net.ren_type) if t == "solar"]])), 2)
                        for h in range(24)
                    ],
                    "policies": {
                        pol: {
                            "total_cost": round(float(rt_by_pol[pol].total_cost), 2),
                            "shed_mwh": round(float(rt_by_pol[pol].shed_mwh), 2),
                            "curt_mwh": round(float(rt_by_pol[pol].curt_mwh), 2),
                            "bess_arb_profit": round(float(rt_by_pol[pol].bess_arb_profit), 2),
                            "congestion_rent": round(float(rt_by_pol[pol].congestion_rent), 2),
                            "thermal_24h": [round(float(x), 2) for x in rt_by_pol[pol].g_rt.sum(axis=1)],
                            "bess_net_24h": [
                                round(float(x), 2)
                                for x in (rt_by_pol[pol].p_dis_rt.sum(axis=1) - rt_by_pol[pol].p_ch_rt.sum(axis=1))
                            ],
                            "bess_soc_total_24h": [round(float(x), 2) for x in rt_by_pol[pol].soc_rt.sum(axis=1)],
                            "shed_24h": [round(float(x), 2) for x in rt_by_pol[pol].shed_rt.sum(axis=1)],
                            "curt_24h": [round(float(x), 2) for x in rt_by_pol[pol].curt_rt.sum(axis=1)],
                            "lmp_mean_24h": [round(float(x), 2) for x in rt_by_pol[pol].lmp_rt.mean(axis=1)],
                            "lmp_bus_peak_hour": [round(float(x), 2) for x in rt_by_pol[pol].lmp_rt[18]],
                            "lmp_bus_mean": [round(float(x), 2) for x in rt_by_pol[pol].lmp_rt.mean(axis=0)],
                            "line_util_peak_hour": [
                                round(float(abs(rt_by_pol[pol].flows_rt[18, ell]) / net.rate_normal[ell]), 3)
                                for ell in range(net.n_lines)
                            ],
                        }
                        for pol in ("Det-DA", "Reserve-DA", "Stoch-Exp-DA", "Stoch-CVaR-DA")
                    },
                }

    return rows, best_replay


def run_market_study(
    episodes_csv_path: Path,
    summary_json_path: Path,
    replay_json_path: Path,
) -> dict:
    t_start = time.perf_counter()
    net = build_ieee30_network()
    seeds = [101, 202, 303, 404, 505]
    eval_start = 90
    tasks = []
    for regime_name, is_stress, n_eval_days in (("normal", False, 24), ("stress", True, 16)):
        for seed in seeds:
            tasks.append((regime_name, is_stress, n_eval_days, eval_start, seed))

    n_workers = min(5, max(1, (os.cpu_count() or 4) - 1))
    all_rows: list[dict] = []
    replay_cases: dict[str, dict] = {}

    with ProcessPoolExecutor(max_workers=n_workers) as ex:
        for chunk_rows, rep in ex.map(_run_seed_regime, tasks):
            all_rows.extend(chunk_rows)
            if rep is not None:
                reg = rep["regime"]
                rep.pop("_score", None)
                replay_cases[reg] = rep

    policies = ["Det-DA", "Reserve-DA", "Stoch-Exp-DA", "Stoch-CVaR-DA", "Perfect-Info"]
    df = pd.DataFrame(all_rows).sort_values(["regime", "seed", "day_idx", "policy"]).reset_index(drop=True)
    episodes_csv_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(episodes_csv_path, index=False)

    summary: dict = {"elapsed_sec": round(time.perf_counter() - t_start, 2), "n_scenarios": 16, "cvar_alpha": 0.875, "cvar_beta": 0.35, "regimes": {}}
    for regime_name in ("normal", "stress"):
        sub = df[df["regime"] == regime_name]
        pol_stats = {}
        for pol in policies:
            ps = sub[sub["policy"] == pol].sort_values(["seed", "day_idx"])
            pol_stats[pol] = {
                "n_days": int(len(ps)),
                "total_cost": bootstrap_mean_ci(ps["total_cost"].to_numpy(), seed=42),
                "cvar95_total_cost": bootstrap_cvar_ci(ps["total_cost"].to_numpy(), tail_alpha=0.95, seed=42),
                "shed_mwh": bootstrap_mean_ci(ps["shed_mwh"].to_numpy(), seed=42),
                "shed_event_rate": float(np.mean(ps["shed_mwh"].to_numpy() > 1e-3)),
                "curt_mwh": bootstrap_mean_ci(ps["curt_mwh"].to_numpy(), seed=42),
                "bess_arb_profit": bootstrap_mean_ci(ps["bess_arb_profit"].to_numpy(), seed=42),
                "congestion_rent": bootstrap_mean_ci(ps["congestion_rent"].to_numpy(), seed=42),
                "lmp_mean": bootstrap_mean_ci(ps["lmp_mean"].to_numpy(), seed=42),
                "lmp_peak": bootstrap_mean_ci(ps["lmp_peak"].to_numpy(), seed=42),
                "lmp_spatial_std": bootstrap_mean_ci(ps["lmp_spatial_std"].to_numpy(), seed=42),
            }

        def _arr(pol: str, col: str) -> np.ndarray:
            return sub[sub["policy"] == pol].sort_values(["seed", "day_idx"])[col].to_numpy()

        pair_specs = [
            ("Stoch-CVaR-DA_vs_Det-DA", "Stoch-CVaR-DA", "Det-DA"),
            ("Stoch-CVaR-DA_vs_Reserve-DA", "Stoch-CVaR-DA", "Reserve-DA"),
            ("Stoch-Exp-DA_vs_Det-DA", "Stoch-Exp-DA", "Det-DA"),
            ("Stoch-CVaR-DA_vs_Stoch-Exp-DA", "Stoch-CVaR-DA", "Stoch-Exp-DA"),
            ("Reserve-DA_vs_Det-DA", "Reserve-DA", "Det-DA"),
        ]
        paired_cost = {}
        paired_shed = {}
        raw_p_cost = []
        raw_p_shed = []
        for name, a_pol, b_pol in pair_specs:
            pc = paired_comparison(_arr(a_pol, "total_cost"), _arr(b_pol, "total_cost"), seed=42)
            ps_res = paired_comparison(_arr(a_pol, "shed_mwh"), _arr(b_pol, "shed_mwh"), seed=42)
            paired_cost[name] = pc
            paired_shed[name] = ps_res
            raw_p_cost.append(pc["wilcoxon_p"])
            raw_p_shed.append(ps_res["wilcoxon_p"])

        adj_p_cost = holm_bonferroni(raw_p_cost)
        adj_p_shed = holm_bonferroni(raw_p_shed)
        for idx_p, (name, _, _) in enumerate(pair_specs):
            paired_cost[name]["holm_p"] = adj_p_cost[idx_p]
            paired_shed[name]["holm_p"] = adj_p_shed[idx_p]

        vss_exp = pol_stats["Det-DA"]["total_cost"]["mean"] - pol_stats["Stoch-Exp-DA"]["total_cost"]["mean"]
        vss_cvar = pol_stats["Det-DA"]["total_cost"]["mean"] - pol_stats["Stoch-CVaR-DA"]["total_cost"]["mean"]
        evpi = pol_stats["Stoch-Exp-DA"]["total_cost"]["mean"] - pol_stats["Perfect-Info"]["total_cost"]["mean"]

        summary["regimes"][regime_name] = {
            "policies": pol_stats,
            "paired_total_cost": paired_cost,
            "paired_shed_mwh": paired_shed,
            "vss_exp_usd_per_day": float(vss_exp),
            "vss_cvar_usd_per_day": float(vss_cvar),
            "evpi_usd_per_day": float(evpi),
        }

    summary_json_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    replay_payload = {
        "network": {
            "name": net.name,
            "n_buses": net.n_buses,
            "n_lines": net.n_lines,
            "bus_xy": [[round(float(x), 3), round(float(y), 3)] for x, y in net.bus_xy],
            "from_bus": [int(x) for x in net.from_bus],
            "to_bus": [int(x) for x in net.to_bus],
            "gen_bus": [int(x) for x in net.gen_bus],
            "ren_bus": [int(x) for x in net.ren_bus],
            "ren_type": list(net.ren_type),
            "bess_bus": [int(x) for x in net.bess_bus],
        },
        "replays": replay_cases,
    }
    replay_json_path.write_text(json.dumps(replay_payload, indent=2), encoding="utf-8")
    return summary


if __name__ == "__main__":
    out = run_market_study(
        Path("reports/market_episodes.csv"),
        Path("reports/market_summary.json"),
        Path("reports/dashboard_replay.json"),
    )
    print(f"Completed main market study in {out['elapsed_sec']}s")
    for reg, data in out["regimes"].items():
        print(f"\n=== REGIME: {reg.upper()} ===")
        for pol, st in data["policies"].items():
            print(
                f"  {pol:14s} | Cost=${st['total_cost']['mean']:9,.1f} "
                f"CVaR95=${st['cvar95_total_cost']['cvar']:10,.1f} | "
                f"Shed={st['shed_mwh']['mean']:5.2f} MWh ({st['shed_event_rate']*100:4.1f}%) | "
                f"PeakLMP=${st['lmp_peak']['mean']:6.1f}"
            )
        print(f"  VSS (Stoch-CVaR) = ${data['vss_cvar_usd_per_day']:,.1f}/day | EVPI = ${data['evpi_usd_per_day']:,.1f}/day")
