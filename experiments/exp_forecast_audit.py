"""Walk-forward anti-leakage probabilistic forecasting audit: Copula vs Independent ablation."""

from __future__ import annotations

import json
from pathlib import Path
import numpy as np

from nodal_grid.forecasting import CausalSpatioTemporalForecaster, evaluate_forecast_bundle
from nodal_grid.networks import build_ieee30_network
from nodal_grid.simulator import simulate_market_panel
from nodal_grid.stats import bootstrap_mean_ci, paired_comparison


def run_forecast_audit(output_path: Path) -> dict:
    net = build_ieee30_network()
    seeds = [101, 202, 303, 404, 505]
    n_days_total = 120
    eval_start = 90  # 30 out-of-sample days per seed -> 150 matched days per regime

    results: dict[str, dict] = {}
    for regime, stress_mode in (("normal", False), ("stress", True)):
        metrics_by_mode: dict[str, list[dict[str, float]]] = {"copula": [], "independent": []}

        for seed in seeds:
            ds = simulate_market_panel(
                net,
                n_days=n_days_total,
                seed=seed + (1000 if stress_mode else 0),
                stress_eval_start=eval_start,
                stress_mode=stress_mode,
            )
            fc_cop = CausalSpatioTemporalForecaster(net, n_scenarios=24, mode="copula")
            fc_ind = CausalSpatioTemporalForecaster(net, n_scenarios=24, mode="independent")

            for d in range(eval_start, n_days_total):
                b_cop = fc_cop.forecast_day(ds, day_idx=d, seed=seed)
                b_ind = fc_ind.forecast_day(ds, day_idx=d, seed=seed)
                metrics_by_mode["copula"].append(evaluate_forecast_bundle(b_cop, ds))
                metrics_by_mode["independent"].append(evaluate_forecast_bundle(b_ind, ds))

        summary: dict[str, dict] = {}
        keys = [
            "rmse_nl_mw",
            "mae_nl_mw",
            "crps_nl_mw",
            "winkler90_nl_mw",
            "coverage90_nl",
            "crps_ramp3h_mw",
            "winkler90_ramp3h_mw",
            "coverage90_ramp3h",
            "energy_score_24h",
            "conformal_scale",
        ]
        for mode in ("copula", "independent"):
            summary[mode] = {}
            for k in keys:
                vals = np.array([m[k] for m in metrics_by_mode[mode]], dtype=np.float64)
                summary[mode][k] = bootstrap_mean_ci(vals, n_boot=3000, seed=42)

        paired = {}
        for k in ("crps_nl_mw", "winkler90_nl_mw", "crps_ramp3h_mw", "winkler90_ramp3h_mw", "energy_score_24h"):
            a = np.array([m[k] for m in metrics_by_mode["copula"]], dtype=np.float64)
            b = np.array([m[k] for m in metrics_by_mode["independent"]], dtype=np.float64)
            paired[k] = paired_comparison(a, b, n_boot=3000, seed=42)

        results[regime] = {
            "n_seeds": len(seeds),
            "n_eval_days": len(metrics_by_mode["copula"]),
            "summary": summary,
            "paired_copula_minus_independent": paired,
        }

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    return results


if __name__ == "__main__":
    out = run_forecast_audit(Path("reports/forecast_audit.json"))
    for reg, data in out.items():
        cop = data["summary"]["copula"]
        ind = data["summary"]["independent"]
        pr = data["paired_copula_minus_independent"]
        print(f"Regime={reg} (N={data['n_eval_days']} days):")
        print(f"  CRPS Net-Load : Copula={cop['crps_nl_mw']['mean']:.2f} vs Indep={ind['crps_nl_mw']['mean']:.2f} MW")
        print(f"  CRPS 3h-Ramp  : Copula={cop['crps_ramp3h_mw']['mean']:.2f} vs Indep={ind['crps_ramp3h_mw']['mean']:.2f} MW (p={pr['crps_ramp3h_mw']['wilcoxon_p']:.3e})")
        print(f"  24h EnergyScr : Copula={cop['energy_score_24h']['mean']:.2f} vs Indep={ind['energy_score_24h']['mean']:.2f} MW (p={pr['energy_score_24h']['wilcoxon_p']:.3e})")
        print(f"  90% Cov (NL)  : Copula={cop['coverage90_nl']['mean']*100:.1f}% | 3h-Ramp Cov: Copula={cop['coverage90_ramp3h']['mean']*100:.1f}% vs Indep={ind['coverage90_ramp3h']['mean']*100:.1f}%")
