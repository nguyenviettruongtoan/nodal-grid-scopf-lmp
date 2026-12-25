"""Master reproducible runner for all experiments and visual artifacts."""

from __future__ import annotations

from pathlib import Path
import time

from experiments.exp_ablations_stress import run_ablations_and_stress
from experiments.exp_cpp_benchmark import run_cpp_benchmarks
from experiments.exp_forecast_audit import run_forecast_audit
from experiments.exp_market_study import run_market_study
from experiments.render_artifacts import render_all_artifacts


def main() -> None:
    t0 = time.perf_counter()
    reports = Path("reports")
    reports.mkdir(parents=True, exist_ok=True)

    print("[1/5] Running C++17 vs Python scaling & ADMM parity benchmarks...")
    run_cpp_benchmarks(reports / "cpp_benchmark.json")

    print("[2/5] Running anti-leakage walk-forward probabilistic forecast audit...")
    run_forecast_audit(reports / "forecast_audit.json")

    print("[3/5] Running multi-seed two-settlement rolling market study (Normal & Stress)...")
    run_market_study(
        reports / "market_episodes.csv",
        reports / "market_summary.json",
        reports / "dashboard_replay.json",
    )

    print("[4/5] Running ablation studies & stress sensitivity sweeps...")
    run_ablations_and_stress(reports / "ablations_stress.json")

    print("[5/5] Rendering publication PNG figures & interactive Plotly dashboard...")
    render_all_artifacts(reports, Path("dashboard/index.html"))

    print(f"All experiments and artifacts completed in {time.perf_counter() - t0:.1f}s.")


if __name__ == "__main__":
    main()
