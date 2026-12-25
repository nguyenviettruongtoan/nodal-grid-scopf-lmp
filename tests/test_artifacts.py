"""Validation tests for generated experimental reports, figures, and interactive dashboard."""

from __future__ import annotations

import json
from pathlib import Path
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]


def test_report_json_and_csv_artifacts_exist_and_valid() -> None:
    reports = ROOT / "reports"
    for fname in (
        "cpp_benchmark.json",
        "forecast_audit.json",
        "market_summary.json",
        "ablations_stress.json",
        "dashboard_replay.json",
    ):
        p = reports / fname
        assert p.exists(), f"Missing report artifact: {p}"
        data = json.loads(p.read_text(encoding="utf-8"))
        assert isinstance(data, dict) and len(data) > 0

    csv_path = reports / "market_episodes.csv"
    assert csv_path.exists()
    df = pd.read_csv(csv_path)
    # 5 seeds x (24 normal + 16 stress) = 200 days x 5 policies = 1000 rows
    assert len(df) == 1000
    assert set(df["policy"].unique()) == {
        "Det-DA", "Reserve-DA", "Stoch-Exp-DA", "Stoch-CVaR-DA", "Perfect-Info"
    }
    assert set(df["regime"].unique()) == {"normal", "stress"}
    assert df["total_cost"].isna().sum() == 0
    assert (df["congestion_rent"] >= -1e-4).all()


def test_publication_figures_and_dashboard_size() -> None:
    fig_dir = ROOT / "reports" / "figures"
    expected_figs = [
        "fig1_market_comparison.png",
        "fig2_lmp_congestion_bess.png",
        "fig3_ablation_frontier.png",
        "fig4_cpp_scaling_parity.png",
    ]
    for f in expected_figs:
        p = fig_dir / f
        assert p.exists(), f"Missing figure: {p}"
        assert p.stat().st_size > 20_000, f"Figure suspiciously small: {p}"

    dash = ROOT / "dashboard" / "index.html"
    assert dash.exists()
    sz = dash.stat().st_size
    assert 10_000 < sz < 300_000, f"Dashboard size out of bounds (<300KB): {sz} bytes"
    html = dash.read_text(encoding="utf-8")
    assert "cdn.plot.ly/plotly" in html
    assert "nodal-grid-scopf-lmp" in html
