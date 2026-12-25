"""Render publication-quality PNG figures and compact (<300KB) interactive Plotly dashboard."""

from __future__ import annotations

import json
from pathlib import Path
import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize
from matplotlib.cm import ScalarMappable


PALETTE = {
    "Det-DA": "#D55E00",
    "Reserve-DA": "#E69F00",
    "Stoch-Exp-DA": "#0072B2",
    "Stoch-CVaR-DA": "#009E73",
    "Perfect-Info": "#555555",
}


def _style_ax(ax) -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(axis="y", linestyle="--", alpha=0.35, linewidth=0.7)
    ax.set_axisbelow(True)


def _plot_fig1_market_comparison(summary: dict, out_path: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(12.2, 4.8), dpi=220)
    policies = ["Det-DA", "Reserve-DA", "Stoch-Exp-DA", "Stoch-CVaR-DA", "Perfect-Info"]
    short_labels = ["Det-DA", "Reserve\n(2σ)", "Stoch-Exp\n(β=0)", "Stoch-CVaR\n(β=0.35)", "Perfect\nOracle"]
    x = np.arange(len(policies))

    # Panel A: Mean Daily System Cost across Normal & Stress regimes
    ax = axes[0]
    w = 0.36
    for idx_r, (reg, hatch, offset, alpha) in enumerate(
        [("normal", "", -w / 2, 0.90), ("stress", "//", +w / 2, 0.72)]
    ):
        means = [summary["regimes"][reg]["policies"][p]["total_cost"]["mean"] / 1000.0 for p in policies]
        lo = [
            (summary["regimes"][reg]["policies"][p]["total_cost"]["mean"]
             - summary["regimes"][reg]["policies"][p]["total_cost"]["ci_lo"]) / 1000.0
            for p in policies
        ]
        hi = [
            (summary["regimes"][reg]["policies"][p]["total_cost"]["ci_hi"]
             - summary["regimes"][reg]["policies"][p]["total_cost"]["mean"]) / 1000.0
            for p in policies
        ]
        colors = [PALETTE[p] for p in policies]
        bars = ax.bar(
            x + offset, means, width=w, color=colors, alpha=alpha,
            edgecolor="#222222", linewidth=0.6, hatch=hatch,
            label="Normal Regime (120 days)" if reg == "normal" else "Stress Regime (80 days)",
        )
        ax.errorbar(
            x + offset, means, yerr=[lo, hi], fmt="none", ecolor="#111111",
            elinewidth=1.1, capsize=3,
        )
        for b, m in zip(bars, means):
            ax.text(
                b.get_x() + b.get_width() / 2.0, m + max(hi) * 0.10 + 4.0,
                f"${m:.0f}k", ha="center", va="bottom", fontsize=7.5, fontweight="bold",
            )

    ax.set_xticks(x)
    ax.set_xticklabels(short_labels, fontsize=8.5)
    ax.set_ylabel("Mean Daily System Cost ($ thousands / day)", fontsize=9.5)
    ax.set_title("A. Expected Two-Settlement Cost (95% Bootstrap CI)", fontsize=10.5, fontweight="bold")
    ax.set_ylim(0, max(means) * 1.24)
    ax.legend(frameon=False, fontsize=8.4, loc="upper center", ncol=2)
    _style_ax(ax)

    # Panel B: Stress Regime Tail Risk (CVaR_95 Cost) & Peak Nodal LMP
    ax2 = axes[1]
    pol_b = ["Det-DA", "Reserve-DA", "Stoch-Exp-DA", "Stoch-CVaR-DA"]
    lbl_b = ["Det-DA", "Reserve-DA", "Stoch-Exp", "Stoch-CVaR"]
    xb = np.arange(len(pol_b))
    st = summary["regimes"]["stress"]["policies"]
    cvars = [st[p]["cvar95_total_cost"]["cvar"] / 1000.0 for p in pol_b]
    c_lo = [(st[p]["cvar95_total_cost"]["cvar"] - st[p]["cvar95_total_cost"]["ci_lo"]) / 1000.0 for p in pol_b]
    c_hi = [(st[p]["cvar95_total_cost"]["ci_hi"] - st[p]["cvar95_total_cost"]["cvar"]) / 1000.0 for p in pol_b]
    peak_lmps = [st[p]["lmp_peak"]["mean"] for p in pol_b]

    bars2 = ax2.bar(
        xb, cvars, width=0.50, color=[PALETTE[p] for p in pol_b],
        alpha=0.88, edgecolor="#222222", linewidth=0.7, label="Stress CVaR₉₅ Cost ($k)",
    )
    ax2.errorbar(xb, cvars, yerr=[c_lo, c_hi], fmt="none", ecolor="#111111", elinewidth=1.2, capsize=3.5)
    for b, cv, h_err in zip(bars2, cvars, c_hi):
        ax2.text(b.get_x() + b.get_width() / 2.0, cv + h_err + 4.0, f"${cv:.0f}k", ha="center", va="bottom", fontsize=8.2, fontweight="bold")

    ax2_r = ax2.twinx()
    ax2_r.plot(xb, peak_lmps, color="#111111", marker="D", markersize=6.5, linewidth=1.9, linestyle="--", label="Mean Peak LMP ($/MWh)")
    for xi, plmp in zip(xb, peak_lmps):
        ax2_r.annotate(f"${plmp:.1f}", (xi, plmp), textcoords="offset points", xytext=(0, -15), ha="center", fontsize=8.2, color="#111111", fontweight="bold",
                       bbox=dict(boxstyle="round,pad=0.18", facecolor="white", edgecolor="none", alpha=0.80))
    ax2_r.set_ylabel("Stress Mean Peak Nodal LMP ($/MWh)", fontsize=9.5, color="#111111")
    ax2_r.spines["top"].set_visible(False)
    ax2_r.set_ylim(45.0, max(peak_lmps) * 1.32)

    ax2.set_xticks(xb)
    ax2.set_xticklabels(lbl_b, fontsize=8.8)
    ax2.set_ylabel("Stress Regime CVaR₉₅ Daily Cost ($ thousands)", fontsize=9.5)
    ax2.set_ylim(0, max(cvars) * 1.28)
    ax2.set_title("B. Stress-Regime Tail Risk (CVaR₉₅) & Peak LMP", fontsize=10.5, fontweight="bold")
    _style_ax(ax2)

    lines1, labels1 = ax2.get_legend_handles_labels()
    lines2, labels2 = ax2_r.get_legend_handles_labels()
    ax2.legend(lines1 + lines2, labels1 + labels2, frameon=False, fontsize=8.2, loc="upper center", ncol=2)

    fig.tight_layout(pad=1.4)
    fig.savefig(out_path, dpi=220, bbox_inches="tight")
    plt.close(fig)


def _plot_fig2_lmp_congestion_bess(replay: dict, out_path: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(12.6, 5.0), dpi=220, gridspec_kw={"width_ratios": [1.15, 1.0]})

    # Select stress replay day
    case = replay["replays"].get("stress") or next(iter(replay["replays"].values()))
    pol_cvar = case["policies"]["Stoch-CVaR-DA"]
    pol_det = case["policies"]["Det-DA"]
    hours = np.arange(24)

    # Panel A: 24-hour dispatch stack + BESS net discharge + Hourly Mean LMP
    ax = axes[0]
    thermal = np.array(pol_cvar["thermal_24h"])
    wind = np.array(case["wind_avail_24h"])
    solar = np.array(case["solar_avail_24h"])
    curt = np.array(pol_cvar["curt_24h"])
    ren_used = np.maximum(0.0, wind + solar - curt)
    bess_net = np.array(pol_cvar["bess_net_24h"])
    bess_dis = np.maximum(0.0, bess_net)
    bess_ch = np.minimum(0.0, bess_net)
    shed_cvar = np.array(pol_cvar["shed_24h"])
    load = np.array(case["load_total_24h"])

    ax.fill_between(hours, 0, thermal, color="#4C78A8", alpha=0.80, label="Thermal Dispatch")
    ax.fill_between(hours, thermal, thermal + ren_used, color="#54A24B", alpha=0.78, label="Wind + Solar Used")
    ax.fill_between(hours, thermal + ren_used, thermal + ren_used + bess_dis, color="#F58518", alpha=0.88, label="BESS Discharge")
    ax.fill_between(hours, bess_ch, 0, color="#B279A2", alpha=0.75, label="BESS Charge (-)")
    if np.sum(shed_cvar) > 0.05:
        ax.fill_between(
            hours, thermal + ren_used + bess_dis, thermal + ren_used + bess_dis + shed_cvar,
            color="#E45756", alpha=0.90, label="Load Shedding (CVaR)",
        )
    ax.plot(hours, load, color="#111111", linewidth=2.0, label="Realized Demand")

    if case["outage_line"] >= 0:
        ax.axvline(case["outage_start"], color="#D55E00", linestyle=":", linewidth=1.7)
        ax.text(
            case["outage_start"] - 0.35, float(np.max(load)) * 0.94,
            f"N-1 Outage\n(L{case['outage_line']+1})", color="#D55E00", fontsize=8, fontweight="bold", ha="right",
            bbox=dict(boxstyle="round,pad=0.2", facecolor="white", edgecolor="#D55E00", alpha=0.85),
        )

    ax_r = ax.twinx()
    lmp_cvar = np.array(pol_cvar["lmp_mean_24h"])
    lmp_det = np.array(pol_det["lmp_mean_24h"])
    ax_r.plot(hours, lmp_cvar, color="#009E73", linewidth=1.8, linestyle="-", marker="o", markersize=3.2, label="Mean LMP (CVaR)")
    ax_r.plot(hours, lmp_det, color="#D55E00", linewidth=1.4, linestyle="--", label="Mean LMP (Det-DA)")
    ax_r.set_ylabel("Hourly Mean Nodal LMP ($/MWh)", fontsize=9.2, color="#222222")
    ax_r.spines["top"].set_visible(False)

    ax.set_xlabel("Hour of Operating Day", fontsize=9.5)
    ax.set_ylabel("Power (MW)", fontsize=9.5)
    ax.set_title(
        f"A. Stress-Day Dispatch & LMP Replay (Day {case['day_idx']}, Seed {case['seed']})",
        fontsize=10.2, fontweight="bold",
    )
    ax.set_xlim(0, 23)
    _style_ax(ax)

    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax_r.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, loc="upper left", fontsize=7.2, ncol=2, frameon=True, framealpha=0.85)

    # Panel B: IEEE 30-Bus Spatial Nodal LMP & Line Utilization Network Map at Peak Hour 18
    ax2 = axes[1]
    net_info = replay["network"]
    xy = np.array(net_info["bus_xy"], dtype=np.float64)
    lmp_peak_bus = np.array(pol_cvar["lmp_bus_peak_hour"], dtype=np.float64)
    line_util = np.array(pol_cvar["line_util_peak_hour"], dtype=np.float64)
    out_l = case["outage_line"]

    for ell, (u, v) in enumerate(zip(net_info["from_bus"], net_info["to_bus"])):
        util = line_util[ell]
        if ell == out_l:
            ax2.plot([xy[u, 0], xy[v, 0]], [xy[u, 1], xy[v, 1]], color="#CC0000", linestyle="--", linewidth=2.2, zorder=1)
        else:
            col = "#D55E00" if util >= 0.92 else ("#E69F00" if util >= 0.72 else "#B0B8C1")
            lw = 2.6 if util >= 0.92 else (1.7 if util >= 0.72 else 1.0)
            ax2.plot([xy[u, 0], xy[v, 0]], [xy[u, 1], xy[v, 1]], color=col, linewidth=lw, alpha=0.88, zorder=1)

    vmin, vmax = float(np.min(lmp_peak_bus)), max(float(np.max(lmp_peak_bus)), float(np.min(lmp_peak_bus)) + 5.0)
    norm = Normalize(vmin=vmin, vmax=vmax)
    cmap = plt.get_cmap("viridis")

    sc = ax2.scatter(
        xy[:, 0], xy[:, 1], c=lmp_peak_bus, cmap=cmap, norm=norm,
        s=115, edgecolors="#111111", linewidths=0.8, zorder=3,
    )
    # Highlight BESS & Renewable buses with clean outer rings
    bess_xy = xy[net_info["bess_bus"]]
    ax2.scatter(bess_xy[:, 0], bess_xy[:, 1], s=230, facecolors="none", edgecolors="#F58518", linewidths=2.0, zorder=4, label="BESS Bus")
    ren_xy = xy[net_info["ren_bus"]]
    ax2.scatter(ren_xy[:, 0], ren_xy[:, 1], s=230, facecolors="none", edgecolors="#009E73", linewidths=1.8, linestyle="--", zorder=4, label="Wind/Solar Bus")

    for b_idx in range(net_info["n_buses"]):
        ax2.text(xy[b_idx, 0], xy[b_idx, 1] + 0.14, str(b_idx + 1), fontsize=6.6, ha="center", va="bottom", color="#222222", zorder=5)

    cbar = fig.colorbar(ScalarMappable(norm=norm, cmap=cmap), ax=ax2, fraction=0.045, pad=0.02)
    cbar.set_label("Peak-Hour Nodal LMP ($/MWh)", fontsize=8.8)

    ax2.set_title("B. IEEE 30-Bus Peak-Hour LMP & Line Utilization (h=18)", fontsize=10.2, fontweight="bold")
    ax2.set_xticks([]); ax2.set_yticks([])
    for sp in ax2.spines.values():
        sp.set_visible(False)
    ax2.legend(loc="lower left", frameon=True, framealpha=0.85, fontsize=8.0)

    fig.tight_layout(pad=1.4)
    fig.savefig(out_path, dpi=220, bbox_inches="tight")
    plt.close(fig)


def _plot_fig3_ablation_frontier(abl: dict, out_path: Path) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(13.6, 4.4), dpi=220)

    # Panel A: CVaR Risk-Aversion Frontier (beta sweep)
    ax = axes[0]
    fr = abl["sensitivity_cvar_frontier"]
    betas = [r["beta"] for r in fr]
    norm_c = [r["normal_mean_cost"]["mean"] / 1000.0 for r in fr]
    str_cvar = [r["stress_cvar95_cost"]["cvar"] / 1000.0 for r in fr]
    str_mean = [r["stress_mean_cost"]["mean"] / 1000.0 for r in fr]

    ax.plot(norm_c, str_cvar, color="#0072B2", marker="o", markersize=7.5, linewidth=2.1)
    offsets = [(8, -4), (8, -2), (8, 5), (-62, -16), (8, -6)]
    for b, x_v, y_v, sm, off in zip(betas, norm_c, str_cvar, str_mean, offsets):
        ax.annotate(
            f"β={b:.2f}\n(${sm:.1f}k)", (x_v, y_v),
            textcoords="offset points", xytext=off, fontsize=7.6, fontweight="bold",
        )
    ax.set_xlim(min(norm_c) - 0.08, max(norm_c) + 0.34)
    ax.set_ylim(min(str_cvar) - 1.2, max(str_cvar) + 1.2)
    ax.set_xlabel("Normal-Regime Mean Cost ($k / day)", fontsize=9.0)
    ax.set_ylabel("Stress-Regime CVaR₉₅ Cost ($k / day)", fontsize=9.0)
    ax.set_title("A. CVaR Risk-Aversion Frontier", fontsize=10.2, fontweight="bold")
    _style_ax(ax)

    # Panel B: Transmission Bottleneck Tightening Sweep
    ax2 = axes[1]
    bn = abl["sensitivity_thermal_bottleneck"]
    scales = [f"{r['limit_scale']:.2f}×" for r in bn]
    xb = np.arange(len(scales))
    cong = [r["congestion_rent"]["mean"] / 1000.0 for r in bn]
    arb = [r["bess_arb_profit"]["mean"] / 1000.0 for r in bn]
    lmp_std = [r["lmp_spatial_std"]["mean"] for r in bn]

    ax2.bar(xb - 0.18, cong, width=0.34, color="#D55E00", alpha=0.85, label="Congestion Rent ($k/d)")
    ax2.bar(xb + 0.18, arb, width=0.34, color="#009E73", alpha=0.85, label="BESS Arbitrage ($k/d)")
    ax2_r = ax2.twinx()
    ax2_r.plot(xb, lmp_std, color="#111111", marker="s", linewidth=1.8, linestyle="--", label="LMP Spatial Std ($/MWh)")
    ax2_r.set_ylabel("Spatial LMP Std ($/MWh)", fontsize=8.8)
    ax2_r.spines["top"].set_visible(False)

    ax2.set_xticks(xb)
    ax2.set_xticklabels(scales, fontsize=8.8)
    ax2.set_xlabel("Transmission Thermal Limit Scale", fontsize=9.0)
    ax2.set_ylabel("Daily Market Value ($k / day)", fontsize=9.0)
    ax2.set_title("B. Thermal Bottleneck Sensitivity", fontsize=10.2, fontweight="bold")
    _style_ax(ax2)
    h1, l1 = ax2.get_legend_handles_labels()
    h2, l2 = ax2_r.get_legend_handles_labels()
    ax2.legend(h1 + h2, l1 + l2, loc="upper right", fontsize=7.4, frameon=False)

    # Panel C: Paired Ablations (Cost Reduction % and Shedding Reduction)
    ax3 = axes[2]
    a_n1 = abl["ablation_n0_vs_n1"]
    a_cop = abl["ablation_copula_vs_indep"]
    a_bess = abl["ablation_bess_vs_nobess"]["stress"]

    labels = ["N-1 Security\n(vs N-0)", "Spatial Copula\n(vs Indep.)", "BESS Storage\n(vs No-BESS)"]
    cost_base = [a_n1["n0_cost"]["mean"] / 1000.0, a_cop["indep_cost"]["mean"] / 1000.0, a_bess["no_bess_cost"]["mean"] / 1000.0]
    cost_full = [a_n1["n1_cost"]["mean"] / 1000.0, a_cop["copula_cost"]["mean"] / 1000.0, a_bess["with_bess_cost"]["mean"] / 1000.0]
    xc = np.arange(len(labels))
    ax3.bar(xc - 0.18, cost_base, width=0.34, color="#999999", alpha=0.85, label="Ablated Baseline")
    ax3.bar(xc + 0.18, cost_full, width=0.34, color="#0072B2", alpha=0.88, label="Full Method")
    for xi, cb, cf in zip(xc, cost_base, cost_full):
        pct = 100.0 * (cf - cb) / max(cb, 1e-6)
        ax3.text(xi, max(cb, cf) + 4.0, f"{pct:+.1f}%", ha="center", va="bottom", fontsize=8.2, fontweight="bold",
                 color="#0072B2" if pct < 0 else "#D55E00")

    ax3.set_xticks(xc)
    ax3.set_xticklabels(labels, fontsize=8.4)
    ax3.set_ylabel("Stress Mean Daily Cost ($k / day)", fontsize=9.0)
    ax3.set_ylim(0, max(cost_base + cost_full) * 1.24)
    ax3.set_title("C. Paired Component Ablations", fontsize=10.2, fontweight="bold")
    ax3.legend(frameon=False, fontsize=8.0, loc="upper center", ncol=2)
    _style_ax(ax3)

    fig.tight_layout(pad=1.3)
    fig.savefig(out_path, dpi=220, bbox_inches="tight")
    plt.close(fig)


def _plot_fig4_cpp_scaling(cpp_bench: dict, out_path: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(12.2, 4.6), dpi=220)

    # Panel A: N-1 Contingency Screening C++17 vs Python (log-scale ms)
    ax = axes[0]
    rows = cpp_bench["n1_screening_scaling"]
    nets = [f"{r['network']}\n(L={r['n_lines']})" for r in rows]
    x = np.arange(len(rows))
    cpp_ms = [r["n1_cpp_ms"] for r in rows]
    py_ms = [r["n1_py_ms"] for r in rows]
    speedups = [r["n1_speedup"] for r in rows]

    ax.bar(x - 0.18, py_ms, width=0.34, color="#D55E00", alpha=0.85, label="Python/NumPy Oracle")
    ax.bar(x + 0.18, cpp_ms, width=0.34, color="#009E73", alpha=0.90, label="C++17 pybind11 Core")
    ax.set_yscale("log")
    for xi, ym, cm, sp in zip(x, py_ms, cpp_ms, speedups):
        ax.text(xi, ym * 1.18, f"{sp:.0f}×", ha="center", va="bottom", fontsize=8.5, fontweight="bold", color="#0072B2")
    ax.set_xticks(x)
    ax.set_xticklabels(nets, fontsize=8.4)
    ax.set_ylabel("Median N-1 Screening Time (ms, log scale)", fontsize=9.2)
    ax.set_title("A. N-1 Contingency Screening (M=120 States)", fontsize=10.3, fontweight="bold")
    ax.set_ylim(min(cpp_ms) * 0.4, max(py_ms) * 2.8)
    ax.legend(frameon=False, fontsize=8.5, loc="upper left")
    _style_ax(ax)

    # Panel B: ADMM C++17 Cold vs Warm-Start vs Python ADMM & HiGHS Exact LP
    ax2 = axes[1]
    arows = cpp_bench["admm_vs_highs"]
    anets = [f"{r['network']}\n(n={r['n_vars']})" for r in arows]
    xa = np.arange(len(arows))
    w = 0.20
    py_qp = [r["qp_py_cold_ms"] for r in arows]
    cpp_cold = [r["qp_cpp_cold_ms"] for r in arows]
    cpp_warm = [r["qp_cpp_warm_ms"] for r in arows]
    highs_lp = [r["lp_highs_ms"] for r in arows]

    ax2.bar(xa - 1.5 * w, py_qp, width=w, color="#999999", alpha=0.85, label="Python ADMM (QP Cold)")
    ax2.bar(xa - 0.5 * w, cpp_cold, width=w, color="#0072B2", alpha=0.88, label="C++17 ADMM (QP Cold)")
    ax2.bar(xa + 0.5 * w, cpp_warm, width=w, color="#009E73", alpha=0.92, label="C++17 ADMM (QP Warm)")
    ax2.bar(xa + 1.5 * w, highs_lp, width=w, color="#E69F00", alpha=0.90, label="SciPy/HiGHS (LP Exact)")
    ax2.set_yscale("log")
    for xi, r in zip(xa, arows):
        ax2.text(
            xi + 0.5 * w, r["qp_cpp_warm_ms"] * 1.25,
            f"{r['qp_warm_iters']} it", ha="center", va="bottom", fontsize=7.5, fontweight="bold", color="#009E73",
        )
    ax2.set_xticks(xa)
    ax2.set_xticklabels(anets, fontsize=8.5)
    ax2.set_ylabel("Median Solve Latency (ms, log scale)", fontsize=9.2)
    ax2.set_title("B. Single-Hour DC-OPF Latency: ADMM vs HiGHS", fontsize=10.3, fontweight="bold")
    ax2.set_ylim(min(cpp_warm + highs_lp) * 0.4, max(py_qp) * 2.5)
    ax2.legend(frameon=False, fontsize=7.8, loc="upper left")
    _style_ax(ax2)

    fig.tight_layout(pad=1.4)
    fig.savefig(out_path, dpi=220, bbox_inches="tight")
    plt.close(fig)


def _render_interactive_dashboard(
    summary: dict,
    abl: dict,
    cpp_bench: dict,
    replay: dict,
    forecast: dict,
    out_html: Path,
) -> None:
    """Build a self-contained <300KB interactive Plotly CDN dashboard HTML."""
    compact_data = {
        "summary": {
            reg: {
                "vss_cvar": round(data["vss_cvar_usd_per_day"], 1),
                "evpi": round(data["evpi_usd_per_day"], 1),
                "policies": {
                    p: {
                        "cost": round(st["total_cost"]["mean"], 1),
                        "cost_lo": round(st["total_cost"]["ci_lo"], 1),
                        "cost_hi": round(st["total_cost"]["ci_hi"], 1),
                        "cvar95": round(st["cvar95_total_cost"]["cvar"], 1),
                        "shed": round(st["shed_mwh"]["mean"], 2),
                        "shed_rate": round(st["shed_event_rate"] * 100.0, 1),
                        "curt": round(st["curt_mwh"]["mean"], 2),
                        "bess_arb": round(st["bess_arb_profit"]["mean"], 1),
                        "cong_rent": round(st["congestion_rent"]["mean"], 1),
                        "lmp_mean": round(st["lmp_mean"]["mean"], 2),
                        "lmp_peak": round(st["lmp_peak"]["mean"], 1),
                    }
                    for p, st in data["policies"].items()
                },
            }
            for reg, data in summary["regimes"].items()
        },
        "frontier": [
            {
                "beta": r["beta"],
                "norm_cost": round(r["normal_mean_cost"]["mean"], 1),
                "stress_cost": round(r["stress_mean_cost"]["mean"], 1),
                "stress_cvar95": round(r["stress_cvar95_cost"]["cvar"], 1),
                "stress_shed": round(r["stress_shed_mwh"]["mean"], 2),
            }
            for r in abl["sensitivity_cvar_frontier"]
        ],
        "bottleneck": [
            {
                "scale": r["limit_scale"],
                "cong_rent": round(r["congestion_rent"]["mean"], 1),
                "lmp_std": round(r["lmp_spatial_std"]["mean"], 2),
                "bess_arb": round(r["bess_arb_profit"]["mean"], 1),
                "curt": round(r["curt_mwh"]["mean"], 2),
            }
            for r in abl["sensitivity_thermal_bottleneck"]
        ],
        "cpp": {
            "n1": [
                {
                    "net": r["network"],
                    "lines": r["n_lines"],
                    "cpp_ms": round(r["n1_cpp_ms"], 3),
                    "py_ms": round(r["n1_py_ms"], 2),
                    "speedup": round(r["n1_speedup"], 1),
                    "mchk": round(r["n1_throughput_mchecks_per_sec"], 1),
                }
                for r in cpp_bench["n1_screening_scaling"]
            ],
            "admm": [
                {
                    "net": r["network"],
                    "py_ms": round(r["qp_py_cold_ms"], 2),
                    "cpp_cold_ms": round(r["qp_cpp_cold_ms"], 3),
                    "cpp_warm_ms": round(r["qp_cpp_warm_ms"], 3),
                    "highs_ms": round(r["lp_highs_ms"], 3),
                    "warm_iters": r["qp_warm_iters"],
                    "cold_iters": r["qp_cold_iters"],
                }
                for r in cpp_bench["admm_vs_highs"]
            ],
        },
        "forecast": {
            reg: {
                "cop_crps": round(d["summary"]["copula"]["crps_nl_mw"]["mean"], 2),
                "ind_crps": round(d["summary"]["independent"]["crps_nl_mw"]["mean"], 2),
                "cop_ramp": round(d["summary"]["copula"]["crps_ramp3h_mw"]["mean"], 2),
                "ind_ramp": round(d["summary"]["independent"]["crps_ramp3h_mw"]["mean"], 2),
                "cop_es": round(d["summary"]["copula"]["energy_score_24h"]["mean"], 2),
                "ind_es": round(d["summary"]["independent"]["energy_score_24h"]["mean"], 2),
                "cop_cov90": round(d["summary"]["copula"]["coverage90_nl"]["mean"] * 100.0, 1),
            }
            for reg, d in forecast.items()
        },
        "replay": replay,
    }

    data_json = json.dumps(compact_data, separators=(",", ":"))
    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8"/>
<meta name="viewport" content="width=device-width, initial-scale=1.0"/>
<title>nodal-grid-scopf-lmp | Interactive Wholesale Electricity Market Explorer</title>
<script src="https://cdn.plot.ly/plotly-2.35.2.min.js"></script>
<style>
  :root {{
    --bg: #0b1220; --card: #121b2e; --border: #22304d;
    --text: #e6edf7; --muted: #93a4c3; --accent: #38bdf8;
    --green: #10b981; --orange: #f59e0b; --red: #ef4444;
  }}
  * {{ box-sizing: border-box; }}
  body {{ margin: 0; font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif; background: var(--bg); color: var(--text); }}
  header {{ padding: 18px 26px; border-bottom: 1px solid var(--border); display: flex; flex-wrap: wrap; justify-content: space-between; align-items: center; gap: 12px; background: #0f172a; }}
  header h1 {{ margin: 0; font-size: 1.25rem; letter-spacing: 0.2px; }}
  header p {{ margin: 3px 0 0; font-size: 0.85rem; color: var(--muted); }}
  .controls {{ display: flex; gap: 10px; align-items: center; flex-wrap: wrap; }}
  select {{ background: var(--card); color: var(--text); border: 1px solid var(--border); padding: 7px 12px; border-radius: 6px; font-size: 0.88rem; cursor: pointer; }}
  main {{ max-width: 1420px; margin: 0 auto; padding: 18px 22px 40px; }}
  .kpi-grid {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(195px, 1fr)); gap: 12px; margin-bottom: 18px; }}
  .kpi {{ background: var(--card); border: 1px solid var(--border); border-radius: 10px; padding: 14px 16px; }}
  .kpi .lbl {{ font-size: 0.76rem; text-transform: uppercase; color: var(--muted); letter-spacing: 0.6px; }}
  .kpi .val {{ font-size: 1.45rem; font-weight: 700; margin-top: 4px; color: var(--accent); }}
  .kpi .sub {{ font-size: 0.78rem; color: var(--muted); margin-top: 3px; }}
  .grid-2 {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(520px, 1fr)); gap: 16px; margin-bottom: 16px; }}
  .card {{ background: var(--card); border: 1px solid var(--border); border-radius: 10px; padding: 14px 16px; }}
  .card h2 {{ margin: 0 0 8px; font-size: 0.98rem; color: #dbeafe; }}
  .plot {{ width: 100%; height: 370px; }}
  footer {{ text-align: center; color: var(--muted); font-size: 0.8rem; padding: 14px; border-top: 1px solid var(--border); }}
</style>
</head>
<body>
<header>
  <div>
    <h1>nodal-grid-scopf-lmp &middot; Two-Settlement Electricity Market &amp; C++17 SC-OPF Lab</h1>
    <p>IEEE 30-Bus Nodal LMP Decomposition &middot; Conformalized Copula Scenarios &middot; CVaR SC-OPF &middot; BESS Arbitrage</p>
  </div>
  <div class="controls">
    <label for="regimeSel" style="font-size:0.84rem;color:var(--muted)">Regime:</label>
    <select id="regimeSel">
      <option value="stress" selected>Stress Regime (Wind Ramp + N-1 Outages)</option>
      <option value="normal">Normal Regime (120 Rolling Days)</option>
    </select>
    <label for="policySel" style="font-size:0.84rem;color:var(--muted)">Replay Policy:</label>
    <select id="policySel">
      <option value="Stoch-CVaR-DA" selected>Stoch-CVaR-DA (&beta;=0.35)</option>
      <option value="Stoch-Exp-DA">Stoch-Exp-DA (&beta;=0.00)</option>
      <option value="Reserve-DA">Reserve-DA (2&sigma;)</option>
      <option value="Det-DA">Det-DA (Point Forecast)</option>
    </select>
  </div>
</header>
<main>
  <section class="kpi-grid" id="kpiGrid"></section>
  <div class="grid-2">
    <div class="card"><h2>24-Hour Real-Time Dispatch, BESS Cycling &amp; Mean Nodal LMP</h2><div id="dispatchPlot" class="plot"></div></div>
    <div class="card"><h2>IEEE 30-Bus Peak-Hour Nodal LMP &amp; Line Thermal Utilization (h=18)</h2><div id="gridPlot" class="plot"></div></div>
  </div>
  <div class="grid-2">
    <div class="card"><h2>Policy Cost vs Tail Risk (CVaR&#8329;&#8325;) across Selected Regime</h2><div id="policyPlot" class="plot"></div></div>
    <div class="card"><h2>CVaR Risk-Aversion Frontier (&beta; Sweep) &amp; Thermal Bottleneck Rent</h2><div id="frontierPlot" class="plot"></div></div>
  </div>
  <div class="grid-2">
    <div class="card"><h2>C++17 vs Python N-1 Contingency Screening Scaling</h2><div id="cppN1Plot" class="plot"></div></div>
    <div class="card"><h2>Single-Hour DC-OPF: C++17 ADMM (Cold/Warm) vs Python &amp; HiGHS</h2><div id="cppAdmmPlot" class="plot"></div></div>
  </div>
</main>
<footer>Generated directly from reproducible local experiments &middot; Nguyen Viet Truong Toan (nvttlearncode) &middot; MIT License</footer>
<script>
const DATA = {data_json};
const LAYOUT_BASE = {{
  paper_bgcolor: "rgba(0,0,0,0)", plot_bgcolor: "rgba(15,23,42,0.55)",
  font: {{ color: "#dbeafe", size: 11 }},
  margin: {{ l: 55, r: 52, t: 18, b: 42 }},
  xaxis: {{ gridcolor: "#1e293b", zerolinecolor: "#334155" }},
  yaxis: {{ gridcolor: "#1e293b", zerolinecolor: "#334155" }}
}};

function renderAll() {{
  const reg = document.getElementById("regimeSel").value;
  const pol = document.getElementById("policySel").value;
  const rs = DATA.summary[reg];
  const ps = rs.policies[pol];
  const det = rs.policies["Det-DA"];
  const fc = DATA.forecast[reg];

  const costDiffPct = (100 * (ps.cost - det.cost) / det.cost).toFixed(1);
  const kpis = [
    ["Mean System Cost", "$" + (ps.cost/1000).toFixed(1) + "k/d", (pol === "Det-DA" ? "Deterministic baseline" : (costDiffPct + "% vs Det-DA"))],
    ["Tail Risk (CVaR 95%)", "$" + (ps.cvar95/1000).toFixed(1) + "k/d", "95th-pct worst-day cost"],
    ["Unserved Shedding", ps.shed.toFixed(2) + " MWh/d", "Shed event rate: " + ps.shed_rate + "%"],
    ["BESS Arbitrage Profit", "$" + ps.bess_arb.toFixed(0) + "/d", "Congestion rent: $" + ps.cong_rent.toFixed(0) + "/d"],
    ["Value of Stoch. (VSS)", "$" + rs.vss_cvar.toFixed(0) + "/d", "EVPI: $" + rs.evpi.toFixed(0) + "/d"],
    ["C++17 Max N-1 Speedup", DATA.cpp.n1[DATA.cpp.n1.length-1].speedup + "x", "300-bus: " + DATA.cpp.n1[DATA.cpp.n1.length-1].mchk + " Mchk/s"]
  ];
  document.getElementById("kpiGrid").innerHTML = kpis.map(k =>
    `<div class="kpi"><div class="lbl">${{k[0]}}</div><div class="val">${{k[1]}}</div><div class="sub">${{k[2]}}</div></div>`
  ).join("");

  // 1. Dispatch Replay
  const rep = DATA.replay.replays[reg] || DATA.replay.replays["stress"];
  const rp = rep.policies[pol];
  const hrs = Array.from({{length: 24}}, (_, i) => i);
  const renUsed = hrs.map(h => Math.max(0, rep.wind_avail_24h[h] + rep.solar_avail_24h[h] - rp.curt_24h[h]));
  const bessDis = rp.bess_net_24h.map(v => Math.max(0, v));
  const bessCh = rp.bess_net_24h.map(v => Math.min(0, v));
  const tracesDisp = [
    {{ x: hrs, y: rp.thermal_24h, name: "Thermal", type: "bar", marker: {{color: "#3b82f6"}} }},
    {{ x: hrs, y: renUsed, name: "Wind+Solar", type: "bar", marker: {{color: "#10b981"}} }},
    {{ x: hrs, y: bessDis, name: "BESS Disch", type: "bar", marker: {{color: "#f59e0b"}} }},
    {{ x: hrs, y: rp.shed_24h, name: "Load Shed", type: "bar", marker: {{color: "#ef4444"}} }},
    {{ x: hrs, y: bessCh, name: "BESS Charge", type: "bar", marker: {{color: "#a855f7"}} }},
    {{ x: hrs, y: rep.load_total_24h, name: "Demand", type: "scatter", mode: "lines", line: {{color: "#ffffff", width: 2.2}} }},
    {{ x: hrs, y: rp.lmp_mean_24h, name: "Mean LMP ($/MWh)", type: "scatter", mode: "lines+markers", yaxis: "y2", line: {{color: "#38bdf8", width: 2, dash: "dot"}}, marker: {{size: 4}} }}
  ];
  Plotly.newPlot("dispatchPlot", tracesDisp, {{
    ...LAYOUT_BASE, barmode: "relative",
    xaxis: {{ ...LAYOUT_BASE.xaxis, title: "Hour of Day (Day " + rep.day_idx + ", Seed " + rep.seed + (rep.outage_line>=0 ? ", Outage L"+(rep.outage_line+1)+"@h"+rep.outage_start : "") + ")" }},
    yaxis: {{ ...LAYOUT_BASE.yaxis, title: "Power (MW)" }},
    yaxis2: {{ overlaying: "y", side: "right", title: "Mean LMP ($/MWh)", showgrid: false, color: "#38bdf8" }},
    legend: {{ orientation: "h", y: 1.15, font: {{size: 10}} }}
  }}, {{responsive: true, displayModeBar: false}});

  // 2. IEEE 30-Bus Spatial Network Map
  const net = DATA.replay.network;
  const edgeTraces = [];
  for (let i = 0; i < net.from_bus.length; i++) {{
    const u = net.from_bus[i], v = net.to_bus[i];
    const util = rp.line_util_peak_hour[i];
    const isOut = (i === rep.outage_line);
    const col = isOut ? "#ef4444" : (util >= 0.92 ? "#f97316" : (util >= 0.72 ? "#facc15" : "#475569"));
    edgeTraces.push({{
      x: [net.bus_xy[u][0], net.bus_xy[v][0]], y: [net.bus_xy[u][1], net.bus_xy[v][1]],
      mode: "lines", type: "scatter", hoverinfo: "text",
      text: `Line ${{i+1}} (Bus ${{u+1}}-${{v+1}}): ${{isOut ? "OUTAGED" : (util*100).toFixed(0)+"% util"}}`,
      line: {{ color: col, width: isOut ? 3 : (util>=0.92 ? 3.2 : 1.5), dash: isOut ? "dash" : "solid" }},
      showlegend: false
    }});
  }}
  const nodeTrace = {{
    x: net.bus_xy.map(p => p[0]), y: net.bus_xy.map(p => p[1]),
    mode: "markers+text", type: "scatter",
    text: net.bus_xy.map((_, i) => String(i + 1)), textposition: "top center",
    textfont: {{ size: 9, color: "#e2e8f0" }},
    hovertext: rp.lmp_bus_peak_hour.map((v, i) => `Bus ${{i+1}} | Peak LMP: $${{v.toFixed(2)}}/MWh | Daily Mean: $${{rp.lmp_bus_mean[i].toFixed(2)}}/MWh`),
    hoverinfo: "text",
    marker: {{
      size: 13, color: rp.lmp_bus_peak_hour, colorscale: "Viridis", showscale: true,
      colorbar: {{ title: "$/MWh", len: 0.85, thickness: 12 }},
      line: {{ color: "#0f172a", width: 1.2 }}
    }},
    showlegend: false
  }};
  Plotly.newPlot("gridPlot", [...edgeTraces, nodeTrace], {{
    ...LAYOUT_BASE, margin: {{ l: 16, r: 50, t: 16, b: 16 }},
    xaxis: {{ visible: false }}, yaxis: {{ visible: false }}
  }}, {{responsive: true, displayModeBar: false}});

  // 3. Policy Cost & CVaR comparison
  const polNames = ["Det-DA", "Reserve-DA", "Stoch-Exp-DA", "Stoch-CVaR-DA", "Perfect-Info"];
  Plotly.newPlot("policyPlot", [
    {{ x: polNames, y: polNames.map(p => rs.policies[p].cost/1000), name: "Mean Cost ($k/d)", type: "bar", marker: {{color: "#38bdf8"}} }},
    {{ x: polNames, y: polNames.map(p => rs.policies[p].cvar95/1000), name: "CVaR 95% Cost ($k/d)", type: "bar", marker: {{color: "#f59e0b"}} }}
  ], {{
    ...LAYOUT_BASE, barmode: "group",
    yaxis: {{ ...LAYOUT_BASE.yaxis, title: "Daily System Cost ($ thousands)" }},
    legend: {{ orientation: "h", y: 1.12 }}
  }}, {{responsive: true, displayModeBar: false}});

  // 4. CVaR Frontier
  Plotly.newPlot("frontierPlot", [
    {{
      x: DATA.frontier.map(r => r.norm_cost/1000),
      y: DATA.frontier.map(r => r.stress_cvar95/1000),
      text: DATA.frontier.map(r => `&beta;=${{r.beta.toFixed(2)}} (Shed ${{r.stress_shed}} MWh)`),
      mode: "lines+markers+text", textposition: "top right",
      line: {{ color: "#10b981", width: 2.5 }}, marker: {{ size: 9 }}
    }}
  ], {{
    ...LAYOUT_BASE,
    xaxis: {{ ...LAYOUT_BASE.xaxis, title: "Normal Mean Cost ($k/day)" }},
    yaxis: {{ ...LAYOUT_BASE.yaxis, title: "Stress CVaR 95% Cost ($k/day)" }}
  }}, {{responsive: true, displayModeBar: false}});

  // 5. C++17 N-1 Scaling
  Plotly.newPlot("cppN1Plot", [
    {{ x: DATA.cpp.n1.map(r => r.net), y: DATA.cpp.n1.map(r => r.py_ms), name: "Python Oracle (ms)", type: "bar", marker: {{color: "#ef4444"}} }},
    {{ x: DATA.cpp.n1.map(r => r.net), y: DATA.cpp.n1.map(r => r.cpp_ms), name: "C++17 Core (ms)", type: "bar", marker: {{color: "#10b981"}},
       text: DATA.cpp.n1.map(r => r.speedup + "x"), textposition: "outside" }}
  ], {{
    ...LAYOUT_BASE, barmode: "group",
    yaxis: {{ ...LAYOUT_BASE.yaxis, type: "log", title: "Latency (ms, log)" }},
    legend: {{ orientation: "h", y: 1.12 }}
  }}, {{responsive: true, displayModeBar: false}});

  // 6. ADMM vs HiGHS
  Plotly.newPlot("cppAdmmPlot", [
    {{ x: DATA.cpp.admm.map(r => r.net), y: DATA.cpp.admm.map(r => r.py_ms), name: "Py ADMM Cold", type: "bar", marker: {{color: "#64748b"}} }},
    {{ x: DATA.cpp.admm.map(r => r.net), y: DATA.cpp.admm.map(r => r.cpp_cold_ms), name: "C++17 ADMM Cold", type: "bar", marker: {{color: "#3b82f6"}} }},
    {{ x: DATA.cpp.admm.map(r => r.net), y: DATA.cpp.admm.map(r => r.cpp_warm_ms), name: "C++17 ADMM Warm", type: "bar", marker: {{color: "#10b981"}} }},
    {{ x: DATA.cpp.admm.map(r => r.net), y: DATA.cpp.admm.map(r => r.highs_ms), name: "HiGHS LP Exact", type: "bar", marker: {{color: "#f59e0b"}} }}
  ], {{
    ...LAYOUT_BASE, barmode: "group",
    yaxis: {{ ...LAYOUT_BASE.yaxis, type: "log", title: "Median Solve Time (ms, log)" }},
    legend: {{ orientation: "h", y: 1.14, font: {{size: 10}} }}
  }}, {{responsive: true, displayModeBar: false}});
}}

document.getElementById("regimeSel").addEventListener("change", renderAll);
document.getElementById("policySel").addEventListener("change", renderAll);
renderAll();
</script>
</body>
</html>
"""
    out_html.parent.mkdir(parents=True, exist_ok=True)
    out_html.write_text(html, encoding="utf-8")


def render_all_artifacts(reports_dir: Path, dashboard_html_path: Path) -> None:
    fig_dir = reports_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)

    summary = json.loads((reports_dir / "market_summary.json").read_text(encoding="utf-8"))
    abl = json.loads((reports_dir / "ablations_stress.json").read_text(encoding="utf-8"))
    cpp_bench = json.loads((reports_dir / "cpp_benchmark.json").read_text(encoding="utf-8"))
    replay = json.loads((reports_dir / "dashboard_replay.json").read_text(encoding="utf-8"))
    forecast = json.loads((reports_dir / "forecast_audit.json").read_text(encoding="utf-8"))

    _plot_fig1_market_comparison(summary, fig_dir / "fig1_market_comparison.png")
    _plot_fig2_lmp_congestion_bess(replay, fig_dir / "fig2_lmp_congestion_bess.png")
    _plot_fig3_ablation_frontier(abl, fig_dir / "fig3_ablation_frontier.png")
    _plot_fig4_cpp_scaling(cpp_bench, fig_dir / "fig4_cpp_scaling_parity.png")
    _render_interactive_dashboard(summary, abl, cpp_bench, replay, forecast, dashboard_html_path)

    size_kb = dashboard_html_path.stat().st_size / 1024.0
    print(f"Rendered 4 PNG figures and dashboard ({size_kb:.1f} KB).")


if __name__ == "__main__":
    render_all_artifacts(Path("reports"), Path("dashboard/index.html"))
