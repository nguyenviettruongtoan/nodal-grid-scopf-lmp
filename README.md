# nodal-grid-scopf-lmp

**Stochastic Security-Constrained Optimal Power Flow, Nodal LMP Decomposition, Battery Arbitrage & C++17 N-1/ADMM Engine**

[Research Paper & Equations](PAPER.md) · [Interactive Plotly Dashboard](dashboard/index.html) · [Episode Dataset (1,000 runs)](reports/market_episodes.csv) · [CI Pipeline](.github/workflows/ci.yml)

How much tail-risk protection and price stability does two-stage stochastic $\text{CVaR}$ security-constrained clearing buy when correlated wind ramps collide with $N\text{-}1$ transmission outages? This repository pairs a **C++17 + `pybind11` power-flow & ADMM acceleration core** with a **strictly causal conformalized copula forecaster** and an **exact lazy cutting-plane two-settlement electricity market** on the canonical IEEE 30-bus grid (plus scalable meshed grids up to 300 buses).

![Expected Two-Settlement Cost and Stress Tail Risk Comparison](reports/figures/fig1_market_comparison.png)

## Key Empirical Findings (Real Local Runs, 5 Seeds, 200 Matched Market-Days)

| Benchmark Dimension | Baseline | Proposed / Full Method | Verified Real Outcome (95% CI / Holm $p$) |
|---|---|---|---|
| **Stress-Regime Mean Cost** ($N=80$) | `Det-DA` (\$146,396/d) | `Stoch-CVaR-DA` ($\beta=0.35$) | **−\$2,500.6/d (−1.71%)**, wins **81.3%** of days, Holm $p = 1.11 \times 10^{-6}$ (44.1% of EVPI) |
| **Stress Tail Risk ($\text{CVaR}_{0.95}$)** | `Det-DA` (\$187,196/d) | `Stoch-CVaR-DA` ($\beta=0.35$) | **−\$9,309.2/d (−4.97%)** tail cost; Peak LMP cut **−20.4%** (\$88.1 → \$70.1/MWh) |
| **Normal-Regime Cost** ($N=120$) | `Det-DA` (\$109,210/d) | `Stoch-CVaR-DA` ($\beta=0.35$) | **+\$443.2/d (+0.41%)** honest tail-insurance premium (Holm $p = 0.0012$) |
| **Hogan FTR Adequacy ($N\text{-}0$ vs $N\text{-}1$)** | `DA-N0` (base only) | `DA-N1` (lazy $N\text{-}1$ cuts) | Outage FTR revenue inadequacy drops **47.5% → 0.0%** across 40 forced-outage days |
| **Spatial-Temporal Copula Ablation** | Independent Marginals | Joint Copula Scenarios | **−\$958.3/d** Stress cost ($p = 6.7 \times 10^{-5}$), **−\$3,011/d** $\text{CVaR}_{0.95}$, **−6.8%** Winkler |
| **Utility-Scale BESS Ablation** | No-BESS | 58 MW / 174 MWh BESS | **−\$2,458.1/d** Stress cost ($p = 1.8 \times 10^{-12}$); Peak LMP \$89.6 → \$76.1/MWh |
| **C++17 $N\text{-}1$ Contingency Screening** | Python/NumPy Oracle | C++17 `pybind11` Core | **91.4×** speedup on IEEE-30; **1.41B checks/s** on 300-bus (`0.0` discrepancy) |
| **C++17 ADMM Rolling Dispatch** | Cold QP / HiGHS LP | Warm-Start C++17 ADMM | **0.42 ms** (IEEE-30) & **7.89 ms** (118-bus), **5.5×–7.7×** faster than cold start* |

*\*Honest limitation:* On cold, ill-conditioned 118-bus pure LPs ($Q = 0$, $\text{VOLL}/c_{\min} = 104\times$), first-order ADMM does not converge within 10k iterations while HiGHS simplex finishes in 62.5 ms. See [Section 6 of PAPER.md](PAPER.md#6-limitations-scope--honest-negative-results).

![IEEE 30-Bus Stress Replay and Spatial Nodal LMP Map](reports/figures/fig2_lmp_congestion_bess.png)

![C++17 N-1 Screening Speedup and ADMM vs HiGHS Latency](reports/figures/fig4_cpp_scaling_parity.png)

## Interactive Dashboard

Open [`dashboard/index.html`](dashboard/index.html) directly in any modern browser (**30.9 KB**, Plotly.js loaded via CDN):
- Switch between **Stress** and **Normal** regimes and all four clearing policies (`Stoch-CVaR-DA`, `Stoch-Exp-DA`, `Reserve-DA`, `Det-DA`).
- Inspect 24-hour stacked thermal/wind/solar/BESS dispatch alongside hourly mean nodal LMPs and forced $N\text{-}1$ line outages.
- Explore the interactive **IEEE 30-bus spatial LMP & line thermal utilization map**, CVaR risk-aversion frontier, and C++17 scaling benchmarks.

## Quick Python + C++17 API Example

```python
from nodal_grid import build_ieee30_network, compute_ptdf_lodf, screen_n1_contingencies, CPP_AVAILABLE
from nodal_grid.market import solve_day_ahead_deterministic

assert CPP_AVAILABLE
net = build_ieee30_network()
sens = compute_ptdf_lodf(net, use_cpp=True)  # Exact C++17 PTDF, Sherman-Morrison LODF & bridge mask

# Verify zero N-1 thermal violations after lazy cutting-plane SC-OPF
# plan = solve_day_ahead_deterministic(net, sens, load_24h, ren_24h, enforce_n1=True, use_cpp=True)
# assert screen_n1_contingencies(plan.da_flows, sens, net.rate_emerg, use_cpp=True)["total_violations"] == 0
```

## Reproduce Locally (Linux / macOS / Windows)

Requires Python 3.10+ and a C++17 compiler (`g++` on Linux/macOS or MSVC Build Tools on Windows).

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
python -m pip install --upgrade pip setuptools wheel pybind11
python -m pip install --no-build-isolation -e ".[test]"

export OPENBLAS_NUM_THREADS=1 MPLBACKEND=Agg
python -m pytest -v                # Physics, C++17 parity, Hogan FTR, zero-leakage canary & artifacts
python -m experiments.run_all      # Full benchmarks, 200-day market study, ablations, figures & dashboard
```

### Docker

```bash
docker build -t nodal-grid-scopf-lmp .
docker run --rm nodal-grid-scopf-lmp
```

## Repository Structure

| Path | Description |
|---|---|
| `src/nodal_grid/cpp/grid_core.cpp` | C++17 + `pybind11` PTDF/LODF builder, cache-friendly $N\text{-}1$ screener, and over-relaxed ADMM QP solver |
| `src/nodal_grid/networks.py` | Canonical IEEE 30-bus (Alsac & Stott 1974 / MATPOWER) and scalable 57–300 bus meshed grid generator |
| `src/nodal_grid/physics.py` | Pure Python/NumPy PTDF/LODF & $N\text{-}1$ parity oracle plus exact physical line-removal verifier |
| `src/nodal_grid/admm_oracle.py` | Exact Python ADMM mirror, DC-OPF CSR matrix builder, LMP dual extractor, and HiGHS LP comparator |
| `src/nodal_grid/simulator.py` | Chronological spatio-temporal load, Student-$t_5$ wind/solar, NWP error, and forced-outage simulator |
| `src/nodal_grid/forecasting.py` | Strictly causal walk-forward Ridge + split-conformal empirical copula scenario generator |
| `src/nodal_grid/market.py` | Two-settlement DA/RT SC-OPF, lazy $N\text{-}1$ cutting planes, Rockafellar-Uryasev CVaR, LMP & FTR accounting |
| `src/nodal_grid/stats.py` | Nonparametric bootstrap 95% CIs, paired Wilcoxon signed-rank tests, and Holm-Bonferroni correction |
| `experiments/` | Modular scripts (`exp_cpp_benchmark`, `exp_forecast_audit`, `exp_market_study`, `exp_ablations_stress`, `render_artifacts`) |
| `tests/` | 13 automated tests covering C++17 parity, exact KVL/LODF, Hogan's theorem, zero-leakage canary, and artifacts |
| `reports/` & `dashboard/` | Saved real experiment JSON/CSV outputs, 4 publication PNGs, and standalone Plotly dashboard (`30.9 KB`) |

MIT License · Copyright (c) 2026 Nguyen Viet Truong Toan.
