# Stochastic Security-Constrained Optimal Power Flow, Nodal LMP Decomposition, and C++17 N-1/ADMM Acceleration

**Author:** Nguyen Viet Truong Toan (`nvttlearncode`)  
**Code & Artifacts:** [README.md](README.md) · [Interactive Dashboard](dashboard/index.html) · [Episode Data](reports/market_episodes.csv) · [CI Workflow](.github/workflows/ci.yml)

---

## Abstract

High-renewable wholesale electricity markets clear sequentially across Day-Ahead (DA) and Real-Time (RT) settlements under correlated wind/solar ramps, transmission thermal limits, and sudden $N\text{-}1$ transmission line outages. We build a reproducible two-settlement nodal electricity market laboratory combining (1) a **C++17 + `pybind11` high-performance physics and optimization core** for exact Power Transfer Distribution Factors (PTDF), Sherman-Morrison Line Outage Distribution Factors (LODF), vectorized $N\text{-}1$ contingency screening, and warm-started OSQP-style ADMM DC-OPF; (2) a **strictly causal, leakage-audited walk-forward probabilistic forecaster** generating conformalized spatio-temporal copula scenarios; and (3) an **exact lazy cutting-plane two-stage stochastic $\text{CVaR}_{0.875}$ SC-OPF** with utility-scale Battery Energy Storage System (BESS) intertemporal dispatch, exact dual Locational Marginal Price (LMP) decomposition, and Hogan Financial Transmission Rights (FTR) revenue adequacy auditing.

Across **200 matched out-of-sample rolling market-days** on the canonical IEEE 30-bus grid (5 independent seeds; 120 Normal days and 80 Stress days with correlated wind-ramp collapses and forced $N\text{-}1$ outages), risk-averse `Stoch-CVaR-DA` ($\beta = 0.35$) lowers Stress-regime mean system cost by **\$2,500.6/day** ($-1.71\%$, 95% CI $[-\$3{,}292.2, -\$1{,}688.3]$, Holm-adjusted Wilcoxon $p = 1.11 \times 10^{-6}$), cuts $\text{CVaR}_{0.95}$ tail cost by **\$9,309.2/day** ($-4.97\%$), and dampens peak nodal LMP spikes by **20.4%** (\$88.1 to \$70.1/MWh) relative to deterministic `Det-DA`, capturing **44.1%** of the Expected Value of Perfect Information (EVPI = \$5,667.2/day). Conversely, during benign Normal days, `Stoch-CVaR-DA` incurs a statistically significant **+0.41% (\$443.2/day)** tail-insurance premium over `Det-DA` (Holm $p = 0.0012$). In paired component ablations, enforcing $N\text{-}1$ security eliminates FTR revenue inadequacy under forced corridor outages from **47.5% to 0.0%**, preserving spatio-temporal copula correlation lowers Stress cost by **\$958.3/day** ($p = 6.72 \times 10^{-5}$), and utility-scale BESS reduces Stress operating cost by **\$2,458.1/day** ($p = 1.82 \times 10^{-12}$). Our C++17 core accelerates $N\text{-}1$ contingency screening by **17.2× to 91.4×** (reaching **1.41 billion checks/s** on 300-bus grids with `0.0` discrepancy) and achieves **5.5×–7.7× warm-start latency reduction** in rolling 5-minute quadratic DC-OPF re-dispatch, while honestly documenting ADMM slow convergence on cold, ill-conditioned pure LPs.

---

## 1. System Formulation & Physical Laws

### 1.1 Exact DC Power Flow, PTDF, and Sherman-Morrison LODF

Consider an $N$-bus, $L$-branch transmission network with branch-bus incidence matrix $A \in \{-1, 0, +1\}^{L \times N}$ and positive branch susceptances $b_\ell = 1 / x_\ell$. Fixing slack bus $s = 0$, the reduced nodal susceptance matrix $\tilde{B} = (A^T \operatorname{diag}(b) A)_{-s, -s} \in \mathbb{R}^{(N-1) \times (N-1)}$ is symmetric positive definite for any connected grid. Letting $X \in \mathbb{R}^{N \times N}$ denote $\tilde{B}^{-1}$ padded with zeros at row and column $s$, the exact **Power Transfer Distribution Factor (PTDF)** matrix is:

$$\text{PTDF} = \operatorname{diag}(b)\, A\, X \in \mathbb{R}^{L \times N}$$

For any balanced nodal net injection vector $p \in \mathbb{R}^N$ ($\mathbf{1}^T p = 0$), base-case branch flows satisfy $f = \text{PTDF}\, p$. Define the branch-to-branch transfer sensitivity across outage line $k = (u_k, v_k)$ as $\phi_{\ell, k} = \text{PTDF}_{\ell, u_k} - \text{PTDF}_{\ell, v_k}$. Line $k$ is an islanding **bridge line** if and only if $1 - \phi_{k,k} \le \epsilon$ ($\epsilon = 10^{-7}$). For every non-bridge branch $k$, applying the Sherman-Morrison rank-1 update to $\tilde{B} - b_k a_k a_k^T$ yields the exact **Line Outage Distribution Factor (LODF)**:

$$\text{LODF}_{\ell, k} = \begin{cases} -1, & \ell = k \\ \dfrac{\phi_{\ell, k}}{1 - \phi_{k, k}}, & \ell \neq k \end{cases}, \qquad f_\ell^{(k)} = f_\ell + \text{LODF}_{\ell, k}\, f_k$$

Our automated test suite verifies on all 38 non-bridge lines of IEEE 30-bus that $f_\ell^{(k)}$ matches physically deleting branch $k$ and re-solving Kirchhoff's equations from scratch to within $< 10^{-10}\text{ MW}$.

### 1.2 Two-Stage Stochastic $\text{CVaR}_\alpha$ SC-OPF with BESS & Lazy $N\text{-}1$ Cuts

The canonical **IEEE 30-bus** test network (`networks.py`, Alsac & Stott 1974 / MATPOWER `case30`) consists of 30 buses, 41 transmission branches, 6 thermal generators (395 MW total capacity; marginal costs \$24–\$92/MWh; hourly ramp limits 28–38 MW/h; RT flexibility ratios 15% for baseload units up to 80% for fast peakers), 4 renewable zones (2 wind, 2 solar; 135 MW nameplate), and 3 utility-scale BESS installations (58 MW / 174 MWh total; round-trip efficiencies $\eta_c = \eta_d = 0.92$; sustainable daily cycle $E_{b,23} \ge E_{b,0} = 0.50 E_b^{\max}$).

In Stage 1 (Day-Ahead, $t \in \{0,\dots,23\}$), the market commits thermal schedules $g^{\text{DA}}_{g,t}$ respecting capacity and intertemporal ramping $|g^{\text{DA}}_{g,t} - g^{\text{DA}}_{g,t-1}| \le R_g$. Given $S = 16$ calibrated spatio-temporal net-load scenarios $(D_{s}, R_{s})$ with equal weights $\pi_s = 1/S$, Stage 2 models real-time balancing recourse $(\Delta g^+_{g,t,s}, \Delta g^-_{g,t,s})$ within physical RT flexibility $\text{flex}_g P_g^{\max}$ (paying upward scarcity multiplier $1.35 c_g$ and receiving downward credit $0.70 c_g$), BESS charge/discharge $(p^{\text{ch}}_{b,t,s}, p^{\text{dis}}_{b,t,s})$ with cycling degradation $\epsilon_{\text{deg}} = \$1.5/\text{MWh}$, renewable curtailment ($\text{VRC} = \$10/\text{MWh}$), and unserved load shedding ($\text{VOLL} = \$2{,}500/\text{MWh}$). Using Rockafellar-Uryasev linearization for $\text{CVaR}_\alpha$ ($\alpha = 0.875$, averaging the worst 2 of 16 scenarios):

$$\min \; \sum_{t,g} c_g g^{\text{DA}}_{g,t} + (1 - \beta)\sum_{s=1}^S \pi_s C^{\text{RT}}_s + \beta \left( \eta + \frac{1}{1-\alpha} \sum_{s=1}^S \pi_s z_s \right)$$

subject to $z_s \ge C^{\text{RT}}_s - \eta,\; z_s \ge 0$, hourly power balance, BESS state-of-charge conservation $E_{b,t,s} = E_{b,t-1,s} + \eta_c p^{\text{ch}}_{b,t,s} - p^{\text{dis}}_{b,t,s}/\eta_d$, normal thermal limits $|f_{\ell,t,s}| \le F_\ell^{\text{norm}}$, and emergency $N\text{-}1$ limits $|f_{\ell,t,s}^{(k)}| \le F_\ell^{\text{emerg}} = 1.15 F_\ell^{\text{norm}}$ for all non-bridge outages $k$. Rather than instantiating all $2 S \cdot 24 \cdot L^2$ dense rows eagerly, we solve iteratively via **exact lazy constraint generation**, calling our C++17 `screen_n1_contingencies_cpp` after each HiGHS LP solve and appending violated base-case and post-contingency linear cuts until zero violations remain.

### 1.3 Nodal LMP Decomposition & Hogan's FTR Revenue Adequacy

From converged LP dual multipliers—system energy shadow price $\lambda_t^{\text{energy}}$, base-line congestion duals $(\mu^+_{\ell,t}, \mu^-_{\ell,t}) \ge 0$, and active $N\text{-}1$ cut duals $\nu_c \ge 0$—the exact **Locational Marginal Price** at bus $n$, hour $t$ is:

$$\text{LMP}_{n,t} = \lambda_t^{\text{energy}} - \sum_{\ell=1}^L \text{PTDF}_{\ell, n}\,(\mu^+_{\ell,t} - \mu^-_{\ell,t}) - \sum_{c \in \mathcal{C}_t} \operatorname{sign}_c \left(\text{PTDF}_{\ell_c, n} + \text{LODF}_{\ell_c, k_c}\text{PTDF}_{k_c, n}\right)\nu_c$$

Realized **Congestion Rent** (ISO merchandising surplus) is $\text{CR}_t = \sum_{n=0}^{N-1} \text{LMP}_{n,t} (-p_{\text{inj}, n, t}) \ge 0$. Under Hogan's Simultaneous Feasibility Theorem, if a Day-Ahead Financial Transmission Rights (FTR) portfolio $p^{\text{FTR}}_t$ is feasible on the realized grid topology, then $\text{CR}_t \ge \sum_n \text{LMP}_{n,t}(-p^{\text{FTR}}_{n,t})$ (revenue adequacy ratio $\ge 1.0$). When an unexpected $N\text{-}1$ corridor outage shrinks transfer capability, $N\text{-}0$ clearing can violate post-contingency feasibility and trigger FTR shortfalls.

---

## 2. C++17 Core Architecture & Systems Scaling Benchmark

The native extension [`src/nodal_grid/cpp/grid_core.cpp`](src/nodal_grid/cpp/grid_core.cpp) (compiled via `pybind11` with `/O2 /std:c++17` on MSVC and `-O3 -std=c++17` on GCC) exposes three zero-dependency C++17 kernels paired against exact Python/NumPy oracles:

1. **`compute_ptdf_lodf_cpp`**: Dense partial-pivoting LU matrix inversion for $\tilde{B}^{-1}$, exact PTDF/LODF construction, and bridge detection.
2. **`screen_n1_contingencies_cpp`**: Transposes $\text{LODF}$ once so inner loops over monitored lines $\ell$ stream contiguously through L1 cache, returning exact top-$K$ violated $(m, \ell, k, \text{sign}, \Delta f)$ tuples sorted deterministically.
3. **`solve_admm_qp_cpp`**: OSQP-style over-relaxed ADMM ($\alpha = 1.6$) over sparse CSR constraint matrices $l \le A x \le u$ with equality penalty scaling ($\rho_{\text{eq}} = 25\rho$), pre-factored dense Cholesky ($K = L L^T$), adaptive $\rho$ balancing, and primal/dual warm-starting $(x_0, z_0, y_0)$.

### Table 1: C++17 vs Python/NumPy $N\text{-}1$ Contingency Screening Scaling ($M = 120$ States, 5 Timed Runs)

| Network | Buses | Lines ($L$) | Contingency Checks | Python Oracle (ms) | C++17 Core (ms) | Speedup | Throughput (Mchk/s) | Max Viol. Diff |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| IEEE-30 | 30 | 41 | 182,040 | 29.92 | **0.328** | **91.4×** | 555.8 | `0.0` |
| Meshed-57 | 57 | 106 | 1,335,600 | 55.68 | **1.242** | **44.8×** | 1,075.0 | `0.0` |
| Meshed-118 | 118 | 225 | 6,048,000 | 123.66 | **4.270** | **29.0×** | 1,416.4 | `0.0` |
| Meshed-200 | 200 | 385 | 17,740,800 | 236.55 | **12.832** | **18.4×** | 1,382.6 | `0.0` |
| Meshed-300 | 300 | 582 | 40,577,040 | 494.64 | **28.835** | **17.2×** | 1,407.2 | `0.0` |

*Exact parity verified: maximum absolute PTDF discrepancy across all five grids was $\le 6.94 \times 10^{-15}$, maximum LODF discrepancy was $\le 3.73 \times 10^{-14}$, and total violation count and worst violation MW matched identically (`0.0`).*

### Table 2: Single-Hour DC-OPF Solver Comparison — C++17 ADMM (Cold & Warm-Start) vs Python ADMM & HiGHS Exact LP

| Network | Vars ($n$) | Py ADMM QP Cold (ms) | C++17 ADMM QP Cold (ms) | C++17 ADMM QP Warm (ms) | Warm Speedup (Iters) | HiGHS LP Exact (ms) | ADMM LP Gap (%) | ADMM LMP MAE (\$/MWh) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| IEEE-30 | 31 | 45.67 | 2.287 (825 it) | **0.416** | **5.5×** (150 it) | 3.392 | 0.0102% | \$0.00021 |
| Meshed-57 | 73 | 48.72 | 12.095 (750 it) | **1.565** | **7.7×** (75 it) | 10.710 | 0.0065% | \$0.00021 |
| Meshed-118 | 152 | 77.64 | 45.986 (550 it) | **7.887** | **5.8×** (75 it) | 62.473 | 6.7239%* | \$0.15857* |

*\*Honest negative finding on cold pure LP scaling:* On strictly convex quadratic heat-rate QPs (5-minute rolling re-dispatch with $+2\%$ load / $-3\%$ wind perturbation), warm-started C++17 ADMM achieves **0.42–7.89 ms** latency (**6.8×–8.1× faster than HiGHS LP** and exact `< 7e-7` primal parity vs Python ADMM). However, on cold **pure LPs** ($Q = 0$) at 118 buses with a $104\times$ objective ratio ($\text{VOLL} = \$2{,}500$ vs $c_{\min} = \$24$), first-order ADMM hits its 10,000-iteration cap (797 ms, 6.72% gap) without converging, whereas active-set/simplex HiGHS solves to machine precision in 62.5 ms. Accordingly, our production two-settlement clearing loop uses HiGHS for multi-period LPs and reserves C++17 ADMM for strictly convex QP / warm-started rolling dispatch.

![C++17 N-1 Contingency Screening Speedup and ADMM vs HiGHS Latency](reports/figures/fig4_cpp_scaling_parity.png)

---

## 3. Anti-Leakage Walk-Forward Probabilistic Forecasting Audit

A strict chronological panel simulates correlated diurnal/seasonal nodal loads, nonlinear wind turbine power curves driven by spatially correlated heavy-tailed Student-$t_5$ AR(1) innovations, and cloud-modulated solar irradiance. For each evaluation day $d \in [90, 119]$ across 5 seeds ($N = 150$ out-of-sample days per regime), `CausalSpatioTemporalForecaster` trains Ridge point predictors strictly on days $1 \dots d-1$, reserves the most recent 30% of past days strictly $< d$ for out-of-fold split-conformal calibration, and samples $S$ joint daily residual trajectories (**Copula** mode) preserving exact cross-zone and cross-hour ramp correlation. A unit-tested **canary perturbation audit** (`tests/test_no_leakage.py`) poisons all realized targets on days $\ge d$ and future NWP covariates $> d$ by $+9{,}999\text{ MW}$ and verifies bitwise-identical day-$d$ outputs.

### Table 3: Out-of-Sample Walk-Forward Probabilistic Forecast Audit ($N = 150$ Days per Regime, 5 Seeds)

| Regime | Scenario Mode | Net-Load RMSE (MW) | Hourly CRPS (MW) | 3h-Ramp CRPS (MW) | 24h Energy Score (MW) | 90% Winkler (MW) | 90% Coverage |
|---|---|---:|---:|---:|---:|---:|---:|
| Normal | **Copula** | 14.49 | **8.75** `[8.35, 9.15]` | **9.57** `[9.15, 9.98]` | **53.81** `[51.43, 56.32]` | 74.77 | 76.9% |
| Normal | Independent | 14.49 | 8.78 `[8.38, 9.18]` | 9.76 `[9.39, 10.13]` | 54.38 `[51.94, 56.93]` | 74.68 | 76.4% |
| Stress | **Copula** | 24.99 | 15.34 `[14.40, 16.36]` | **11.87** `[11.40, 12.38]` | 91.11 `[85.40, 97.21]` | **142.99** | 64.6% |
| Stress | Independent | 24.99 | 15.05 `[14.12, 16.05]` | 12.10 `[11.69, 12.53]` | 90.25 `[84.52, 96.38]` | 153.40 | 59.9% |

**Diagnostic findings:** Preserving temporal-spatial copula structure significantly improves **3-hour net-load ramp CRPS** in both Normal ($-1.96\%$, Wilcoxon $p = 0.0051$) and Stress ($-1.88\%$, $p = 0.0053$) regimes, and slashes Stress-regime **90% Winkler interval score** by **$-6.79\%$** ($142.99$ vs $153.40\text{ MW}$, $p = 1.82 \times 10^{-5}$). Two honest limitations stand out: (i) empirical 90% marginal coverage sits at **76.9%** in Normal weather (below nominal 90%) because finite $S = 24$ sample quantiles plus 10% neighbor blending shrink tail width; and (ii) under the unseen Stress regime shift (severe evening wind collapse + demand surge), coverage drops to **64.6%** because the strictly causal forecaster cannot observe the regime break beforehand.

---

## 4. Main Two-Settlement Market Study (Normal & Stress Regimes)

We evaluate five Day-Ahead clearing policies across **5 independent seeds × 24 Normal days (120 days) + 5 seeds × 16 Stress days (80 days) = 1,000 full 24-hour SC-OPF + RT settlements** on IEEE 30-bus:
1. **`Det-DA`**: Deterministic point-forecast $N\text{-}1$ SC-OPF.
2. **`Reserve-DA`**: Deterministic $N\text{-}1$ SC-OPF + heuristic $2.0\sigma$ hourly upward spinning reserve rule.
3. **`Stoch-Exp-DA`**: Risk-neutral two-stage stochastic $N\text{-}1$ SC-OPF ($\beta = 0.0$, $S = 16$ copula scenarios).
4. **`Stoch-CVaR-DA`**: Risk-averse two-stage stochastic $N\text{-}1$ SC-OPF ($\beta = 0.35, \alpha = 0.875$, $S = 16$ copula scenarios).
5. **`Perfect-Info`**: Hindsight full-information oracle lower bound.

### Table 4: Main Out-of-Sample Two-Settlement Market Performance (95% Nonparametric Bootstrap CIs)

| Regime ($N$) | Policy | Mean Daily Cost (\$/d) | $\text{CVaR}_{0.95}$ Cost (\$/d) | Mean LMP (\$/MWh) | Peak LMP (\$/MWh) | BESS Arb. (\$/d) | Cong. Rent (\$/d) |
|---|---|---:|---:|---:|---:|---:|---:|
| Normal (120) | `Det-DA` | **\$109,209.6** `[106.9k, 111.5k]` | \$133,361.7 | \$33.65 | \$44.94 | \$623.2 | \$192.2 |
| Normal (120) | `Reserve-DA` | **\$109,190.6** `[106.9k, 111.5k]` | \$133,190.1 | \$33.62 | \$44.61 | \$595.8 | \$192.2 |
| Normal (120) | `Stoch-Exp-DA` | \$109,319.8 `[107.1k, 111.5k]` | \$133,436.5 | \$32.27 | \$43.56 | \$665.9 | \$170.6 |
| Normal (120) | `Stoch-CVaR-DA` | \$109,652.7 `[107.5k, 111.8k]` | **\$132,853.0** | **\$27.96** | **\$37.95** | \$546.4 | \$170.6 |
| Normal (120) | `Perfect-Info` | \$107,442.2 `[105.2k, 109.7k]` | \$131,448.1 | \$31.65 | \$38.87 | \$224.2 | \$124.8 |
| **Stress (80)** | `Det-DA` | \$146,396.4 `[142.8k, 150.2k]` | \$187,196.2 | \$49.43 | \$88.11 | \$3,429.6 | \$1,250.5 |
| **Stress (80)** | `Reserve-DA` | \$146,050.6 `[142.4k, 149.9k]` | \$186,953.4 | \$49.54 | \$88.28 | \$3,312.8 | \$1,379.5 |
| **Stress (80)** | `Stoch-Exp-DA` | \$144,745.5 `[141.2k, 148.5k]` | \$183,440.2 | \$44.77 | \$79.29 | \$2,651.6 | \$1,420.8 |
| **Stress (80)** | **`Stoch-CVaR-DA`** | **\$143,895.8** `[140.7k, 147.2k]` | **\$177,887.0** | **\$38.10** | **\$70.07** | \$2,203.8 | \$1,530.9 |
| **Stress (80)** | `Perfect-Info` | \$139,078.2 `[135.9k, 142.3k]` | \$170,017.4 | \$43.20 | \$68.18 | \$1,635.4 | \$1,201.8 |

### Table 5: Paired Statistical Tests on Daily System Cost (Holm-Bonferroni Adjusted Wilcoxon)

| Regime | Comparison ($A - B$) | Mean Diff (\$/d) | 95% Paired CI (\$/d) | Change (%) | $A < B$ Win Rate | Holm-Adj. $p$ |
|---|---|---:|---|---:|---:|---:|
| Stress | `Stoch-CVaR-DA` vs `Det-DA` | **−\$2,500.6** | `[−$3,292.2, −$1,688.3]` | **−1.71%** | **81.3%** | **$1.11 \times 10^{-6}$** |
| Stress | `Stoch-CVaR-DA` vs `Reserve-DA` | **−\$2,154.8** | `[−$2,935.4, −$1,363.9]` | **−1.48%** | **80.0%** | **$4.10 \times 10^{-6}$** |
| Stress | `Stoch-Exp-DA` vs `Det-DA` | **−\$1,650.9** | `[−$2,041.0, −$1,282.3]` | **−1.13%** | **83.8%** | **$1.04 \times 10^{-10}$** |
| Stress | `Stoch-CVaR-DA` vs `Stoch-Exp-DA` | **−\$849.7** | `[−$1,434.4, −$236.9]` | **−0.59%** | **68.8%** | **$5.02 \times 10^{-3}$** |
| Normal | `Stoch-CVaR-DA` vs `Det-DA` | +\$443.2 | `[+$220.3, +$666.8]` | +0.41% | 35.8% | $1.20 \times 10^{-3}$ |
| Normal | `Stoch-Exp-DA` vs `Det-DA` | +\$110.3 | `[+$9.8, +$211.4]` | +0.10% | 44.2% | $0.119$ (n.s.) |

**Economic interpretation:**
- **Regime-dependent Value of Stochastic Solution (VSS):** Under Stress weather, `Stoch-CVaR-DA` achieves $\text{VSS} = +\$2{,}500.6/\text{day}$ (**44.1% of $\text{EVPI} = \$5{,}667.2/\text{day}$**) by pre-committing baseload thermal capacity before evening wind collapses, avoiding expensive $1.35\times$ real-time peaker balancing and cutting peak LMPs by **−20.4%**. In benign Normal weather where zero shedding occurs, this conservatism costs **\$443.2/day (+0.41%)**—a crisp empirical quantification of the price of tail-risk insurance.
- **Storage arbitrage vs. social welfare:** Notice that `Det-DA` yields the highest merchant BESS arbitrage profit (\$3,429.6/day in Stress) precisely because myopic deterministic clearing triggers sharper evening scarcity LMP spikes (\$88.1/MWh). Pre-emptive stochastic clearing (`Stoch-CVaR-DA`) flattens price spikes (\$70.1/MWh), compressing merchant storage arbitrage to \$2,203.8/day while improving total social welfare by \$2,500.6/day.

![Expected Two-Settlement System Cost and Stress Tail Risk Comparison](reports/figures/fig1_market_comparison.png)

![24-Hour Stress Dispatch Replay and IEEE 30-Bus Spatial Peak LMP Map](reports/figures/fig2_lmp_congestion_bess.png)

---

## 5. Paired Ablation Studies & Stress Sensitivity Analysis

### Table 6: Component Ablations ($N = 40$ Matched Market-Days per Test)

| Ablation Experiment | Baseline Variant | Full Variant | Primary Metric Delta | Key Structural Mechanism |
|---|---|---|---|---|
| **1. $N\text{-}1$ Security** (forced corridor outage, 0.85× grid) | `DA-N0` (base only) | `DA-N1` (lazy $N\text{-}1$) | Cost −\$169.8/d ($p=0.47$, n.s.) | **FTR Inadequacy drops from 47.5% → 0.0%** (Mean FTR ratio `0.987 → 1.024`) |
| **2. Spatial Copula** (Stress, `Stoch-CVaR-DA`) | Independent Marginals | Joint Spatio-Temporal Copula | **Cost −\$958.3/d** ($-0.67\%$, $p=6.7\times 10^{-5}$) | **Stress $\text{CVaR}_{0.95}$ drops \$175.2k → \$172.2k** (−\$3,010.8/d) |
| **3. Utility-Scale BESS** (Normal, 58 MW / 174 MWh) | No-BESS | With-BESS | **Cost −\$2,289.9/d** ($-1.95\%$, $p=1.8\times 10^{-12}$) | Peak LMP drops **\$62.2 → \$40.5/MWh**; curtailment `3.47 → 0.00 MWh/d` |
| **3. Utility-Scale BESS** (Stress, 58 MW / 174 MWh) | No-BESS | With-BESS | **Cost −\$2,458.1/d** ($-1.69\%$, $p=1.8\times 10^{-12}$) | Peak LMP drops **\$89.6 → \$76.1/MWh**; curtailment `4.32 → 0.00 MWh/d` |

### Table 7: Sensitivity Sweeps — CVaR Risk-Aversion Frontier & Thermal Bottleneck Phase Transition ($N = 24$ Days)

| CVaR $\beta$ | Normal Mean (\$/d) | Stress Mean (\$/d) | Stress $\text{CVaR}_{0.95}$ (\$/d) | | Limit Scale | Total Cost (\$/d) | Cong. Rent (\$/d) | LMP Spatial Std | BESS Arb. (\$/d) | Shed (MWh) |
|---:|---:|---:|---:|---|---:|---:|---:|---:|---:|---:|
| 0.00 | \$117,746.8 | \$143,694.3 | \$177,530.9 | | 1.15× | \$117,642.1 | \$0.0 | \$0.00/MWh | \$410.8 | 0.00 |
| 0.15 | \$117,766.8 | \$142,607.4 | \$175,187.7 | | 1.00× | \$118,071.5 | \$0.0 | \$0.00/MWh | \$399.1 | 0.00 |
| **0.35** | **\$118,071.5** | **\$141,388.6** | **\$171,423.2** | | 0.85× | \$122,330.2 | \$35,348.0 | \$7.10/MWh | \$787.5 | 0.00 |
| 0.60 | \$118,589.6 | \$140,585.8 | \$169,703.1 | | **0.75×** | **\$139,322.0** | **\$226,924.1** | **\$50.65/MWh** | **\$2,491.2** | **2.01** |
| 0.85 | \$118,779.4 | \$140,272.6 | \$168,855.4 | | | | | | | |

**Key structural discoveries:**
1. **Hogan's Theorem in action:** Under forced peak-hour corridor outages on the 0.85× congested grid, $N\text{-}0$ Day-Ahead clearing produced FTR revenue inadequacy on **47.5% (19/40)** of days, whereas $N\text{-}1$ SC-OPF guaranteed **100% revenue adequacy (0.0% shortfall)** across all 40 days.
2. **Smooth risk-return Pareto knee:** Raising $\beta$ from $0.00 \to 0.35$ trades just **+\$324.7/day (+0.28%)** in Normal mean cost for a **−\$6,107.7/day (−3.44%)** reduction in Stress $\text{CVaR}_{0.95}$ cost—nearly a 19:1 tail-risk hedge ratio. Beyond $\beta = 0.60$, marginal tail protection flattens.
3. **Nonlinear congestion phase transition:** Tightening thermal limits from $1.00\times \to 0.75\times$ drives congestion rent from \$0 to **\$226,924/day**, spatial LMP dispersion to **\$50.65/MWh**, and increases BESS locational arbitrage profit **6.2×** (\$399 → \$2,491/day) before triggering 2.01 MWh/day of localized shedding.

![CVaR Frontier, Thermal Bottleneck Sensitivity, and Paired Component Ablations](reports/figures/fig3_ablation_frontier.png)

---

## 6. Limitations, Scope & Honest Negative Results

1. **DC vs. AC Power Flow Approximation:** We model lossless linear DC power flow (standard in ISO day-ahead market clearing engines), omitting reactive power ($Q$), voltage magnitude limits, and quadratic line losses. AC-OPF extensions would add a marginal loss component to LMPs.
2. **Continuous Linear Dispatch vs. Binary Unit Commitment (UC):** Thermal generators use continuous $[P_{\min}, P_{\max}]$ dispatch with hourly ramp constraints rather than binary on/off commitment with start-up costs and minimum up/down times. Including binary UC (MILP) would sharpen the cost gap between deterministic and stochastic plans during extreme wind ramps (because offline slow units cannot start instantaneously in RT), while increasing solve times substantially.
3. **Synthetic Calibrated Panel:** While the IEEE 30-bus topology, reactances, and thermal ratings come from the published Alsac & Stott (1974) / MATPOWER benchmark, the multi-year load and wind/solar time series are synthetically simulated to enable controlled multi-seed counterfactual stress testing and zero-leakage auditing.
4. **ADMM Pure-LP Convergence Ceiling:** As documented in Table 2, our dense-Cholesky C++17 ADMM solver excels on strictly convex QPs and warm-started 5-minute rolling re-dispatch (0.42–7.89 ms), but fails to converge within 10,000 iterations on cold, degenerate 118-bus pure LPs with $104\times$ VOLL cost scaling. Adding Ruiz matrix equilibration and sparse LDL$^T$ factorization is a clear next engineering step.
5. **Conformal Coverage Under Finite Scenarios & Unseen Regime Shifts:** Marginal 90% coverage achieved 76.9% (Normal) and 64.6% (unseen Stress shift) with $S = 24$ finite scenarios; adaptive conformal inference (ACI) with online step-size updates would improve coverage recovery after abrupt weather regime breaks.

---

## References

- Alsac, O., & Stott, B. (1974). Optimal load flow with steady-state security. *IEEE Transactions on Power Apparatus and Systems*, PAS-93(3), 745–751.
- Hogan, W. W. (1992). Contract networks for electric power transmission. *Journal of Regulatory Economics*, 4(3), 211–242.
- Rockafellar, R. T., & Uryasev, S. (2000). Optimization of conditional value-at-risk. *Journal of Risk*, 2(3), 21–41.
- Stellato, B., Banjac, G., Goulart, P., Bemporad, A., & Boyd, S. (2020). OSQP: An operator splitting solver for quadratic programs. *Mathematical Programming Computation*, 12(4), 637–672.
- Wood, A. J., Wollenberg, B. F., & Sheblé, G. B. (2013). *Power Generation, Operation, and Control* (3rd ed.). Wiley.
