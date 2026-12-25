"""Two-settlement wholesale electricity market: SC-DCOPF, Stochastic CVaR, LMP & FTR settlement."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any
import numpy as np
from scipy import sparse
from scipy.optimize import linprog

from .networks import GridNetwork
from .physics import GridSensitivity, compute_ptdf_lodf_python, screen_n1_contingencies


@dataclass
class DayAheadPlan:
    """Committed Day-Ahead dispatch schedule and clearing diagnostics."""

    policy: str
    g_da: np.ndarray            # (24, G) MW
    p_ch_da: np.ndarray         # (24, B) MW
    p_dis_da: np.ndarray        # (24, B) MW
    soc_da: np.ndarray          # (24, B) MWh
    da_cost: float              # $ Day-ahead commitment cost
    da_lmp: np.ndarray | None   # (24, N) $/MWh (populated for deterministic DA clearing)
    da_cong_rent: float         # $ Day-ahead congestion rent
    da_flows: np.ndarray        # (24, L) MW expected/base flows
    n1_cuts_added: int
    n1_iterations: int
    solve_status: str


@dataclass
class RealTimeSettlement:
    """Realized out-of-sample Real-Time market settlement metrics."""

    policy: str
    total_cost: float           # $ DA + RT balancing + curtailment + VOLL shedding
    da_cost: float              # $
    rt_bal_cost: float          # $ thermal upward/downward redispatch + battery deg
    shed_cost: float            # $
    curt_cost: float            # $
    shed_mwh: float             # MWh total unserved energy
    curt_mwh: float             # MWh total renewable curtailment
    gen_total_mwh: float        # MWh total thermal generation
    ren_used_mwh: float         # MWh total renewable utilized
    bess_arb_profit: float      # $ sum_{b,t} LMP_{b,t} * (p_dis - p_ch)
    bess_throughput_mwh: float  # MWh total discharged energy
    congestion_rent: float      # $ sum_t sum_n LMP_{n,t} * (-p_inj_{n,t})
    ftr_obligation: float       # $ simultaneously feasible DA FTR payout at RT LMPs
    ftr_adequacy_ratio: float   # congestion_rent / ftr_obligation (>= 1.0 means revenue adequate)
    lmp_mean: float             # $/MWh average nodal LMP
    lmp_peak: float             # $/MWh max nodal LMP across buses & hours
    lmp_spatial_std: float      # $/MWh average hourly cross-bus LMP std
    max_line_util: float        # max |flow| / rate_limit
    # Detailed trajectories for dashboard replay
    g_rt: np.ndarray            # (24, G)
    p_ch_rt: np.ndarray         # (24, B)
    p_dis_rt: np.ndarray        # (24, B)
    soc_rt: np.ndarray          # (24, B)
    shed_rt: np.ndarray         # (24, N)
    curt_rt: np.ndarray         # (24, R)
    lmp_rt: np.ndarray          # (24, N)
    flows_rt: np.ndarray        # (24, L)


BESS_DEG_COST = 1.5  # $/MWh cycling degradation cost (prevents zero-price simultaneous charge/discharge)


def _compute_net_injections_and_flows(
    net: GridNetwork,
    ptdf: np.ndarray,
    g: np.ndarray,
    p_ch: np.ndarray,
    p_dis: np.ndarray,
    curt: np.ndarray,
    shed: np.ndarray,
    load_bus: np.ndarray,
    ren_avail: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute hourly nodal net injections (24, N) and branch flows (24, L)."""
    hours = load_bus.shape[0]
    p_inj = -load_bus + shed
    for idx_g, bus in enumerate(net.gen_bus):
        p_inj[:, bus] += g[:, idx_g]
    for idx_r, bus in enumerate(net.ren_bus):
        p_inj[:, bus] += ren_avail[:, idx_r] - curt[:, idx_r]
    for idx_b, bus in enumerate(net.bess_bus):
        p_inj[:, bus] += p_dis[:, idx_b] - p_ch[:, idx_b]
    flows = p_inj @ ptdf.T
    assert flows.shape == (hours, net.n_lines)
    return p_inj, flows


def solve_day_ahead_deterministic(
    net: GridNetwork,
    sens: GridSensitivity,
    load_bus: np.ndarray,
    ren_avail: np.ndarray,
    policy_name: str = "Det-DA",
    enforce_n1: bool = True,
    reserve_req: np.ndarray | None = None,
    use_cpp: bool = True,
    max_n1_rounds: int = 8,
) -> DayAheadPlan:
    """Solve 24-hour deterministic Day-Ahead SC-OPF with lazy C++17 N-1 cutting planes."""
    hours = load_bus.shape[0]
    n_g = net.n_gens
    n_b = net.n_bess
    n_r = net.n_ren
    n_l = net.n_lines
    n_n = net.n_buses
    has_res = reserve_req is not None and float(np.max(reserve_req)) > 1e-6

    # Variable block offsets per hour t:
    # g (G), p_ch (B), p_dis (B), soc (B), curt (R), shed (N), [res_gen (G), res_slack (1)]
    per_h = n_g + 3 * n_b + n_r + n_n + (n_g + 1 if has_res else 0)
    n_vars = hours * per_h

    def idx_g(t: int, g: int) -> int:
        return t * per_h + g

    def idx_ch(t: int, b: int) -> int:
        return t * per_h + n_g + b

    def idx_dis(t: int, b: int) -> int:
        return t * per_h + n_g + n_b + b

    def idx_soc(t: int, b: int) -> int:
        return t * per_h + n_g + 2 * n_b + b

    def idx_curt(t: int, r: int) -> int:
        return t * per_h + n_g + 3 * n_b + r

    def idx_shed(t: int, n: int) -> int:
        return t * per_h + n_g + 3 * n_b + n_r + n

    def idx_rgen(t: int, g: int) -> int:
        return t * per_h + n_g + 3 * n_b + n_r + n_n + g

    def idx_rslack(t: int) -> int:
        return t * per_h + n_g + 3 * n_b + n_r + n_n + n_g

    c = np.zeros(n_vars, dtype=np.float64)
    lb = np.zeros(n_vars, dtype=np.float64)
    ub = np.zeros(n_vars, dtype=np.float64)

    for t in range(hours):
        for g in range(n_g):
            k = idx_g(t, g)
            c[k] = net.gen_cost[g]
            lb[k] = net.gen_pmin[g]
            ub[k] = net.gen_pmax[g]
        for b in range(n_b):
            k_ch = idx_ch(t, b)
            k_dis = idx_dis(t, b)
            k_soc = idx_soc(t, b)
            c[k_ch] = BESS_DEG_COST
            c[k_dis] = BESS_DEG_COST
            ub[k_ch] = net.bess_pmax[b]
            ub[k_dis] = net.bess_pmax[b]
            e_max = net.bess_emax[b]
            if e_max > 1e-9:
                lb[k_soc] = (net.bess_e0_frac[b] * e_max) if t == hours - 1 else (0.10 * e_max)
                ub[k_soc] = 0.95 * e_max
            else:
                lb[k_soc] = 0.0
                ub[k_soc] = 0.0
        for r in range(n_r):
            k = idx_curt(t, r)
            c[k] = net.curt_penalty
            ub[k] = max(0.0, float(ren_avail[t, r]))
        for n in range(n_n):
            k = idx_shed(t, n)
            c[k] = net.voll
            ub[k] = max(0.0, float(load_bus[t, n]))
        if has_res:
            for g in range(n_g):
                k = idx_rgen(t, g)
                c[k] = 0.05  # tiny tie-break
                ub[k] = net.gen_rt_flex[g] * net.gen_pmax[g]
            ks = idx_rslack(t)
            c[ks] = 0.45 * net.voll
            ub[ks] = float(reserve_req[t]) if reserve_req is not None else 0.0

    # Equality constraints: power balance (hours) + BESS SoC transitions (hours * B)
    eq_r: list[int] = []
    eq_c: list[int] = []
    eq_v: list[float] = []
    b_eq: list[float] = []
    eq_row = 0

    bal_rows = np.zeros(hours, dtype=np.int32)
    for t in range(hours):
        bal_rows[t] = eq_row
        for g in range(n_g):
            eq_r.append(eq_row); eq_c.append(idx_g(t, g)); eq_v.append(1.0)
        for b in range(n_b):
            eq_r.append(eq_row); eq_c.append(idx_dis(t, b)); eq_v.append(1.0)
            eq_r.append(eq_row); eq_c.append(idx_ch(t, b)); eq_v.append(-1.0)
        for r in range(n_r):
            eq_r.append(eq_row); eq_c.append(idx_curt(t, r)); eq_v.append(-1.0)
        for n in range(n_n):
            eq_r.append(eq_row); eq_c.append(idx_shed(t, n)); eq_v.append(1.0)
        b_eq.append(float(np.sum(load_bus[t]) - np.sum(ren_avail[t])))
        eq_row += 1

    for t in range(hours):
        for b in range(n_b):
            if net.bess_emax[b] <= 1e-9:
                continue
            eq_r.append(eq_row); eq_c.append(idx_soc(t, b)); eq_v.append(1.0)
            eq_r.append(eq_row); eq_c.append(idx_ch(t, b)); eq_v.append(-float(net.bess_eta_c[b]))
            eq_r.append(eq_row); eq_c.append(idx_dis(t, b)); eq_v.append(1.0 / float(net.bess_eta_d[b]))
            if t == 0:
                b_eq.append(float(net.bess_e0_frac[b] * net.bess_emax[b]))
            else:
                eq_r.append(eq_row); eq_c.append(idx_soc(t - 1, b)); eq_v.append(-1.0)
                b_eq.append(0.0)
            eq_row += 1

    a_eq = sparse.csr_matrix((eq_v, (eq_r, eq_c)), shape=(eq_row, n_vars), dtype=np.float64)
    b_eq_arr = np.array(b_eq, dtype=np.float64)

    # Inequality constraints: base line limits + ramping + optional spinning reserve
    ub_r: list[int] = []
    ub_c: list[int] = []
    ub_v: list[float] = []
    b_ub: list[float] = []
    ub_row = 0

    def append_flow_row(t: int, sens_vec: np.ndarray, sign: float, rhs_limit: float) -> int:
        nonlocal ub_row
        # Exogenous injection p_exo = ren_avail - load_bus
        p_exo = -load_bus[t].copy()
        for r in range(n_r):
            p_exo[net.ren_bus[r]] += ren_avail[t, r]
        f_exo = float(np.dot(sens_vec, p_exo))

        for g in range(n_g):
            v = sign * float(sens_vec[net.gen_bus[g]])
            if abs(v) > 1e-12:
                ub_r.append(ub_row); ub_c.append(idx_g(t, g)); ub_v.append(v)
        for b in range(n_b):
            if net.bess_pmax[b] <= 1e-9:
                continue
            v = sign * float(sens_vec[net.bess_bus[b]])
            if abs(v) > 1e-12:
                ub_r.append(ub_row); ub_c.append(idx_dis(t, b)); ub_v.append(v)
                ub_r.append(ub_row); ub_c.append(idx_ch(t, b)); ub_v.append(-v)
        for r in range(n_r):
            v = -sign * float(sens_vec[net.ren_bus[r]])
            if abs(v) > 1e-12:
                ub_r.append(ub_row); ub_c.append(idx_curt(t, r)); ub_v.append(v)
        for n in range(n_n):
            if load_bus[t, n] <= 1e-12:
                continue
            v = sign * float(sens_vec[n])
            if abs(v) > 1e-12:
                ub_r.append(ub_row); ub_c.append(idx_shed(t, n)); ub_v.append(v)
        b_ub.append(rhs_limit - sign * f_exo)
        row_id = ub_row
        ub_row += 1
        return row_id

    # Base transmission thermal limits: store row indices for exact LMP dual extraction
    line_pos_rows = np.zeros((hours, n_l), dtype=np.int32)
    line_neg_rows = np.zeros((hours, n_l), dtype=np.int32)
    for t in range(hours):
        for ell in range(n_l):
            s_vec = sens.ptdf[ell]
            line_pos_rows[t, ell] = append_flow_row(t, s_vec, +1.0, float(net.rate_normal[ell]))
            line_neg_rows[t, ell] = append_flow_row(t, s_vec, -1.0, float(net.rate_normal[ell]))

    # Generator ramping constraints
    for t in range(1, hours):
        for g in range(n_g):
            # g_t - g_{t-1} <= ramp
            ub_r.extend([ub_row, ub_row]); ub_c.extend([idx_g(t, g), idx_g(t - 1, g)]); ub_v.extend([1.0, -1.0])
            b_ub.append(float(net.gen_ramp[g])); ub_row += 1
            # g_{t-1} - g_t <= ramp
            ub_r.extend([ub_row, ub_row]); ub_c.extend([idx_g(t - 1, g), idx_g(t, g)]); ub_v.extend([1.0, -1.0])
            b_ub.append(float(net.gen_ramp[g])); ub_row += 1

    # Heuristic spinning reserve constraints (for Reserve-DA baseline)
    if has_res and reserve_req is not None:
        for t in range(hours):
            for g in range(n_g):
                # g + rgen <= pmax
                ub_r.extend([ub_row, ub_row]); ub_c.extend([idx_g(t, g), idx_rgen(t, g)]); ub_v.extend([1.0, 1.0])
                b_ub.append(float(net.gen_pmax[g])); ub_row += 1
            # -sum(rgen) - sum(pmax_b - pdis_b + pch_b) - rslack <= -reserve_req
            # => -sum(rgen) + sum(pdis_b) - sum(pch_b) - rslack <= sum(pmax_b) - reserve_req
            for g in range(n_g):
                ub_r.append(ub_row); ub_c.append(idx_rgen(t, g)); ub_v.append(-1.0)
            bess_headroom = 0.0
            for b in range(n_b):
                if net.bess_pmax[b] > 1e-9:
                    ub_r.append(ub_row); ub_c.append(idx_dis(t, b)); ub_v.append(1.0)
                    ub_r.append(ub_row); ub_c.append(idx_ch(t, b)); ub_v.append(-1.0)
                    bess_headroom += float(net.bess_pmax[b])
            ub_r.append(ub_row); ub_c.append(idx_rslack(t)); ub_v.append(-1.0)
            b_ub.append(bess_headroom - float(reserve_req[t]))
            ub_row += 1

    # Lazy N-1 cutting plane loop
    active_cuts: list[tuple[int, int, int, float, int, np.ndarray]] = []
    seen_cuts: set[tuple[int, int, int, int]] = set()
    bounds = list(zip(lb, ub))
    n_rounds = 0
    res = None

    while True:
        n_rounds += 1
        a_ub = sparse.csr_matrix((ub_v, (ub_r, ub_c)), shape=(ub_row, n_vars), dtype=np.float64)
        res = linprog(
            c=c,
            A_ub=a_ub,
            b_ub=np.array(b_ub, dtype=np.float64),
            A_eq=a_eq,
            b_eq=b_eq_arr,
            bounds=bounds,
            method="highs",
        )
        if not res.success:
            raise RuntimeError(f"DA deterministic SC-OPF failed ({policy_name}): {res.message}")

        x = res.x
        g_sol = np.array([[x[idx_g(t, g)] for g in range(n_g)] for t in range(hours)])
        ch_sol = np.array([[x[idx_ch(t, b)] for b in range(n_b)] for t in range(hours)])
        dis_sol = np.array([[x[idx_dis(t, b)] for b in range(n_b)] for t in range(hours)])
        soc_sol = np.array([[x[idx_soc(t, b)] for b in range(n_b)] for t in range(hours)])
        curt_sol = np.array([[x[idx_curt(t, r)] for r in range(n_r)] for t in range(hours)])
        shed_sol = np.array([[x[idx_shed(t, n)] for n in range(n_n)] for t in range(hours)])

        p_inj, flows = _compute_net_injections_and_flows(
            net, sens.ptdf, g_sol, ch_sol, dis_sol, curt_sol, shed_sol, load_bus, ren_avail
        )

        if not enforce_n1 or n_rounds >= max_n1_rounds:
            break

        scr = screen_n1_contingencies(flows, sens, net.rate_emerg, tol=1e-3, max_cuts=128, use_cpp=use_cpp)
        if scr["total_violations"] == 0:
            break

        added_this_round = 0
        for i in range(len(scr["m_idx"])):
            t_v = int(scr["m_idx"][i])
            mon_l = int(scr["mon_line"][i])
            out_l = int(scr["out_line"][i])
            sgn = int(scr["sign"][i])
            key = (t_v, mon_l, out_l, sgn)
            if key in seen_cuts:
                continue
            seen_cuts.add(key)
            s_vec = sens.ptdf[mon_l] + sens.lodf[mon_l, out_l] * sens.ptdf[out_l]
            row_id = append_flow_row(t_v, s_vec, float(sgn), float(net.rate_emerg[mon_l]))
            active_cuts.append((t_v, mon_l, out_l, float(sgn), row_id, s_vec))
            added_this_round += 1
        if added_this_round == 0:
            break

    # Extract exact Nodal LMPs & Congestion Rent from converged HiGHS duals
    assert res is not None
    eq_marg = res.eqlin.marginals
    ub_marg = res.ineqlin.marginals
    da_lmp = np.zeros((hours, n_n), dtype=np.float64)
    da_cong_rent = 0.0

    for t in range(hours):
        lam_e = float(eq_marg[bal_rows[t]])
        mu_pos = -ub_marg[line_pos_rows[t]]
        mu_neg = -ub_marg[line_neg_rows[t]]
        lmp_t = lam_e - sens.ptdf.T @ (mu_pos - mu_neg)
        for (t_c, _mon, _out, sgn_c, row_c, s_vec_c) in active_cuts:
            if t_c == t:
                nu_c = float(-ub_marg[row_c])
                if nu_c > 1e-12:
                    lmp_t = lmp_t - (sgn_c * nu_c) * s_vec_c
        da_lmp[t] = lmp_t
        da_cong_rent += float(np.dot(lmp_t, -p_inj[t]))

    da_energy_cost = float(np.sum(g_sol * net.gen_cost[None, :]) + BESS_DEG_COST * np.sum(ch_sol + dis_sol))
    return DayAheadPlan(
        policy=policy_name,
        g_da=g_sol,
        p_ch_da=ch_sol,
        p_dis_da=dis_sol,
        soc_da=soc_sol,
        da_cost=da_energy_cost,
        da_lmp=da_lmp,
        da_cong_rent=da_cong_rent,
        da_flows=flows,
        n1_cuts_added=len(active_cuts),
        n1_iterations=n_rounds,
        solve_status="optimal",
    )


def solve_day_ahead_stochastic(
    net: GridNetwork,
    sens: GridSensitivity,
    scen_load_bus: np.ndarray,
    scen_ren: np.ndarray,
    scen_probs: np.ndarray,
    beta_cvar: float = 0.0,
    alpha_cvar: float = 0.875,
    policy_name: str = "Stoch-CVaR-DA",
    enforce_n1: bool = True,
    use_cpp: bool = True,
    max_n1_rounds: int = 12,
) -> DayAheadPlan:
    """Solve Two-Stage Stochastic SC-OPF with Rockafellar-Uryasev CVaR and lazy C++17 N-1 cuts."""
    n_s, hours, n_n = scen_load_bus.shape
    n_g = net.n_gens
    n_b = net.n_bess
    n_r = net.n_ren
    n_l = net.n_lines
    probs = np.asarray(scen_probs, dtype=np.float64)
    probs = probs / float(np.sum(probs))
    use_cvar = beta_cvar > 1e-9

    # Only include shedding variables for buses that actually have nonzero load across scenarios
    load_buses = np.where(np.max(scen_load_bus, axis=(0, 1)) > 1e-9)[0]
    n_lb = int(load_buses.shape[0])

    # Stage-1 variables (DA): hours * (G + 3*B)
    s1_per_h = n_g + 3 * n_b
    n_s1 = hours * s1_per_h

    # Stage-2 variables per scenario s, hour t:
    # dg_up (G), dg_dn (G), p_ch_s (B), p_dis_s (B), soc_s (B), curt_s (R), shed_s (n_lb)
    s2_per_h = 2 * n_g + 3 * n_b + n_r + n_lb
    s2_per_scen = hours * s2_per_h

    # CVaR auxiliary variables at the end: eta (1) + z_s (S)
    cvar_offset = n_s1 + n_s * s2_per_scen
    n_vars = cvar_offset + (1 + n_s if use_cvar else 0)

    def da_g(t: int, g: int) -> int:
        return t * s1_per_h + g

    def da_ch(t: int, b: int) -> int:
        return t * s1_per_h + n_g + b

    def da_dis(t: int, b: int) -> int:
        return t * s1_per_h + n_g + n_b + b

    def da_soc(t: int, b: int) -> int:
        return t * s1_per_h + n_g + 2 * n_b + b

    def s2_base(s: int, t: int) -> int:
        return n_s1 + s * s2_per_scen + t * s2_per_h

    def rt_up(s: int, t: int, g: int) -> int:
        return s2_base(s, t) + g

    def rt_dn(s: int, t: int, g: int) -> int:
        return s2_base(s, t) + n_g + g

    def rt_ch(s: int, t: int, b: int) -> int:
        return s2_base(s, t) + 2 * n_g + b

    def rt_dis(s: int, t: int, b: int) -> int:
        return s2_base(s, t) + 2 * n_g + n_b + b

    def rt_soc(s: int, t: int, b: int) -> int:
        return s2_base(s, t) + 2 * n_g + 2 * n_b + b

    def rt_curt(s: int, t: int, r: int) -> int:
        return s2_base(s, t) + 2 * n_g + 3 * n_b + r

    def rt_shed(s: int, t: int, j: int) -> int:
        return s2_base(s, t) + 2 * n_g + 3 * n_b + n_r + j

    c = np.zeros(n_vars, dtype=np.float64)
    lb = np.zeros(n_vars, dtype=np.float64)
    ub = np.zeros(n_vars, dtype=np.float64)

    # Stage-1 bounds & costs
    for t in range(hours):
        for g in range(n_g):
            k = da_g(t, g)
            c[k] = net.gen_cost[g]
            lb[k] = net.gen_pmin[g]
            ub[k] = net.gen_pmax[g]
        for b in range(n_b):
            k_ch, k_dis, k_soc = da_ch(t, b), da_dis(t, b), da_soc(t, b)
            c[k_ch] = 0.25 * BESS_DEG_COST
            c[k_dis] = 0.25 * BESS_DEG_COST
            ub[k_ch] = net.bess_pmax[b]
            ub[k_dis] = net.bess_pmax[b]
            e_max = net.bess_emax[b]
            if e_max > 1e-9:
                lb[k_soc] = (net.bess_e0_frac[b] * e_max) if t == hours - 1 else (0.10 * e_max)
                ub[k_soc] = 0.95 * e_max

    # Stage-2 bounds & expected recourse cost weight (1 - beta_cvar) * pi_s
    w_exp = 1.0 - (beta_cvar if use_cvar else 0.0)
    c_up = net.rt_up_mult * net.gen_cost
    c_dn = net.rt_dn_mult * net.gen_cost

    for s in range(n_s):
        ws = w_exp * float(probs[s])
        for t in range(hours):
            for g in range(n_g):
                flex_lim = float(net.gen_rt_flex[g] * net.gen_pmax[g])
                ku = rt_up(s, t, g)
                kd = rt_dn(s, t, g)
                c[ku] = ws * float(c_up[g])
                c[kd] = -ws * float(c_dn[g])
                ub[ku] = flex_lim
                ub[kd] = flex_lim
            for b in range(n_b):
                k_ch, k_dis, k_soc = rt_ch(s, t, b), rt_dis(s, t, b), rt_soc(s, t, b)
                c[k_ch] = ws * BESS_DEG_COST
                c[k_dis] = ws * BESS_DEG_COST
                ub[k_ch] = net.bess_pmax[b]
                ub[k_dis] = net.bess_pmax[b]
                e_max = net.bess_emax[b]
                if e_max > 1e-9:
                    lb[k_soc] = (net.bess_e0_frac[b] * e_max) if t == hours - 1 else (0.10 * e_max)
                    ub[k_soc] = 0.95 * e_max
            for r in range(n_r):
                kr = rt_curt(s, t, r)
                c[kr] = ws * net.curt_penalty
                ub[kr] = max(0.0, float(scen_ren[s, t, r]))
            for j in range(n_lb):
                ks = rt_shed(s, t, j)
                c[ks] = ws * net.voll
                ub[ks] = max(0.0, float(scen_load_bus[s, t, load_buses[j]]))

    if use_cvar:
        # eta is unbounded
        c[cvar_offset] = beta_cvar
        lb[cvar_offset] = -1e12
        ub[cvar_offset] = 1e12
        for s in range(n_s):
            kz = cvar_offset + 1 + s
            c[kz] = beta_cvar * float(probs[s]) / (1.0 - alpha_cvar)
            lb[kz] = 0.0
            ub[kz] = 1e12

    # Equality constraints: DA BESS SoC + Scenario power balance + Scenario BESS SoC
    eq_r: list[int] = []
    eq_c: list[int] = []
    eq_v: list[float] = []
    b_eq: list[float] = []
    eq_row = 0

    for t in range(hours):
        for b in range(n_b):
            if net.bess_emax[b] <= 1e-9:
                continue
            eq_r.extend([eq_row, eq_row, eq_row])
            eq_c.extend([da_soc(t, b), da_ch(t, b), da_dis(t, b)])
            eq_v.extend([1.0, -float(net.bess_eta_c[b]), 1.0 / float(net.bess_eta_d[b])])
            if t == 0:
                b_eq.append(float(net.bess_e0_frac[b] * net.bess_emax[b]))
            else:
                eq_r.append(eq_row); eq_c.append(da_soc(t - 1, b)); eq_v.append(-1.0)
                b_eq.append(0.0)
            eq_row += 1

    for s in range(n_s):
        for t in range(hours):
            # Power balance in scenario s, hour t
            for g in range(n_g):
                eq_r.extend([eq_row, eq_row, eq_row])
                eq_c.extend([da_g(t, g), rt_up(s, t, g), rt_dn(s, t, g)])
                eq_v.extend([1.0, 1.0, -1.0])
            for b in range(n_b):
                if net.bess_pmax[b] > 1e-9:
                    eq_r.extend([eq_row, eq_row])
                    eq_c.extend([rt_dis(s, t, b), rt_ch(s, t, b)])
                    eq_v.extend([1.0, -1.0])
            for r in range(n_r):
                eq_r.append(eq_row); eq_c.append(rt_curt(s, t, r)); eq_v.append(-1.0)
            for j in range(n_lb):
                eq_r.append(eq_row); eq_c.append(rt_shed(s, t, j)); eq_v.append(1.0)
            b_eq.append(float(np.sum(scen_load_bus[s, t]) - np.sum(scen_ren[s, t])))
            eq_row += 1

            # Scenario BESS SoC
            for b in range(n_b):
                if net.bess_emax[b] <= 1e-9:
                    continue
                eq_r.extend([eq_row, eq_row, eq_row])
                eq_c.extend([rt_soc(s, t, b), rt_ch(s, t, b), rt_dis(s, t, b)])
                eq_v.extend([1.0, -float(net.bess_eta_c[b]), 1.0 / float(net.bess_eta_d[b])])
                if t == 0:
                    b_eq.append(float(net.bess_e0_frac[b] * net.bess_emax[b]))
                else:
                    eq_r.append(eq_row); eq_c.append(rt_soc(s, t - 1, b)); eq_v.append(-1.0)
                    b_eq.append(0.0)
                eq_row += 1

    a_eq = sparse.csr_matrix((eq_v, (eq_r, eq_c)), shape=(eq_row, n_vars), dtype=np.float64)
    b_eq_arr = np.array(b_eq, dtype=np.float64)

    # Inequality constraints
    ub_r: list[int] = []
    ub_c: list[int] = []
    ub_v: list[float] = []
    b_ub: list[float] = []
    ub_row = 0

    # DA generator ramping
    for t in range(1, hours):
        for g in range(n_g):
            ub_r.extend([ub_row, ub_row]); ub_c.extend([da_g(t, g), da_g(t - 1, g)]); ub_v.extend([1.0, -1.0])
            b_ub.append(float(net.gen_ramp[g])); ub_row += 1
            ub_r.extend([ub_row, ub_row]); ub_c.extend([da_g(t - 1, g), da_g(t, g)]); ub_v.extend([1.0, -1.0])
            b_ub.append(float(net.gen_ramp[g])); ub_row += 1

    # Scenario generator capacity bounds & CVaR epigraph + base transmission limits
    def append_scen_flow_row(s: int, t: int, sens_vec: np.ndarray, sign: float, rhs_limit: float) -> None:
        nonlocal ub_row
        p_exo = -scen_load_bus[s, t].copy()
        for r in range(n_r):
            p_exo[net.ren_bus[r]] += scen_ren[s, t, r]
        f_exo = float(np.dot(sens_vec, p_exo))

        for g in range(n_g):
            v = sign * float(sens_vec[net.gen_bus[g]])
            if abs(v) > 1e-12:
                ub_r.extend([ub_row, ub_row, ub_row])
                ub_c.extend([da_g(t, g), rt_up(s, t, g), rt_dn(s, t, g)])
                ub_v.extend([v, v, -v])
        for b in range(n_b):
            if net.bess_pmax[b] <= 1e-9:
                continue
            v = sign * float(sens_vec[net.bess_bus[b]])
            if abs(v) > 1e-12:
                ub_r.extend([ub_row, ub_row])
                ub_c.extend([rt_dis(s, t, b), rt_ch(s, t, b)])
                ub_v.extend([v, -v])
        for r in range(n_r):
            v = -sign * float(sens_vec[net.ren_bus[r]])
            if abs(v) > 1e-12:
                ub_r.append(ub_row); ub_c.append(rt_curt(s, t, r)); ub_v.append(v)
        for j in range(n_lb):
            v = sign * float(sens_vec[load_buses[j]])
            if abs(v) > 1e-12:
                ub_r.append(ub_row); ub_c.append(rt_shed(s, t, j)); ub_v.append(v)
        b_ub.append(rhs_limit - sign * f_exo)
        ub_row += 1

    for s in range(n_s):
        for t in range(hours):
            for g in range(n_g):
                # g_da + dg_up - dg_dn <= pmax
                ub_r.extend([ub_row, ub_row, ub_row])
                ub_c.extend([da_g(t, g), rt_up(s, t, g), rt_dn(s, t, g)])
                ub_v.extend([1.0, 1.0, -1.0])
                b_ub.append(float(net.gen_pmax[g])); ub_row += 1
                # -(g_da + dg_up - dg_dn) <= -pmin
                ub_r.extend([ub_row, ub_row, ub_row])
                ub_c.extend([da_g(t, g), rt_up(s, t, g), rt_dn(s, t, g)])
                ub_v.extend([-1.0, -1.0, 1.0])
                b_ub.append(float(-net.gen_pmin[g])); ub_row += 1

        if use_cvar:
            # C_RT_s - eta - z_s <= 0
            for t in range(hours):
                for g in range(n_g):
                    ub_r.extend([ub_row, ub_row])
                    ub_c.extend([rt_up(s, t, g), rt_dn(s, t, g)])
                    ub_v.extend([float(c_up[g]), -float(c_dn[g])])
                for b in range(n_b):
                    if net.bess_pmax[b] > 1e-9:
                        ub_r.extend([ub_row, ub_row])
                        ub_c.extend([rt_ch(s, t, b), rt_dis(s, t, b)])
                        ub_v.extend([BESS_DEG_COST, BESS_DEG_COST])
                for r in range(n_r):
                    ub_r.append(ub_row); ub_c.append(rt_curt(s, t, r)); ub_v.append(net.curt_penalty)
                for j in range(n_lb):
                    ub_r.append(ub_row); ub_c.append(rt_shed(s, t, j)); ub_v.append(net.voll)
            ub_r.extend([ub_row, ub_row])
            ub_c.extend([cvar_offset, cvar_offset + 1 + s])
            ub_v.extend([-1.0, -1.0])
            b_ub.append(0.0)
            ub_row += 1

    # Exact lazy constraint generation loop for BOTH base-case limits & N-1 contingency cuts
    bounds = list(zip(lb, ub))
    seen_base: set[tuple[int, int, int, int]] = set()
    seen_n1: set[tuple[int, int, int, int, int]] = set()
    n_cuts_added = 0
    n_rounds = 0
    res = None

    while True:
        n_rounds += 1
        a_ub = sparse.csr_matrix((ub_v, (ub_r, ub_c)), shape=(ub_row, n_vars), dtype=np.float64)
        res = linprog(
            c=c,
            A_ub=a_ub,
            b_ub=np.array(b_ub, dtype=np.float64),
            A_eq=a_eq,
            b_eq=b_eq_arr,
            bounds=bounds,
            method="highs",
        )
        if not res.success:
            raise RuntimeError(f"DA stochastic SC-OPF failed ({policy_name}): {res.message}")

        x = res.x
        # Vectorized reconstruction of scenario flows (S*24, L)
        g_da_sol = np.array([[x[da_g(t, g)] for g in range(n_g)] for t in range(hours)])
        s2_mat = x[n_s1:cvar_offset].reshape(n_s, hours, s2_per_h)
        dg_up_all = s2_mat[:, :, :n_g]
        dg_dn_all = s2_mat[:, :, n_g : 2 * n_g]
        ch_all = s2_mat[:, :, 2 * n_g : 2 * n_g + n_b]
        dis_all = s2_mat[:, :, 2 * n_g + n_b : 2 * n_g + 2 * n_b]
        curt_all = s2_mat[:, :, 2 * n_g + 3 * n_b : 2 * n_g + 3 * n_b + n_r]
        shed_all = s2_mat[:, :, 2 * n_g + 3 * n_b + n_r :]

        g_all = g_da_sol[None, :, :] + dg_up_all - dg_dn_all  # (S, 24, G)
        p_inj_all = -scen_load_bus.copy()                      # (S, 24, N)
        for g_idx, bus in enumerate(net.gen_bus):
            p_inj_all[:, :, bus] += g_all[:, :, g_idx]
        for r_idx, bus in enumerate(net.ren_bus):
            p_inj_all[:, :, bus] += scen_ren[:, :, r_idx] - curt_all[:, :, r_idx]
        for b_idx, bus in enumerate(net.bess_bus):
            p_inj_all[:, :, bus] += dis_all[:, :, b_idx] - ch_all[:, :, b_idx]
        for j_idx, bus in enumerate(load_buses):
            p_inj_all[:, :, bus] += shed_all[:, :, j_idx]

        flows_all = p_inj_all.reshape(n_s * hours, n_n) @ sens.ptdf.T  # (S*24, L)

        # 1. Screen all base-case thermal limit violations
        base_viol = np.abs(flows_all) - net.rate_normal[None, :]
        bad_m, bad_l = np.where(base_viol > 1e-3)
        added_this_round = 0
        for mv, lv in zip(bad_m, bad_l):
            sv, tv = divmod(int(mv), hours)
            sgn = 1 if flows_all[int(mv), int(lv)] >= 0.0 else -1
            key_b = (sv, tv, int(lv), sgn)
            if key_b not in seen_base:
                seen_base.add(key_b)
                append_scen_flow_row(sv, tv, sens.ptdf[int(lv)], float(sgn), float(net.rate_normal[int(lv)]))
                added_this_round += 1

        # 2. Screen all N-1 contingencies via C++17 screener
        n1_viols_found = 0
        if enforce_n1:
            scr = screen_n1_contingencies(flows_all, sens, net.rate_emerg, tol=5e-3, max_cuts=256, use_cpp=use_cpp)
            n1_viols_found = int(scr["total_violations"])
            for i in range(len(scr["m_idx"])):
                m_v = int(scr["m_idx"][i])
                s_v, t_v = divmod(m_v, hours)
                mon_l = int(scr["mon_line"][i])
                out_l = int(scr["out_line"][i])
                sgn = int(scr["sign"][i])
                key = (s_v, t_v, mon_l, out_l, sgn)
                if key in seen_n1:
                    continue
                seen_n1.add(key)
                s_vec = sens.ptdf[mon_l] + sens.lodf[mon_l, out_l] * sens.ptdf[out_l]
                append_scen_flow_row(s_v, t_v, s_vec, float(sgn), float(net.rate_emerg[mon_l]))
                n_cuts_added += 1
                added_this_round += 1

        if (bad_m.size == 0 and n1_viols_found == 0) or added_this_round == 0 or n_rounds >= max_n1_rounds:
            break

    assert res is not None
    x = res.x
    g_da_sol = np.array([[x[da_g(t, g)] for g in range(n_g)] for t in range(hours)])
    # Expected BESS trajectory across scenarios as DA schedule
    ch_da_sol = np.array([[x[da_ch(t, b)] for b in range(n_b)] for t in range(hours)])
    dis_da_sol = np.array([[x[da_dis(t, b)] for b in range(n_b)] for t in range(hours)])
    soc_da_sol = np.array([[x[da_soc(t, b)] for b in range(n_b)] for t in range(hours)])
    da_cost = float(np.sum(g_da_sol * net.gen_cost[None, :]))
    mean_flows = flows_all.reshape(n_s, hours, n_l).mean(axis=0)

    return DayAheadPlan(
        policy=policy_name,
        g_da=g_da_sol,
        p_ch_da=ch_da_sol,
        p_dis_da=dis_da_sol,
        soc_da=soc_da_sol,
        da_cost=da_cost,
        da_lmp=None,
        da_cong_rent=0.0,
        da_flows=mean_flows,
        n1_cuts_added=n_cuts_added,
        n1_iterations=n_rounds,
        solve_status="optimal",
    )


def settle_real_time(
    net: GridNetwork,
    sens: GridSensitivity,
    da_plan: DayAheadPlan,
    real_load_bus: np.ndarray,
    real_ren: np.ndarray,
    outage_line: int = -1,
    outage_start: int = 14,
    da_ftr_inj: np.ndarray | None = None,
) -> RealTimeSettlement:
    """Clear the exact Real-Time Balancing Market given DA commitments and realized conditions.

    If `outage_line >= 0` (and not a bridge line), hours `t >= outage_start` operate on the
    physically degraded N-1 post-contingency topology with emergency thermal ratings `rate_emerg`.
    """
    hours = real_load_bus.shape[0]
    n_g = net.n_gens
    n_b = net.n_bess
    n_r = net.n_ren
    n_l = net.n_lines
    n_n = net.n_buses

    has_outage = (outage_line >= 0) and (outage_line < n_l) and (not bool(sens.is_bridge[outage_line]))
    if has_outage:
        mask = np.ones(n_l, dtype=bool)
        mask[outage_line] = False
        ptdf_rem, _, _ = compute_ptdf_lodf_python(
            n_n, net.from_bus[mask], net.to_bus[mask], net.reactance[mask], net.slack_bus
        )
        ptdf_out = np.zeros((n_l, n_n), dtype=np.float64)
        ptdf_out[mask] = ptdf_rem
    else:
        ptdf_out = sens.ptdf

    # Variables per hour: dg_up (G), dg_dn (G), p_ch (B), p_dis (B), soc (B), curt (R), shed (N)
    per_h = 2 * n_g + 3 * n_b + n_r + n_n
    n_vars = hours * per_h

    def i_up(t: int, g: int) -> int:
        return t * per_h + g

    def i_dn(t: int, g: int) -> int:
        return t * per_h + n_g + g

    def i_ch(t: int, b: int) -> int:
        return t * per_h + 2 * n_g + b

    def i_dis(t: int, b: int) -> int:
        return t * per_h + 2 * n_g + n_b + b

    def i_soc(t: int, b: int) -> int:
        return t * per_h + 2 * n_g + 2 * n_b + b

    def i_curt(t: int, r: int) -> int:
        return t * per_h + 2 * n_g + 3 * n_b + r

    def i_shed(t: int, n: int) -> int:
        return t * per_h + 2 * n_g + 3 * n_b + n_r + n

    c = np.zeros(n_vars, dtype=np.float64)
    lb = np.zeros(n_vars, dtype=np.float64)
    ub = np.zeros(n_vars, dtype=np.float64)

    c_up = net.rt_up_mult * net.gen_cost
    c_dn = net.rt_dn_mult * net.gen_cost

    for t in range(hours):
        for g in range(n_g):
            flex = float(net.gen_rt_flex[g] * net.gen_pmax[g])
            g_da_val = float(da_plan.g_da[t, g])
            ku, kd = i_up(t, g), i_dn(t, g)
            c[ku] = float(c_up[g])
            c[kd] = -float(c_dn[g])
            ub[ku] = max(0.0, min(flex, float(net.gen_pmax[g]) - g_da_val))
            ub[kd] = max(0.0, min(flex, g_da_val - float(net.gen_pmin[g])))
        for b in range(n_b):
            k_ch, k_dis, k_soc = i_ch(t, b), i_dis(t, b), i_soc(t, b)
            c[k_ch] = BESS_DEG_COST
            c[k_dis] = BESS_DEG_COST
            ub[k_ch] = net.bess_pmax[b]
            ub[k_dis] = net.bess_pmax[b]
            e_max = net.bess_emax[b]
            if e_max > 1e-9:
                lb[k_soc] = (net.bess_e0_frac[b] * e_max) if t == hours - 1 else (0.10 * e_max)
                ub[k_soc] = 0.95 * e_max
        for r in range(n_r):
            kr = i_curt(t, r)
            c[kr] = net.curt_penalty
            ub[kr] = max(0.0, float(real_ren[t, r]))
        for n in range(n_n):
            ks = i_shed(t, n)
            c[ks] = net.voll
            ub[ks] = max(0.0, float(real_load_bus[t, n]))

    eq_r: list[int] = []
    eq_c: list[int] = []
    eq_v: list[float] = []
    b_eq: list[float] = []
    eq_row = 0
    bal_rows = np.zeros(hours, dtype=np.int32)

    for t in range(hours):
        bal_rows[t] = eq_row
        for g in range(n_g):
            eq_r.extend([eq_row, eq_row]); eq_c.extend([i_up(t, g), i_dn(t, g)]); eq_v.extend([1.0, -1.0])
        for b in range(n_b):
            if net.bess_pmax[b] > 1e-9:
                eq_r.extend([eq_row, eq_row]); eq_c.extend([i_dis(t, b), i_ch(t, b)]); eq_v.extend([1.0, -1.0])
        for r in range(n_r):
            eq_r.append(eq_row); eq_c.append(i_curt(t, r)); eq_v.append(-1.0)
        for n in range(n_n):
            eq_r.append(eq_row); eq_c.append(i_shed(t, n)); eq_v.append(1.0)
        rhs = float(np.sum(real_load_bus[t]) - np.sum(real_ren[t]) - np.sum(da_plan.g_da[t]))
        b_eq.append(rhs)
        eq_row += 1

        for b in range(n_b):
            if net.bess_emax[b] <= 1e-9:
                continue
            eq_r.extend([eq_row, eq_row, eq_row])
            eq_c.extend([i_soc(t, b), i_ch(t, b), i_dis(t, b)])
            eq_v.extend([1.0, -float(net.bess_eta_c[b]), 1.0 / float(net.bess_eta_d[b])])
            if t == 0:
                b_eq.append(float(net.bess_e0_frac[b] * net.bess_emax[b]))
            else:
                eq_r.append(eq_row); eq_c.append(i_soc(t - 1, b)); eq_v.append(-1.0)
                b_eq.append(0.0)
            eq_row += 1

    ub_r: list[int] = []
    ub_c: list[int] = []
    ub_v: list[float] = []
    b_ub: list[float] = []
    ub_row = 0
    line_pos_rows = np.full((hours, n_l), -1, dtype=np.int32)
    line_neg_rows = np.full((hours, n_l), -1, dtype=np.int32)

    for t in range(hours):
        out_active = has_outage and (t >= outage_start)
        ptdf_t = ptdf_out if out_active else sens.ptdf
        lim_t = net.rate_emerg if out_active else net.rate_normal

        # Fixed injection = g_da + real_ren - real_load
        p_fix = -real_load_bus[t].copy()
        for g in range(n_g):
            p_fix[net.gen_bus[g]] += da_plan.g_da[t, g]
        for r in range(n_r):
            p_fix[net.ren_bus[r]] += real_ren[t, r]
        f_fix = ptdf_t @ p_fix

        for ell in range(n_l):
            if out_active and ell == outage_line:
                continue
            s_vec = ptdf_t[ell]
            for sgn, store in ((+1.0, line_pos_rows), (-1.0, line_neg_rows)):
                for g in range(n_g):
                    v = sgn * float(s_vec[net.gen_bus[g]])
                    if abs(v) > 1e-12:
                        ub_r.extend([ub_row, ub_row]); ub_c.extend([i_up(t, g), i_dn(t, g)]); ub_v.extend([v, -v])
                for b in range(n_b):
                    if net.bess_pmax[b] > 1e-9:
                        v = sgn * float(s_vec[net.bess_bus[b]])
                        if abs(v) > 1e-12:
                            ub_r.extend([ub_row, ub_row]); ub_c.extend([i_dis(t, b), i_ch(t, b)]); ub_v.extend([v, -v])
                for r in range(n_r):
                    v = -sgn * float(s_vec[net.ren_bus[r]])
                    if abs(v) > 1e-12:
                        ub_r.append(ub_row); ub_c.append(i_curt(t, r)); ub_v.append(v)
                for n in range(n_n):
                    if real_load_bus[t, n] > 1e-12:
                        v = sgn * float(s_vec[n])
                        if abs(v) > 1e-12:
                            ub_r.append(ub_row); ub_c.append(i_shed(t, n)); ub_v.append(v)
                b_ub.append(float(lim_t[ell]) - sgn * float(f_fix[ell]))
                store[t, ell] = ub_row
                ub_row += 1

    a_eq = sparse.csr_matrix((eq_v, (eq_r, eq_c)), shape=(eq_row, n_vars), dtype=np.float64)
    a_ub = sparse.csr_matrix((ub_v, (ub_r, ub_c)), shape=(ub_row, n_vars), dtype=np.float64)

    res = linprog(
        c=c,
        A_ub=a_ub,
        b_ub=np.array(b_ub, dtype=np.float64),
        A_eq=a_eq,
        b_eq=np.array(b_eq, dtype=np.float64),
        bounds=list(zip(lb, ub)),
        method="highs",
    )
    if not res.success:
        raise RuntimeError(f"RT settlement failed ({da_plan.policy}): {res.message}")

    x = res.x
    dg_up = np.array([[x[i_up(t, g)] for g in range(n_g)] for t in range(hours)])
    dg_dn = np.array([[x[i_dn(t, g)] for g in range(n_g)] for t in range(hours)])
    g_rt = da_plan.g_da + dg_up - dg_dn
    ch_rt = np.array([[x[i_ch(t, b)] for b in range(n_b)] for t in range(hours)])
    dis_rt = np.array([[x[i_dis(t, b)] for b in range(n_b)] for t in range(hours)])
    soc_rt = np.array([[x[i_soc(t, b)] for b in range(n_b)] for t in range(hours)])
    curt_rt = np.array([[x[i_curt(t, r)] for r in range(n_r)] for t in range(hours)])
    shed_rt = np.array([[x[i_shed(t, n)] for n in range(n_n)] for t in range(hours)])

    eq_marg = res.eqlin.marginals
    ub_marg = res.ineqlin.marginals
    lmp_rt = np.zeros((hours, n_n), dtype=np.float64)
    flows_rt = np.zeros((hours, n_l), dtype=np.float64)
    cong_rent = 0.0
    ftr_obl = 0.0
    max_util = 0.0

    for t in range(hours):
        out_active = has_outage and (t >= outage_start)
        ptdf_t = ptdf_out if out_active else sens.ptdf
        lim_t = net.rate_emerg if out_active else net.rate_normal

        p_inj_t = -real_load_bus[t] + shed_rt[t]
        for g in range(n_g):
            p_inj_t[net.gen_bus[g]] += g_rt[t, g]
        for r in range(n_r):
            p_inj_t[net.ren_bus[r]] += real_ren[t, r] - curt_rt[t, r]
        for b in range(n_b):
            p_inj_t[net.bess_bus[b]] += dis_rt[t, b] - ch_rt[t, b]

        flows_t = ptdf_t @ p_inj_t
        flows_rt[t] = flows_t
        active_mask = np.ones(n_l, dtype=bool)
        if out_active:
            active_mask[outage_line] = False
        max_util = max(max_util, float(np.max(np.abs(flows_t[active_mask]) / lim_t[active_mask])))

        lam_e = float(eq_marg[bal_rows[t]])
        mu_net = np.zeros(n_l, dtype=np.float64)
        for ell in range(n_l):
            rp = line_pos_rows[t, ell]
            rn = line_neg_rows[t, ell]
            if rp >= 0:
                mu_net[ell] = float(-ub_marg[rp]) - float(-ub_marg[rn])
        lmp_t = lam_e - ptdf_t.T @ mu_net
        lmp_rt[t] = lmp_t
        cong_rent += float(np.dot(lmp_t, -p_inj_t))

        if da_ftr_inj is not None:
            # Simultaneously feasible DA FTR portfolio payout = sum_n LMP_t[n] * (-p_ftr_t[n])
            ftr_obl += float(np.dot(lmp_t, -da_ftr_inj[t]))

    da_gen_cost = float(np.sum(da_plan.g_da * net.gen_cost[None, :]))
    rt_bal_cost = float(
        np.sum(dg_up * c_up[None, :] - dg_dn * c_dn[None, :])
        + BESS_DEG_COST * np.sum(ch_rt + dis_rt)
    )
    shed_mwh = float(np.sum(shed_rt))
    curt_mwh = float(np.sum(curt_rt))
    shed_cost = shed_mwh * net.voll
    curt_cost = curt_mwh * net.curt_penalty
    total_cost = da_gen_cost + rt_bal_cost + shed_cost + curt_cost

    # Realized BESS arbitrage profit (revenue at nodal RT LMP minus degradation)
    bess_arb = 0.0
    for b in range(n_b):
        bus = net.bess_bus[b]
        bess_arb += float(np.sum(lmp_rt[:, bus] * (dis_rt[:, b] - ch_rt[:, b]))) - BESS_DEG_COST * float(
            np.sum(ch_rt[:, b] + dis_rt[:, b])
        )

    if ftr_obl > 1e-6:
        ftr_ratio = cong_rent / ftr_obl
    else:
        ftr_ratio = 1.0

    return RealTimeSettlement(
        policy=da_plan.policy,
        total_cost=total_cost,
        da_cost=da_gen_cost,
        rt_bal_cost=rt_bal_cost,
        shed_cost=shed_cost,
        curt_cost=curt_cost,
        shed_mwh=shed_mwh,
        curt_mwh=curt_mwh,
        gen_total_mwh=float(np.sum(g_rt)),
        ren_used_mwh=float(np.sum(real_ren) - curt_mwh),
        bess_arb_profit=bess_arb,
        bess_throughput_mwh=float(np.sum(dis_rt)),
        congestion_rent=cong_rent,
        ftr_obligation=ftr_obl,
        ftr_adequacy_ratio=float(ftr_ratio),
        lmp_mean=float(np.mean(lmp_rt)),
        lmp_peak=float(np.max(lmp_rt)),
        lmp_spatial_std=float(np.mean(np.std(lmp_rt, axis=1))),
        max_line_util=max_util,
        g_rt=g_rt,
        p_ch_rt=ch_rt,
        p_dis_rt=dis_rt,
        soc_rt=soc_rt,
        shed_rt=shed_rt,
        curt_rt=curt_rt,
        lmp_rt=lmp_rt,
        flows_rt=flows_rt,
    )
