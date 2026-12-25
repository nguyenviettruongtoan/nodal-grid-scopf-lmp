"""Pure Python reference ADMM QP/DC-OPF oracle & DC-OPF matrix builder for C++17 parity."""

from __future__ import annotations

import time
from typing import Any
import numpy as np
from scipy import sparse
from scipy.linalg import cho_factor, cho_solve
from scipy.optimize import linprog

from .networks import GridNetwork
from .physics import CPP_AVAILABLE, GridSensitivity, _grid_core


def solve_admm_qp_python(
    q_diag: np.ndarray,
    c: np.ndarray,
    a_csr: sparse.csr_matrix,
    l_bound: np.ndarray,
    u_bound: np.ndarray,
    rho: float = 0.5,
    sigma: float = 1e-6,
    alpha: float = 1.6,
    max_iter: int = 4000,
    eps_abs: float = 1e-5,
    eps_rel: float = 1e-5,
    check_interval: int = 25,
    eq_rho_scale: float = 25.0,
    x0: np.ndarray | None = None,
    z0: np.ndarray | None = None,
    y0: np.ndarray | None = None,
) -> dict[str, Any]:
    """Exact line-by-line Python/NumPy mirror of C++17 solve_admm_qp_cpp."""
    t0 = time.perf_counter()
    q_diag = np.asarray(q_diag, dtype=np.float64)
    c = np.asarray(c, dtype=np.float64)
    l_bound = np.asarray(l_bound, dtype=np.float64)
    u_bound = np.asarray(u_bound, dtype=np.float64)
    a_csr = a_csr.tocsr()
    m, n = a_csr.shape

    is_eq = np.abs(u_bound - l_bound) <= 1e-12
    cur_rho = float(rho)
    rho_vec = np.where(is_eq, cur_rho * eq_rho_scale, cur_rho)
    inv_rho_vec = 1.0 / rho_vec

    a_dense = a_csr.toarray()

    def factorize() -> tuple[np.ndarray, bool]:
        k_mat = np.diag(q_diag + sigma) + (a_dense.T * rho_vec) @ a_dense
        return cho_factor(k_mat, lower=True, check_finite=False)

    k_fac = factorize()
    refactor_count = 1

    x = np.zeros(n, dtype=np.float64) if x0 is None else np.asarray(x0, dtype=np.float64).copy()
    z = np.zeros(m, dtype=np.float64) if z0 is None else np.asarray(z0, dtype=np.float64).copy()
    y = np.zeros(m, dtype=np.float64) if y0 is None else np.asarray(y0, dtype=np.float64).copy()

    converged = False
    iters_done = 0
    prim_res = float("inf")
    dual_res = float("inf")

    for it in range(1, max_iter + 1):
        iters_done = it
        rhs = sigma * x - c + a_csr.T @ (rho_vec * z - y)
        x_tilde = cho_solve(k_fac, rhs, check_finite=False)
        z_tilde = a_csr @ x_tilde

        x = alpha * x_tilde + (1.0 - alpha) * x
        z_hat = alpha * z_tilde + (1.0 - alpha) * z
        z_new = np.clip(z_hat + inv_rho_vec * y, l_bound, u_bound)
        y = y + rho_vec * (z_hat - z_new)
        z = z_new

        if it % check_interval == 0 or it == max_iter:
            ax = a_csr @ x
            prim_res = float(np.max(np.abs(ax - z))) if m > 0 else 0.0
            max_ax = float(np.max(np.abs(ax))) if m > 0 else 0.0
            max_z = float(np.max(np.abs(z))) if m > 0 else 0.0

            aty = a_csr.T @ y
            qx = q_diag * x
            dual_res = float(np.max(np.abs(qx + c + aty)))
            max_qx = float(np.max(np.abs(qx)))
            max_c = float(np.max(np.abs(c)))
            max_aty = float(np.max(np.abs(aty)))

            eps_p = eps_abs + eps_rel * max(max_ax, max_z)
            eps_d = eps_abs + eps_rel * max(max_qx, max_c, max_aty)

            if prim_res <= eps_p and dual_res <= eps_d:
                converged = True
                break

            if it % (check_interval * 8) == 0 and it < max_iter - check_interval:
                p_norm = prim_res / (max(max_ax, max_z) + 1e-12)
                d_norm = dual_res / (max(max_qx, max_c, max_aty) + 1e-12)
                if p_norm > 1e-12 and d_norm > 1e-12:
                    ratio = float(np.sqrt(p_norm / d_norm))
                    if ratio > 2.5 or ratio < 0.4:
                        new_rho = float(np.clip(cur_rho * ratio, 1e-4, 1e4))
                        if abs(new_rho - cur_rho) / cur_rho > 0.25:
                            cur_rho = new_rho
                            rho_vec = np.where(is_eq, cur_rho * eq_rho_scale, cur_rho)
                            inv_rho_vec = 1.0 / rho_vec
                            k_fac = factorize()
                            refactor_count += 1

    obj = float(0.5 * np.dot(q_diag, x * x) + np.dot(c, x))
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    return {
        "x": x,
        "z": z,
        "y": y,
        "objective": obj,
        "converged": converged,
        "iterations": iters_done,
        "prim_res": prim_res,
        "dual_res": dual_res,
        "elapsed_ms": elapsed_ms,
        "refactorizations": refactor_count,
    }


def solve_admm_qp(
    q_diag: np.ndarray,
    c: np.ndarray,
    a_csr: sparse.csr_matrix,
    l_bound: np.ndarray,
    u_bound: np.ndarray,
    use_cpp: bool = True,
    **kwargs: Any,
) -> dict[str, Any]:
    """Dispatch convex QP/DC-OPF solve to C++17 ADMM core or Python oracle."""
    a_csr = a_csr.tocsr()
    if use_cpp and CPP_AVAILABLE:
        return _grid_core.solve_admm_qp_cpp(
            np.asarray(q_diag, dtype=np.float64),
            np.asarray(c, dtype=np.float64),
            a_csr.data.astype(np.float64, copy=False),
            a_csr.indices.astype(np.int32, copy=False),
            a_csr.indptr.astype(np.int32, copy=False),
            np.asarray(l_bound, dtype=np.float64),
            np.asarray(u_bound, dtype=np.float64),
            **kwargs,
        )
    return solve_admm_qp_python(q_diag, c, a_csr, l_bound, u_bound, **kwargs)


def build_single_hour_dcopf_qp(
    net: GridNetwork,
    sens: GridSensitivity,
    load_bus: np.ndarray,
    ren_avail: np.ndarray,
    use_quadratic: bool = True,
) -> dict[str, Any]:
    """Build standard QP/LP matrices (q_diag, c, A_csr, l, u) for single-hour DC-OPF.

    Decision vector x = [g (G), curt (R), shed (N_load_buses)] where only buses with
    load_bus > 0 have load shedding variables (keeps dimension compact).
    """
    n_g = net.n_gens
    n_r = net.n_ren
    load_buses = np.where(load_bus > 1e-9)[0]
    n_s = int(load_buses.shape[0])
    n_vars = n_g + n_r + n_s

    q_diag = np.zeros(n_vars, dtype=np.float64)
    c = np.zeros(n_vars, dtype=np.float64)
    if use_quadratic:
        q_diag[:n_g] = net.gen_quad
    c[:n_g] = net.gen_cost
    c[n_g : n_g + n_r] = net.curt_penalty
    c[n_g + n_r :] = net.voll

    # Net exogenous nodal injection: +ren_avail - load_bus
    p_exo = -load_bus.copy()
    for r in range(n_r):
        p_exo[net.ren_bus[r]] += ren_avail[r]

    rows: list[int] = []
    cols: list[int] = []
    vals: list[float] = []
    l_list: list[float] = []
    u_list: list[float] = []
    row_idx = 0

    # Row 0: System power balance sum(g) - sum(curt) + sum(shed) = -sum(p_exo)
    for g in range(n_g):
        rows.append(row_idx); cols.append(g); vals.append(1.0)
    for r in range(n_r):
        rows.append(row_idx); cols.append(n_g + r); vals.append(-1.0)
    for s in range(n_s):
        rows.append(row_idx); cols.append(n_g + n_r + s); vals.append(1.0)
    rhs_bal = float(-np.sum(p_exo))
    l_list.append(rhs_bal)
    u_list.append(rhs_bal)
    row_idx += 1

    # Rows 1..L: Line thermal limits  -rate_normal - PTDF@p_exo <= PTDF@p_var <= rate_normal - PTDF@p_exo
    line_row_start = row_idx
    f_exo = sens.ptdf @ p_exo
    for ell in range(net.n_lines):
        for g in range(n_g):
            v = float(sens.ptdf[ell, net.gen_bus[g]])
            if abs(v) > 1e-12:
                rows.append(row_idx); cols.append(g); vals.append(v)
        for r in range(n_r):
            v = float(-sens.ptdf[ell, net.ren_bus[r]])
            if abs(v) > 1e-12:
                rows.append(row_idx); cols.append(n_g + r); vals.append(v)
        for s in range(n_s):
            v = float(sens.ptdf[ell, load_buses[s]])
            if abs(v) > 1e-12:
                rows.append(row_idx); cols.append(n_g + n_r + s); vals.append(v)
        l_list.append(float(-net.rate_normal[ell] - f_exo[ell]))
        u_list.append(float(net.rate_normal[ell] - f_exo[ell]))
        row_idx += 1

    # Variable box bounds as identity rows
    box_row_start = row_idx
    for g in range(n_g):
        rows.append(row_idx); cols.append(g); vals.append(1.0)
        l_list.append(float(net.gen_pmin[g]))
        u_list.append(float(net.gen_pmax[g]))
        row_idx += 1
    for r in range(n_r):
        rows.append(row_idx); cols.append(n_g + r); vals.append(1.0)
        l_list.append(0.0)
        u_list.append(float(ren_avail[r]))
        row_idx += 1
    for s in range(n_s):
        rows.append(row_idx); cols.append(n_g + n_r + s); vals.append(1.0)
        l_list.append(0.0)
        u_list.append(float(load_bus[load_buses[s]]))
        row_idx += 1

    a_csr = sparse.csr_matrix((vals, (rows, cols)), shape=(row_idx, n_vars), dtype=np.float64)
    return {
        "q_diag": q_diag,
        "c": c,
        "a_csr": a_csr,
        "l": np.array(l_list, dtype=np.float64),
        "u": np.array(u_list, dtype=np.float64),
        "n_g": n_g,
        "n_r": n_r,
        "n_s": n_s,
        "load_buses": load_buses,
        "p_exo": p_exo,
        "line_row_start": line_row_start,
        "box_row_start": box_row_start,
    }


def extract_lmp_from_admm(
    sens: GridSensitivity,
    y_dual: np.ndarray,
    line_row_start: int,
) -> np.ndarray:
    """Compute exact nodal LMPs from ADMM dual vector y.

    In min c^T x s.t. l <= Ax <= u, KKT stationarity is c + A^T y = 0.
    For power balance sum(g) = load (row 0), lambda_energy = -y[0].
    For line flow l <= PTDF @ p <= u, mu_line = y[line_row] (positive at upper limit, negative at lower).
    Therefore LMP_n = lambda_energy - sum_ell PTDF_{ell, n} * mu_line_ell.
    """
    lambda_energy = -float(y_dual[0])
    mu_lines = y_dual[line_row_start : line_row_start + sens.ptdf.shape[0]]
    return lambda_energy - sens.ptdf.T @ mu_lines


def solve_single_hour_dcopf_highs(
    net: GridNetwork,
    sens: GridSensitivity,
    load_bus: np.ndarray,
    ren_avail: np.ndarray,
) -> dict[str, Any]:
    """Solve exact linear single-hour DC-OPF via SciPy/HiGHS for direct ADMM parity benchmarking."""
    t0 = time.perf_counter()
    prob = build_single_hour_dcopf_qp(net, sens, load_bus, ren_avail, use_quadratic=False)
    a_csr = prob["a_csr"]
    n_g, n_r, n_s = prob["n_g"], prob["n_r"], prob["n_s"]
    n_lines = net.n_lines
    ls = prob["line_row_start"]

    # Power balance equality
    a_eq = a_csr[0:1, :]
    b_eq = prob["l"][0:1]

    # Line flow two-sided inequalities: f <= u  and  -f <= -l
    a_line = a_csr[ls : ls + n_lines, :]
    a_ub = sparse.vstack([a_line, -a_line], format="csr")
    b_ub = np.concatenate([prob["u"][ls : ls + n_lines], -prob["l"][ls : ls + n_lines]])

    # Box bounds from last n_vars rows
    bs = prob["box_row_start"]
    bounds = list(zip(prob["l"][bs:], prob["u"][bs:]))

    res = linprog(
        c=prob["c"],
        A_ub=a_ub,
        b_ub=b_ub,
        A_eq=a_eq,
        b_eq=b_eq,
        bounds=bounds,
        method="highs",
    )
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    if not res.success:
        raise RuntimeError(f"HiGHS single-hour DC-OPF failed: {res.message}")

    # Extract exact LMP from HiGHS marginals
    # SciPy HiGHS convention: eq marginal = d(obj)/d(b_eq) = +lambda_energy
    # ub marginal <= 0 for active upper bound: mu_pos = -marg_pos >= 0, mu_neg = -marg_neg >= 0
    lambda_energy = float(res.eqlin.marginals[0])
    marg_ub = res.ineqlin.marginals
    mu_pos = -marg_ub[:n_lines]
    mu_neg = -marg_ub[n_lines:]
    lmp = lambda_energy - sens.ptdf.T @ (mu_pos - mu_neg)

    return {
        "x": res.x,
        "objective": float(res.fun),
        "lmp": lmp,
        "lambda_energy": lambda_energy,
        "mu_net": mu_pos - mu_neg,
        "elapsed_ms": elapsed_ms,
    }
