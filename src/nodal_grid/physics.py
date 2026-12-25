"""DC power flow physics: exact PTDF, Sherman-Morrison LODF, and N-1 contingency screening."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any
import numpy as np

from .networks import GridNetwork

try:
    from . import _grid_core  # type: ignore[attr-defined]
    CPP_AVAILABLE = True
except ImportError:
    _grid_core = None
    CPP_AVAILABLE = False


@dataclass(frozen=True)
class GridSensitivity:
    """Precomputed DC power flow sensitivity matrices."""

    ptdf: np.ndarray        # float64 (L, N)
    lodf: np.ndarray        # float64 (L, L)
    is_bridge: np.ndarray   # bool (L,)


def compute_ptdf_lodf_python(
    n_buses: int,
    from_bus: np.ndarray,
    to_bus: np.ndarray,
    reactance: np.ndarray,
    slack_bus: int = 0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Pure Python/NumPy reference oracle for exact PTDF, LODF, and bridge detection."""
    fb = np.asarray(from_bus, dtype=np.int32)
    tb = np.asarray(to_bus, dtype=np.int32)
    x_react = np.asarray(reactance, dtype=np.float64)
    n_lines = fb.shape[0]

    b_line = 1.0 / x_react
    # Branch-bus incidence matrix A: (L, N)
    a_inc = np.zeros((n_lines, n_buses), dtype=np.float64)
    line_idx = np.arange(n_lines)
    a_inc[line_idx, fb] = 1.0
    a_inc[line_idx, tb] = -1.0

    b_f = b_line[:, None] * a_inc
    b_bus = a_inc.T @ b_f

    keep = [i for i in range(n_buses) if i != slack_bus]
    b_red = b_bus[np.ix_(keep, keep)]
    x_red = np.linalg.inv(b_red)

    x_full = np.zeros((n_buses, n_buses), dtype=np.float64)
    x_full[np.ix_(keep, keep)] = x_red

    ptdf = b_f @ x_full

    # Branch-to-branch sensitivity phi[l, k] = ptdf[l, u_k] - ptdf[l, v_k]
    phi = ptdf[:, fb] - ptdf[:, tb]
    diag_phi = np.diag(phi)
    denom = 1.0 - diag_phi
    is_bridge = denom <= 1e-7

    lodf = np.zeros((n_lines, n_lines), dtype=np.float64)
    non_bridge = ~is_bridge
    lodf[:, non_bridge] = phi[:, non_bridge] / denom[None, non_bridge]
    np.fill_diagonal(lodf, -1.0)
    return ptdf, lodf, is_bridge


def compute_ptdf_lodf(net: GridNetwork, use_cpp: bool = True) -> GridSensitivity:
    """Compute exact PTDF, LODF, and bridge mask (uses C++17 core when available)."""
    if use_cpp and CPP_AVAILABLE:
        ptdf, lodf, is_bridge = _grid_core.compute_ptdf_lodf_cpp(
            net.n_buses, net.from_bus, net.to_bus, net.reactance, net.slack_bus
        )
    else:
        ptdf, lodf, is_bridge = compute_ptdf_lodf_python(
            net.n_buses, net.from_bus, net.to_bus, net.reactance, net.slack_bus
        )
    return GridSensitivity(ptdf=ptdf, lodf=lodf, is_bridge=is_bridge)


def screen_n1_contingencies_python(
    flows: np.ndarray,
    lodf: np.ndarray,
    emerg_limits: np.ndarray,
    is_bridge: np.ndarray,
    tol: float = 1e-4,
    max_cuts: int = 256,
) -> dict[str, Any]:
    """Pure Python/NumPy reference oracle for N-1 contingency violation screening."""
    f = np.asarray(flows, dtype=np.float64)
    m_count, n_lines = f.shape
    viols: list[tuple[float, int, int, int, int]] = []
    max_viol = 0.0
    total_viols = 0

    for m in range(m_count):
        f_row = f[m]
        for k in range(n_lines):
            if is_bridge[k]:
                continue
            fk = f_row[k]
            if abs(fk) < 1e-9:
                continue
            post = f_row + lodf[:, k] * fk
            post[k] = 0.0
            abs_post = np.abs(post)
            v = abs_post - emerg_limits
            bad = np.where(v > tol)[0]
            for l_idx in bad:
                l_int = int(l_idx)
                if l_int == k:
                    continue
                val = float(v[l_int])
                total_viols += 1
                if val > max_viol:
                    max_viol = val
                sgn = 1 if post[l_int] >= 0.0 else -1
                viols.append((val, m, l_int, k, sgn))

    viols.sort(key=lambda t: (-t[0], t[1], t[2], t[3]))
    if max_cuts > 0 and len(viols) > max_cuts:
        viols = viols[:max_cuts]

    return {
        "m_idx": np.array([t[1] for t in viols], dtype=np.int32),
        "mon_line": np.array([t[2] for t in viols], dtype=np.int32),
        "out_line": np.array([t[3] for t in viols], dtype=np.int32),
        "sign": np.array([t[4] for t in viols], dtype=np.int32),
        "violation_mw": np.array([t[0] for t in viols], dtype=np.float64),
        "total_violations": int(total_viols),
        "max_violation_mw": float(max_viol),
    }


def screen_n1_contingencies(
    flows: np.ndarray,
    sens: GridSensitivity,
    emerg_limits: np.ndarray,
    tol: float = 1e-4,
    max_cuts: int = 256,
    use_cpp: bool = True,
) -> dict[str, Any]:
    """Screen all N-1 line outages across M flow states."""
    if use_cpp and CPP_AVAILABLE:
        return _grid_core.screen_n1_contingencies_cpp(
            flows, sens.lodf, emerg_limits, sens.is_bridge, tol, max_cuts
        )
    return screen_n1_contingencies_python(
        flows, sens.lodf, emerg_limits, sens.is_bridge, tol, max_cuts
    )


def verify_post_contingency_exact(
    net: GridNetwork,
    net_injections: np.ndarray,
    outage_line: int,
) -> np.ndarray:
    """Physically remove `outage_line` and solve DC power flow from scratch.

    Used to verify that Sherman-Morrison LODF post-contingency flows match exact
    refactored Kirchhoff laws to machine precision (~1e-10).
    """
    n_lines = net.n_lines
    mask = np.ones(n_lines, dtype=bool)
    mask[outage_line] = False

    ptdf_out, _, _ = compute_ptdf_lodf_python(
        net.n_buses,
        net.from_bus[mask],
        net.to_bus[mask],
        net.reactance[mask],
        net.slack_bus,
    )
    flows_remaining = ptdf_out @ np.asarray(net_injections, dtype=np.float64)
    full_flows = np.zeros(n_lines, dtype=np.float64)
    full_flows[mask] = flows_remaining
    return full_flows
