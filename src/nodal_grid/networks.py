"""Canonical IEEE 30-bus power network and scalable meshed transmission grid generator."""

from __future__ import annotations

from dataclasses import dataclass
import numpy as np


@dataclass(frozen=True)
class GridNetwork:
    """DC Optimal Power Flow network specification (0-indexed buses)."""

    name: str
    n_buses: int
    slack_bus: int
    # Branches (length L)
    from_bus: np.ndarray        # int32 (L,)
    to_bus: np.ndarray          # int32 (L,)
    reactance: np.ndarray       # float64 (L,) p.u.
    rate_normal: np.ndarray     # float64 (L,) MW normal thermal limit
    rate_emerg: np.ndarray      # float64 (L,) MW emergency N-1 thermal limit
    # Thermal generators (length G)
    gen_bus: np.ndarray         # int32 (G,)
    gen_pmin: np.ndarray        # float64 (G,) MW
    gen_pmax: np.ndarray        # float64 (G,) MW
    gen_cost: np.ndarray        # float64 (G,) $/MWh linear DA marginal cost
    gen_quad: np.ndarray        # float64 (G,) $/MWh^2 small quadratic term (for QP benchmarks)
    gen_ramp: np.ndarray        # float64 (G,) MW/h intertemporal ramp limit
    gen_rt_flex: np.ndarray     # float64 (G,) fraction of pmax adjustable in RT from DA schedule
    # Renewable zones (length R)
    ren_bus: np.ndarray         # int32 (R,)
    ren_type: tuple[str, ...]   # "wind" or "solar"
    ren_cap: np.ndarray         # float64 (R,) MW nameplate capacity
    # Utility-scale BESS storage units (length B)
    bess_bus: np.ndarray        # int32 (B,)
    bess_pmax: np.ndarray       # float64 (B,) MW charge/discharge power limit
    bess_emax: np.ndarray       # float64 (B,) MWh energy capacity
    bess_eta_c: np.ndarray      # float64 (B,) charge efficiency
    bess_eta_d: np.ndarray      # float64 (B,) discharge efficiency
    bess_e0_frac: np.ndarray    # float64 (B,) initial & terminal min SoC fraction
    # Base bus load shares & 2D bus coordinates (length N)
    base_load: np.ndarray       # float64 (N,) MW nominal peak load per bus
    bus_xy: np.ndarray          # float64 (N, 2) spatial coordinates for weather & plotting
    # Market penalty parameters
    voll: float = 2500.0        # Value of Lost Load ($/MWh)
    curt_penalty: float = 10.0  # Renewable curtailment spill cost ($/MWh)
    rt_up_mult: float = 1.35    # Real-time upward balancing cost multiplier
    rt_dn_mult: float = 0.70    # Real-time downward balancing credit multiplier

    @property
    def n_lines(self) -> int:
        return int(self.from_bus.shape[0])

    @property
    def n_gens(self) -> int:
        return int(self.gen_bus.shape[0])

    @property
    def n_ren(self) -> int:
        return int(self.ren_bus.shape[0])

    @property
    def n_bess(self) -> int:
        return int(self.bess_bus.shape[0])

    def with_scaled_limits(self, factor: float, emerg_mult: float = 1.15) -> "GridNetwork":
        """Return a copy with transmission thermal limits scaled by factor."""
        rn = self.rate_normal * float(factor)
        re = rn * float(emerg_mult)
        return GridNetwork(
            name=f"{self.name}_lim{factor:.2f}",
            n_buses=self.n_buses,
            slack_bus=self.slack_bus,
            from_bus=self.from_bus.copy(),
            to_bus=self.to_bus.copy(),
            reactance=self.reactance.copy(),
            rate_normal=rn,
            rate_emerg=re,
            gen_bus=self.gen_bus.copy(),
            gen_pmin=self.gen_pmin.copy(),
            gen_pmax=self.gen_pmax.copy(),
            gen_cost=self.gen_cost.copy(),
            gen_quad=self.gen_quad.copy(),
            gen_ramp=self.gen_ramp.copy(),
            gen_rt_flex=self.gen_rt_flex.copy(),
            ren_bus=self.ren_bus.copy(),
            ren_type=self.ren_type,
            ren_cap=self.ren_cap.copy(),
            bess_bus=self.bess_bus.copy(),
            bess_pmax=self.bess_pmax.copy(),
            bess_emax=self.bess_emax.copy(),
            bess_eta_c=self.bess_eta_c.copy(),
            bess_eta_d=self.bess_eta_d.copy(),
            bess_e0_frac=self.bess_e0_frac.copy(),
            base_load=self.base_load.copy(),
            bus_xy=self.bus_xy.copy(),
            voll=self.voll,
            curt_penalty=self.curt_penalty,
            rt_up_mult=self.rt_up_mult,
            rt_dn_mult=self.rt_dn_mult,
        )

    def without_bess(self) -> "GridNetwork":
        """Return an identical network with zero BESS capacity (for ablation)."""
        return GridNetwork(
            name=f"{self.name}_nobess",
            n_buses=self.n_buses,
            slack_bus=self.slack_bus,
            from_bus=self.from_bus.copy(),
            to_bus=self.to_bus.copy(),
            reactance=self.reactance.copy(),
            rate_normal=self.rate_normal.copy(),
            rate_emerg=self.rate_emerg.copy(),
            gen_bus=self.gen_bus.copy(),
            gen_pmin=self.gen_pmin.copy(),
            gen_pmax=self.gen_pmax.copy(),
            gen_cost=self.gen_cost.copy(),
            gen_quad=self.gen_quad.copy(),
            gen_ramp=self.gen_ramp.copy(),
            gen_rt_flex=self.gen_rt_flex.copy(),
            ren_bus=self.ren_bus.copy(),
            ren_type=self.ren_type,
            ren_cap=self.ren_cap.copy(),
            bess_bus=self.bess_bus.copy(),
            bess_pmax=np.zeros_like(self.bess_pmax),
            bess_emax=np.zeros_like(self.bess_emax),
            bess_eta_c=self.bess_eta_c.copy(),
            bess_eta_d=self.bess_eta_d.copy(),
            bess_e0_frac=self.bess_e0_frac.copy(),
            base_load=self.base_load.copy(),
            bus_xy=self.bus_xy.copy(),
            voll=self.voll,
            curt_penalty=self.curt_penalty,
            rt_up_mult=self.rt_up_mult,
            rt_dn_mult=self.rt_dn_mult,
        )


def build_ieee30_network() -> GridNetwork:
    """Canonical IEEE 30-bus system (Alsac & Stott 1974 / MATPOWER case30 topology).

    Includes 30 buses, 41 transmission branches with published reactances & thermal ratings,
    6 thermal generators spanning baseload/mid-merit/peaker merit order, 4 renewable zones
    (2 wind + 2 solar), and 3 utility-scale BESS installations at strategic corridors.
    """
    # Exact MATPOWER case30 branch list: (from_1idx, to_1idx, reactance_pu, rate_a_mw)
    # Thermal ratings reflect classic case30 congested corridors (lines 1-2, 2-5, 4-6, 6-8, 22-24, etc.)
    branches = [
        (1, 2, 0.06, 130.0),
        (1, 3, 0.19, 130.0),
        (2, 4, 0.17, 65.0),
        (3, 4, 0.04, 130.0),
        (2, 5, 0.20, 115.0),
        (2, 6, 0.18, 65.0),
        (4, 6, 0.04, 85.0),
        (5, 7, 0.12, 70.0),
        (6, 7, 0.08, 120.0),
        (6, 8, 0.04, 38.0),
        (6, 9, 0.21, 65.0),
        (6, 10, 0.56, 36.0),
        (9, 11, 0.21, 65.0),
        (9, 10, 0.11, 65.0),
        (4, 12, 0.26, 65.0),
        (12, 13, 0.14, 65.0),
        (12, 14, 0.26, 36.0),
        (12, 15, 0.13, 38.0),
        (12, 16, 0.20, 36.0),
        (14, 15, 0.20, 24.0),
        (16, 17, 0.19, 24.0),
        (15, 18, 0.22, 24.0),
        (18, 19, 0.13, 24.0),
        (19, 20, 0.07, 32.0),
        (10, 20, 0.21, 36.0),
        (10, 17, 0.08, 36.0),
        (10, 21, 0.07, 38.0),
        (10, 22, 0.15, 36.0),
        (21, 22, 0.02, 38.0),
        (15, 23, 0.20, 28.0),
        (22, 24, 0.18, 28.0),
        (23, 24, 0.27, 28.0),
        (24, 25, 0.33, 28.0),
        (25, 26, 0.38, 24.0),
        (25, 27, 0.21, 28.0),
        (28, 27, 0.40, 65.0),
        (27, 29, 0.42, 24.0),
        (27, 30, 0.60, 24.0),
        (29, 30, 0.45, 24.0),
        (8, 28, 0.20, 38.0),
        (6, 28, 0.06, 38.0),
    ]

    from_bus = np.array([b[0] - 1 for b in branches], dtype=np.int32)
    to_bus = np.array([b[1] - 1 for b in branches], dtype=np.int32)
    reactance = np.array([b[2] for b in branches], dtype=np.float64)
    rate_normal = np.array([b[3] for b in branches], dtype=np.float64)
    rate_emerg = rate_normal * 1.15  # 15% short-term emergency thermal headroom

    # 6 thermal generators at MATPOWER case30 buses (1, 2, 13, 22, 23, 27 -> 0-idx)
    # Total thermal capacity = 395 MW vs ~283 MW nominal peak load (healthy reserve margin)
    gen_bus = np.array([0, 1, 12, 21, 22, 26], dtype=np.int32)
    gen_pmin = np.array([15.0, 10.0, 5.0, 5.0, 0.0, 0.0], dtype=np.float64)
    gen_pmax = np.array([115.0, 85.0, 60.0, 55.0, 40.0, 40.0], dtype=np.float64)
    gen_cost = np.array([24.0, 31.0, 44.0, 52.0, 74.0, 92.0], dtype=np.float64)
    gen_quad = np.array([0.020, 0.025, 0.035, 0.040, 0.060, 0.080], dtype=np.float64)
    gen_ramp = np.array([32.0, 28.0, 30.0, 28.0, 35.0, 38.0], dtype=np.float64)
    # Real-time redispatch flexibility around DA commitment:
    # Baseload units have tight RT adjustment; peakers flex widely to absorb wind ramps
    gen_rt_flex = np.array([0.15, 0.20, 0.35, 0.40, 0.70, 0.80], dtype=np.float64)

    # 4 Renewable zones (2 wind, 2 solar) totaling 135 MW nameplate (~48% of peak load)
    ren_bus = np.array([9, 23, 6, 18], dtype=np.int32)  # buses 10, 24 (wind), 7, 19 (solar)
    ren_type = ("wind", "wind", "solar", "solar")
    ren_cap = np.array([42.0, 38.0, 30.0, 25.0], dtype=np.float64)

    # 3 Utility-scale BESS installations at strategic load/renewable buses (5, 12, 24 -> 0-idx)
    bess_bus = np.array([4, 11, 23], dtype=np.int32)
    bess_pmax = np.array([22.0, 18.0, 18.0], dtype=np.float64)
    bess_emax = np.array([66.0, 54.0, 54.0], dtype=np.float64)
    bess_eta_c = np.array([0.92, 0.92, 0.92], dtype=np.float64)
    bess_eta_d = np.array([0.92, 0.92, 0.92], dtype=np.float64)
    bess_e0_frac = np.array([0.50, 0.50, 0.50], dtype=np.float64)

    # Canonical IEEE 30-bus nominal nodal loads (MW), total ~283.4 MW
    base_load = np.array([
        0.0, 21.7, 2.4, 7.6, 54.2, 0.0, 22.8, 30.0, 0.0, 5.8,
        0.0, 11.2, 0.0, 6.2, 8.2, 3.5, 9.0, 3.2, 9.5, 2.2,
        17.5, 0.0, 3.2, 8.7, 0.0, 3.5, 0.0, 0.0, 2.4, 10.6,
    ], dtype=np.float64)
    # Normalize slight adjustment so peak matches 280 MW cleanly
    base_load = base_load * (280.0 / float(base_load.sum()))

    # Clean planar layout coordinates for the 30 buses (matching classic IEEE 30-bus diagram)
    bus_xy = np.array([
        [0.0, 4.0], [1.4, 3.6], [0.4, 2.8], [1.5, 2.7], [3.2, 3.7],
        [2.6, 2.6], [3.8, 3.1], [3.8, 2.2], [3.0, 1.9], [3.5, 1.4],
        [2.4, 1.7], [1.5, 1.7], [0.5, 1.8], [0.8, 1.0], [1.6, 0.9],
        [2.2, 1.2], [2.9, 1.1], [1.8, 0.3], [2.5, 0.3], [3.1, 0.6],
        [3.9, 0.9], [4.3, 1.3], [2.4, -0.3], [3.7, 0.1], [4.4, 0.4],
        [4.9, 0.1], [4.8, 1.1], [4.1, 2.0], [5.4, 1.4], [5.5, 0.7],
    ], dtype=np.float64)

    return GridNetwork(
        name="IEEE-30",
        n_buses=30,
        slack_bus=0,
        from_bus=from_bus,
        to_bus=to_bus,
        reactance=reactance,
        rate_normal=rate_normal,
        rate_emerg=rate_emerg,
        gen_bus=gen_bus,
        gen_pmin=gen_pmin,
        gen_pmax=gen_pmax,
        gen_cost=gen_cost,
        gen_quad=gen_quad,
        gen_ramp=gen_ramp,
        gen_rt_flex=gen_rt_flex,
        ren_bus=ren_bus,
        ren_type=ren_type,
        ren_cap=ren_cap,
        bess_bus=bess_bus,
        bess_pmax=bess_pmax,
        bess_emax=bess_emax,
        bess_eta_c=bess_eta_c,
        bess_eta_d=bess_eta_d,
        bess_e0_frac=bess_e0_frac,
        base_load=base_load,
        bus_xy=bus_xy,
    )


def build_scalable_meshed_grid(n_buses: int, seed: int = 42) -> GridNetwork:
    """Build a 2-edge-connected meshed transmission grid of arbitrary size for scaling studies.

    Creates a planar grid-like backbone ring plus chordal transmission corridors (~1.6x lines
    per bus, matching real IEEE 57/118/300-bus line-to-bus ratios).
    """
    rng = np.random.default_rng(seed)
    n_cols = int(np.ceil(np.sqrt(n_buses)))
    n_rows = int(np.ceil(n_buses / n_cols))

    edges: set[tuple[int, int]] = set()
    bus_xy = np.zeros((n_buses, 2), dtype=np.float64)
    for b in range(n_buses):
        r, c = divmod(b, n_cols)
        bus_xy[b] = [float(c) + rng.uniform(-0.15, 0.15), float(r) + rng.uniform(-0.15, 0.15)]
        # Backbone ring guarantees 2-edge connectivity
        nxt = (b + 1) % n_buses
        edges.add((min(b, nxt), max(b, nxt)))
        # Grid neighbor links
        if c + 1 < n_cols and b + 1 < n_buses:
            edges.add((b, b + 1))
        if r + 1 < n_rows and b + n_cols < n_buses:
            edges.add((b, b + n_cols))

    # Add diagonal/chordal high-voltage corridors up to ~1.6 * n_buses lines
    target_lines = int(round(1.60 * n_buses))
    attempts = 0
    while len(edges) < target_lines and attempts < target_lines * 10:
        attempts += 1
        u = int(rng.integers(0, n_buses))
        step = int(rng.choice([2, 3, max(2, n_cols - 1), n_cols + 1]))
        v = (u + step) % n_buses
        if u != v:
            edges.add((min(u, v), max(u, v)))

    sorted_edges = sorted(edges)
    from_bus = np.array([e[0] for e in sorted_edges], dtype=np.int32)
    to_bus = np.array([e[1] for e in sorted_edges], dtype=np.int32)
    n_lines = len(sorted_edges)
    reactance = rng.uniform(0.04, 0.35, size=n_lines)
    rate_normal = rng.uniform(35.0, 120.0, size=n_lines)
    rate_emerg = rate_normal * 1.15

    n_gens = max(6, n_buses // 5)
    gen_bus = np.linspace(0, n_buses - 1, n_gens, dtype=np.int32)
    gen_pmin = np.zeros(n_gens, dtype=np.float64)
    gen_pmax = rng.uniform(45.0, 110.0, size=n_gens)
    gen_cost = np.sort(rng.uniform(22.0, 95.0, size=n_gens))
    gen_quad = rng.uniform(0.015, 0.070, size=n_gens)
    gen_ramp = gen_pmax * 0.45
    gen_rt_flex = np.linspace(0.18, 0.75, n_gens)

    n_ren = max(4, n_buses // 10)
    ren_bus = rng.choice(n_buses, size=n_ren, replace=False).astype(np.int32)
    ren_type = tuple("wind" if i % 2 == 0 else "solar" for i in range(n_ren))
    ren_cap = rng.uniform(20.0, 45.0, size=n_ren)

    n_bess = max(3, n_buses // 15)
    bess_bus = rng.choice(n_buses, size=n_bess, replace=False).astype(np.int32)
    bess_pmax = np.full(n_bess, 20.0)
    bess_emax = np.full(n_bess, 60.0)
    bess_eta_c = np.full(n_bess, 0.92)
    bess_eta_d = np.full(n_bess, 0.92)
    bess_e0_frac = np.full(n_bess, 0.50)

    total_cap = float(gen_pmax.sum())
    raw_load = rng.uniform(0.2, 1.8, size=n_buses)
    base_load = raw_load * (0.62 * total_cap / float(raw_load.sum()))

    return GridNetwork(
        name=f"Meshed-{n_buses}",
        n_buses=n_buses,
        slack_bus=0,
        from_bus=from_bus,
        to_bus=to_bus,
        reactance=reactance,
        rate_normal=rate_normal,
        rate_emerg=rate_emerg,
        gen_bus=gen_bus,
        gen_pmin=gen_pmin,
        gen_pmax=gen_pmax,
        gen_cost=gen_cost,
        gen_quad=gen_quad,
        gen_ramp=gen_ramp,
        gen_rt_flex=gen_rt_flex,
        ren_bus=ren_bus,
        ren_type=ren_type,
        ren_cap=ren_cap,
        bess_bus=bess_bus,
        bess_pmax=bess_pmax,
        bess_emax=bess_emax,
        bess_eta_c=bess_eta_c,
        bess_eta_d=bess_eta_d,
        bess_e0_frac=bess_e0_frac,
        base_load=base_load,
        bus_xy=bus_xy,
    )
