"""Chronological spatio-temporal electricity load, wind, solar, and outage simulator."""

from __future__ import annotations

from dataclasses import dataclass
import numpy as np

from .networks import GridNetwork


@dataclass
class MarketDataset:
    """Chronological daily panel of realized market states and day-ahead covariates.

    All arrays have leading dimension D (days) and H=24 (hours per day).
    """

    days: int
    hours: int
    # Realized quantities
    load_bus: np.ndarray      # (D, 24, N) realized bus loads (MW)
    ren_actual: np.ndarray    # (D, 24, R) realized available renewable generation (MW)
    # Day-ahead NWP / exogenous covariates (strictly available BEFORE day d starts)
    nwp_load_scale: np.ndarray  # (D, 24) day-ahead total load forecast (MW)
    nwp_ren: np.ndarray         # (D, 24, R) day-ahead NWP point forecast for each renewable zone (MW)
    day_of_week: np.ndarray     # (D,) int 0..6
    season_phase: np.ndarray    # (D,) float in [0, 2*pi)
    # Forced real-time N-1 line outage (-1 means no forced outage on that day)
    rt_outage_line: np.ndarray  # (D,) int32
    rt_outage_start: np.ndarray # (D,) int32 hour outage begins
    regime: str                 # "normal" or "stress"


def _spatial_corr_matrix(coords: np.ndarray, length_scale: float = 2.8) -> np.ndarray:
    """Positive-definite exponential spatial correlation matrix."""
    diff = coords[:, None, :] - coords[None, :, :]
    dist = np.sqrt(np.sum(diff * diff, axis=-1))
    corr = np.exp(-dist / length_scale)
    # Ensure strict positive definiteness
    corr = 0.96 * corr + 0.04 * np.eye(coords.shape[0])
    return corr


def _diurnal_load_curve() -> np.ndarray:
    """Realistic 24-hour normalized load profile with morning ramp and evening peak."""
    h = np.arange(24, dtype=np.float64)
    curve = (
        0.66
        + 0.14 * np.exp(-0.5 * ((h - 9.5) / 2.6) ** 2)
        + 0.29 * np.exp(-0.5 * ((h - 18.5) / 3.0) ** 2)
        - 0.06 * np.exp(-0.5 * ((h - 3.5) / 2.2) ** 2)
    )
    return curve / float(np.max(curve))


def _clear_sky_solar_curve() -> np.ndarray:
    """Normalized clear-sky solar irradiance curve across 24 hours."""
    h = np.arange(24, dtype=np.float64)
    val = np.maximum(0.0, np.sin(np.pi * (h - 5.5) / 13.5))
    val[(h < 6) | (h > 19)] = 0.0
    return val ** 1.25


def _wind_power_curve(wind_speed: np.ndarray) -> np.ndarray:
    """Nonlinear turbine capacity factor curve mapping wind speed (m/s) -> [0, 1]."""
    # Cut-in ~3 m/s, rated ~12.5 m/s, smooth logistic ramp
    cf = 1.0 / (1.0 + np.exp(-0.68 * (wind_speed - 7.6)))
    cf = np.where(wind_speed < 2.2, 0.0, cf)
    # Mild high-wind cut-out risk above 22 m/s
    cf = np.where(wind_speed > 22.0, cf * np.maximum(0.0, 1.0 - 0.25 * (wind_speed - 22.0)), cf)
    return np.clip(cf, 0.0, 1.0)


def simulate_market_panel(
    net: GridNetwork,
    n_days: int = 120,
    seed: int = 42,
    stress_eval_start: int | None = None,
    stress_mode: bool = False,
    non_bridge_candidates: np.ndarray | None = None,
) -> MarketDataset:
    """Simulate a strictly chronological multi-day panel of load, wind, solar, and NWP covariates.

    When `stress_mode=True` and `stress_eval_start` is provided, days >= stress_eval_start
    experience correlated evening wind-ramp collapses (Dunkelflaute), elevated demand spikes,
    and occasional forced real-time N-1 corridor outages (representing severe winter/storm tail).
    Historical days < stress_eval_start remain strictly normal so forecasters cannot peek at
    the future regime shift.
    """
    rng = np.random.default_rng(seed)
    n_buses = net.n_buses
    n_ren = net.n_ren
    hours = 24

    diurnal = _diurnal_load_curve()
    solar_base = _clear_sky_solar_curve()

    # Spatial correlation across renewable zones
    ren_coords = net.bus_xy[net.ren_bus]
    ren_corr = _spatial_corr_matrix(ren_coords, length_scale=3.2)
    ren_chol = np.linalg.cholesky(ren_corr)

    # Spatial correlation across bus load deviations
    bus_corr = _spatial_corr_matrix(net.bus_xy, length_scale=2.5)
    bus_chol = np.linalg.cholesky(bus_corr)

    load_bus = np.zeros((n_days, hours, n_buses), dtype=np.float64)
    ren_actual = np.zeros((n_days, hours, n_ren), dtype=np.float64)
    nwp_load_scale = np.zeros((n_days, hours), dtype=np.float64)
    nwp_ren = np.zeros((n_days, hours, n_ren), dtype=np.float64)
    day_of_week = np.arange(n_days, dtype=np.int32) % 7
    season_phase = (2.0 * np.pi * np.arange(n_days, dtype=np.float64)) / 365.0
    rt_outage_line = np.full(n_days, -1, dtype=np.int32)
    rt_outage_start = np.full(n_days, 14, dtype=np.int32)

    # Latent persistent weather states across days (strictly causal AR(1))
    wind_state = np.full(n_ren, 8.2, dtype=np.float64)
    cloud_state = np.full(n_ren, 0.22, dtype=np.float64)
    temp_state = 0.0

    # High-impact non-bridge transmission lines for realistic forced N-1 contingencies
    if non_bridge_candidates is None or len(non_bridge_candidates) == 0:
        # Classic IEEE-30 major meshed corridors (0-indexed): (1-2), (2-5), (4-6), (6-8), (12-15), (22-24)
        outage_pool = np.array([0, 4, 6, 9, 17, 30], dtype=np.int32)
        outage_pool = outage_pool[outage_pool < net.n_lines]
    else:
        outage_pool = np.asarray(non_bridge_candidates, dtype=np.int32)

    base_total = float(net.base_load.sum())
    bus_share = net.base_load / base_total

    for d in range(n_days):
        is_stress_day = bool(stress_mode and stress_eval_start is not None and d >= stress_eval_start)
        weekend_mult = 0.91 if day_of_week[d] >= 5 else 1.00
        season_mult = 1.0 + 0.08 * np.cos(season_phase[d] - 0.5)

        # Daily weather macro anomaly
        temp_state = 0.65 * temp_state + rng.normal(0.0, 0.032)
        if is_stress_day:
            # Cold/heat snap demand surge (+8% to +16% surprise over NWP baseline)
            stress_load_boost = rng.uniform(0.07, 0.14)
        else:
            stress_load_boost = 0.0

        # Forecasted day-ahead macro trajectory (available before hour 0)
        nwp_wind_day = np.zeros((hours, n_ren), dtype=np.float64)
        nwp_cloud_day = np.zeros((hours, n_ren), dtype=np.float64)
        wind_nwp_cur = wind_state.copy()
        cloud_nwp_cur = cloud_state.copy()

        # Realized hourly forecast error AR(1) (grows with lead-time hour h, correlated across zones!)
        err_load = 0.0
        err_ren = np.zeros(n_ren, dtype=np.float64)

        # In stress regime, a correlated evening wind collapse strikes around hours 14..21
        collapse_hour = int(rng.integers(13, 18)) if is_stress_day else 99
        collapse_depth = float(rng.uniform(4.2, 6.8)) if is_stress_day else 0.0

        # Occasional real-time N-1 line trip: 12% of normal days, 45% of stress days
        outage_prob = 0.45 if is_stress_day else 0.12
        if len(outage_pool) > 0 and rng.random() < outage_prob:
            rt_outage_line[d] = int(rng.choice(outage_pool))
            rt_outage_start[d] = int(rng.integers(12, 19))

        for h in range(hours):
            # 1. NWP baseline evolution (smooth diurnal synoptic signal)
            wind_mean = 8.4 + 1.1 * np.sin(2.0 * np.pi * (h - 2) / 24.0)
            z_syn = ren_chol @ rng.normal(0.0, 1.0, size=n_ren)
            wind_nwp_cur = 0.84 * wind_nwp_cur + 0.16 * wind_mean + 0.55 * z_syn
            wind_nwp_cur = np.clip(wind_nwp_cur, 1.0, 20.0)
            nwp_wind_day[h] = wind_nwp_cur

            z_cld = ren_chol @ rng.normal(0.0, 1.0, size=n_ren)
            cloud_nwp_cur = np.clip(0.80 * cloud_nwp_cur + 0.20 * 0.25 + 0.08 * z_cld, 0.0, 0.90)
            nwp_cloud_day[h] = cloud_nwp_cur

            # NWP total load forecast
            nwp_tot_h = base_total * diurnal[h] * weekend_mult * season_mult * (1.0 + temp_state)
            nwp_load_scale[d, h] = nwp_tot_h

            # 2. Realized forecast error with temporal persistence & spatial correlation
            lead_scale = 0.65 + 0.55 * (h / 23.0)
            # Heavy-tailed Student-t(5) shock for weather realism
            t_scale = np.sqrt(5.0 / rng.chisquare(5.0))
            err_load = 0.72 * err_load + 0.022 * lead_scale * t_scale * rng.normal()
            real_load_mult = 1.0 + err_load + (stress_load_boost if h >= 13 else 0.4 * stress_load_boost)
            real_tot_h = max(0.35 * base_total, nwp_tot_h * real_load_mult)

            # Spatially correlated bus-level load share perturbation
            bus_noise = 0.035 * (bus_chol @ rng.normal(0.0, 1.0, size=n_buses))
            shares = np.maximum(0.0, bus_share * (1.0 + bus_noise))
            shares = shares / float(shares.sum())
            load_bus[d, h] = real_tot_h * shares

            # Realized spatially correlated renewable forecast errors
            t_ren = np.sqrt(5.0 / rng.chisquare(5.0))
            shock_ren = ren_chol @ rng.normal(0.0, 1.0, size=n_ren)
            err_ren = 0.76 * err_ren + 0.72 * lead_scale * t_ren * shock_ren

            for r in range(n_ren):
                if net.ren_type[r] == "wind":
                    nwp_cf = float(_wind_power_curve(np.array([wind_nwp_cur[r]]))[0])
                    nwp_ren[d, h, r] = net.ren_cap[r] * nwp_cf
                    ramp_drop = collapse_depth if (is_stress_day and h >= collapse_hour) else 0.0
                    real_w = max(0.0, wind_nwp_cur[r] + err_ren[r] - ramp_drop)
                    real_cf = float(_wind_power_curve(np.array([real_w]))[0])
                    ren_actual[d, h, r] = net.ren_cap[r] * real_cf
                else:
                    nwp_cf = float(solar_base[h] * (1.0 - 0.75 * cloud_nwp_cur[r]))
                    nwp_ren[d, h, r] = net.ren_cap[r] * max(0.0, nwp_cf)
                    real_cld = float(np.clip(cloud_nwp_cur[r] + 0.08 * err_ren[r], 0.0, 0.96))
                    real_cf = float(solar_base[h] * (1.0 - 0.75 * real_cld))
                    ren_actual[d, h, r] = net.ren_cap[r] * max(0.0, real_cf)

        # Carry over end-of-day realized weather state into next day
        wind_state = np.clip(wind_nwp_cur + 0.4 * err_ren, 2.0, 18.0)
        cloud_state = np.clip(cloud_nwp_cur, 0.05, 0.85)

    return MarketDataset(
        days=n_days,
        hours=hours,
        load_bus=load_bus,
        ren_actual=ren_actual,
        nwp_load_scale=nwp_load_scale,
        nwp_ren=nwp_ren,
        day_of_week=day_of_week,
        season_phase=season_phase,
        rt_outage_line=rt_outage_line,
        rt_outage_start=rt_outage_start,
        regime="stress" if stress_mode else "normal",
    )
