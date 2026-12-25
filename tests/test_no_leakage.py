"""Strict anti-leakage canary audit for the walk-forward probabilistic forecaster."""

from __future__ import annotations

from copy import deepcopy
import numpy as np

from nodal_grid.forecasting import CausalSpatioTemporalForecaster
from nodal_grid.networks import build_ieee30_network
from nodal_grid.simulator import simulate_market_panel


def test_forecaster_strict_zero_future_leakage_canary() -> None:
    """Canary perturbation test: mutating realized day d and all days > d must not alter day d forecast."""
    net = build_ieee30_network()
    ds_clean = simulate_market_panel(net, n_days=85, seed=101)
    target_day = 65

    for mode in ("copula", "independent"):
        fc = CausalSpatioTemporalForecaster(net, n_scenarios=16, mode=mode)
        bundle_clean = fc.forecast_day(ds_clean, day_idx=target_day, seed=7)

        # Adversarially poison ALL realized data on day >= target_day and ALL NWP covariates on day > target_day
        ds_poison = deepcopy(ds_clean)
        ds_poison.load_bus[target_day:] = 9999.0
        ds_poison.ren_actual[target_day:] = 8888.0
        ds_poison.nwp_load_scale[target_day + 1 :] = 7777.0
        ds_poison.nwp_ren[target_day + 1 :] = 6666.0
        ds_poison.rt_outage_line[target_day:] = 0

        bundle_poison = fc.forecast_day(ds_poison, day_idx=target_day, seed=7)

        assert np.array_equal(bundle_clean.point_load_bus, bundle_poison.point_load_bus)
        assert np.array_equal(bundle_clean.point_ren, bundle_poison.point_ren)
        assert np.array_equal(bundle_clean.scen_load_bus, bundle_poison.scen_load_bus)
        assert np.array_equal(bundle_clean.scen_ren, bundle_poison.scen_ren)
        assert np.array_equal(bundle_clean.net_load_std, bundle_poison.net_load_std)
        assert bundle_clean.conformal_scale == bundle_poison.conformal_scale
