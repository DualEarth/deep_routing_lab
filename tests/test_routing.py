import numpy as np
import pytest

from drl.overland_router import (
    DiffusiveWaveRouter,
    KinematicWaveRouter,
    ShallowWaterRouter,
    create_router,
)


@pytest.mark.parametrize(
    ("name", "expected_type"),
    [
        ("kinematic", KinematicWaveRouter),
        ("diffusive", DiffusiveWaveRouter),
        ("shallow_water", ShallowWaterRouter),
    ],
)
def test_router_factory(name, expected_type, small_config):
    _, config_path = small_config
    router = create_router(name, np.zeros((8, 8)), config_path)
    assert isinstance(router, expected_type)


@pytest.mark.parametrize(
    "router_type", [KinematicWaveRouter, DiffusiveWaveRouter, ShallowWaterRouter]
)
def test_one_output_per_timestep_and_nonnegative(router_type, small_config):
    _, config_path = small_config
    rain = np.full((3, 8, 8), 1.0e-5)
    router = router_type(np.zeros((8, 8)), config_path)
    result = router.run(rain, drain_steps=2)
    assert result.shape == (5, 8, 8)
    assert np.isfinite(result).all()
    assert np.all(result >= 0.0)


@pytest.mark.parametrize("router_type", [KinematicWaveRouter, DiffusiveWaveRouter])
def test_scalar_routers_are_directionally_symmetric(router_type, small_config):
    _, config_path = small_config
    east_falling = np.tile(np.linspace(1.0, 0.0, 9), (9, 1))
    west_falling = np.fliplr(east_falling)
    rain = np.zeros((1, 9, 9))
    rain[0, 4, 4] = 1.0e-3
    east = router_type(east_falling, config_path).run(rain, drain_steps=1)
    west = router_type(west_falling, config_path).run(rain, drain_steps=1)
    np.testing.assert_allclose(east, np.flip(west, axis=2), atol=1.0e-12)


def test_saint_venant_preserves_flat_still_water(small_config):
    _, config_path = small_config
    router = ShallowWaterRouter(np.zeros((8, 8)), config_path)
    router.state[0] = 0.02
    before = router.state.copy()
    router.step(np.zeros((8, 8)))
    np.testing.assert_allclose(router.state, before, atol=1.0e-12)


@pytest.mark.parametrize(
    "router_type", [KinematicWaveRouter, DiffusiveWaveRouter, ShallowWaterRouter]
)
def test_closed_domain_accounts_for_rainfall_volume(router_type, small_config):
    config, config_path = small_config
    rain = np.full((8, 8), 1.0e-5)
    router = router_type(np.zeros((8, 8)), config_path)
    depth = router.step(rain)
    expected_depth_sum = rain.sum() * config["routing"]["dt"]
    assert depth.sum() == pytest.approx(expected_depth_sum, rel=1.0e-10)
