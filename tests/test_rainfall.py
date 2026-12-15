import numpy as np
import pytest
import yaml

from drl.rain_generator import DIRECTIONS_8, RainfallSimulator


@pytest.mark.parametrize("storm_shape", ["blob", "flat"])
def test_seeded_storm_shapes_travel_in_eight_directions(storm_shape, small_config):
    config, config_path = small_config
    config["rainfall"]["storm_shape"] = storm_shape
    config_path.write_text(yaml.safe_dump(config), encoding="utf-8")
    dem = np.zeros((20, 24))

    storms = RainfallSimulator(config_path, seed=8).generate_all_directions(dem)
    repeated = RainfallSimulator(config_path, seed=8).generate_all_directions(dem)
    assert set(storms) == set(DIRECTIONS_8)
    for name, storm in storms.items():
        np.testing.assert_array_equal(storm, repeated[name])
        assert np.isfinite(storm).all()
        assert np.all(storm.max(axis=(1, 2)) > 0)
        assert storm.min() >= 0
        assert storm.max() <= config["rainfall"]["intensity_range"][1]

    northwest = storms["northwest"]
    assert np.unravel_index(northwest[0].argmax(), dem.shape)[0] < dem.shape[0] // 2
    assert np.unravel_index(northwest[-1].argmax(), dem.shape) == (19, 23)
