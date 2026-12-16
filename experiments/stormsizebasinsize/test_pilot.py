import numpy as np
import pytest

from run_pilot import (
    average_blocks, centered_storm, efficiency, largest_basin,
    rainfall_on_router, sine_pulse, storm_length,
)
from analyze_sweep import crossings


def test_aggregation_preserves_mass_on_partial_blocks():
    field = np.arange(35, dtype=float).reshape(5, 7)
    identity, loss = average_blocks(field, 30, 30)
    np.testing.assert_array_equal(identity, field)
    assert loss == 0
    coarse, loss = average_blocks(field, 30, 90)
    assert coarse.sum() == pytest.approx(field.sum())
    np.testing.assert_array_equal(coarse[:3, :3], field[:3, :3].mean())
    assert coarse[-1, -1] == field[-2:, -1].mean()
    assert 0 < loss < 1


def test_non_aligned_precipitation_grid_uses_exact_overlap():
    # Fine columns have widths 30, 30 and 30 m. The coarse cells are 50 and 40 m.
    field = np.tile([0., 3., 6.], (2, 1))
    coarse, _ = average_blocks(field, 30, 50)
    np.testing.assert_allclose(coarse[0], [1.2, (20 * 1.2 + 10 * 5.25) / 30, 5.25])
    np.testing.assert_allclose(coarse.sum(), field.sum())


def test_storm_length_for_a_uniform_non_gaussian_patch():
    rain = np.zeros((8, 9))
    rain[1:4, 2:6] = 7
    assert storm_length(rain, 30) == pytest.approx(30 * np.sqrt(12))
    assert storm_length(5 * rain, 30) == pytest.approx(storm_length(rain, 30))


@pytest.mark.parametrize("shape", ["disk", "band", "two_cores"])
def test_storm_shape_comparison_matches_peak_and_length(shape):
    mask = np.zeros((30, 30), dtype=bool)
    mask[10:20, 10:20] = True
    gaussian = centered_storm(mask, 30, 45, 10)
    other = centered_storm(mask, 30, 45, 10, shape=shape)
    assert other.max() == pytest.approx(gaussian.max())
    assert storm_length(other, 10) == pytest.approx(storm_length(gaussian, 10), rel=1e-10)
    assert not np.allclose(other, gaussian)
    assert np.any(other == 0)


def test_twenty_metre_precipitation_can_change_thirty_metre_router_forcing():
    field = np.tile([0., 0., 0., 6., 0., 0.], (6, 1))
    reference, reference_loss = rainfall_on_router(field, 10, 30)
    constructed, loss = rainfall_on_router(field, 10, 30, 20)
    np.testing.assert_allclose(reference[0], [0, 2])
    np.testing.assert_allclose(constructed[0], [1, 1])
    assert reference.sum() == constructed.sum()
    assert reference_loss == 0
    assert loss == pytest.approx(0.5)


def test_threshold_bracket_requires_persistence_and_records_censoring():
    rows = []
    for seed, scores in [(7, [0.92, 0.8, 0.93, 0.7]), (18, [1, 0.96, 0.92, 0.91])]:
        for spacing, nse in zip([20, 30, 40, 50], scores):
            rows.append({"seed": seed, "sigma_m": 45, "intensity_mm_h": 50,
                         "spacing_m": spacing, "nse": nse, "grid_storm": spacing / 160})
    crossed, censored = crossings(rows, 0.90)
    assert (crossed["last_pass_m"], crossed["first_persistent_fail_m"]) == (40, 50)
    assert censored["last_pass_m"] == 50
    assert censored["first_persistent_fail_m"] is None


def test_pulse_integrates_when_duration_is_not_a_multiple_of_step():
    np.testing.assert_allclose(sine_pulse(60, 271).sum() * 60, 2 * 271 / np.pi)


def test_efficiency_reference_and_constant_predictor():
    reference = np.array([0.0, 1.0, 2.0])
    assert efficiency(reference, reference) == 1
    assert efficiency(reference, np.full(3, reference.mean())) == 0
    assert np.isnan(efficiency(np.zeros(3), reference))


def test_largest_basin_uses_the_bottom_of_a_converging_valley():
    yy, xx = np.mgrid[:7, :7]
    dem = 6 - yy + np.abs(xx - 3) * 0.6
    mask, section = largest_basin(dem)
    assert section.cell == (6, 3)
    assert mask[0, 3] and mask[6, 3]
    assert mask.sum() > dem.size / 2
