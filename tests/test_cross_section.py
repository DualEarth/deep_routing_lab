import numpy as np
import pytest
import yaml

from drl import create_router
from drl.cross_section import BoundaryCrossSection


def test_cross_section_uses_outward_signs_and_sums_corner_faces():
    qx = np.zeros((3, 5))
    qy = np.zeros((4, 4))
    qx[0, 0] = -3
    qy[0, 0] = -2
    qx[2, -1] = 4
    assert BoundaryCrossSection((3, 4), (0, 0)).discharge(qx, qy, 10) == 50
    assert BoundaryCrossSection((3, 4), (2, 3)).discharge(qx, qy, 10) == 40
    with pytest.raises(ValueError, match="boundary"):
        BoundaryCrossSection((3, 4), (1, 2))


@pytest.mark.parametrize("name", ["kinematic", "diffusive", "shallow_water"])
def test_outlet_hydrograph_agrees_with_conservative_flux(name, small_config):
    config, path = small_config
    config["routing"].update(boundary="open", dt=30, dx=3)
    path.write_text(yaml.safe_dump(config), encoding="utf-8")
    dem = np.zeros((2, 2))
    section = BoundaryCrossSection(dem.shape, (0, 0))
    router = create_router(name, dem, path, cross_section=section)
    rain = np.full((5, 2, 2), 1e-3)

    depths = router.run(rain)
    discharge = np.asarray(router.section_discharge)
    assert len(discharge) == len(depths)
    assert np.all(discharge >= 0)
    assert discharge.max() > 0
    # Each of the four symmetric corner sections measures a quarter of outflow.
    assert 4 * discharge.sum() * router.dt == pytest.approx(router.total_boundary_outflow)
    router.run(np.zeros_like(rain))
    assert router.section_volume == 0.0
    assert not any(router.section_discharge)
