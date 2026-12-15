from copy import deepcopy
from pathlib import Path

import pytest
import yaml

from drl.utils.config_loader import load_config


@pytest.fixture
def small_config(tmp_path: Path) -> tuple[dict, Path]:
    config = deepcopy(load_config("config/config.yaml"))
    config["dem"].update(
        {
            "size": 24,
            "trim_width": 2,
            "total_iterations": 5,
            "river_freq": 0,
            "river_max_steps": 24,
        }
    )
    config["rainfall"].update(
        {"speed_range": [2.0, 2.0], "sigma_fraction_range": [0.12, 0.12]}
    )
    config["routing"].update(
        {"dx": 30.0, "dt": 30.0, "drain_steps": 2, "boundary": "closed"}
    )
    config["dataset"].update(
        {
            "num_samples": 2,
            "npz_dir": str(tmp_path / "dataset" / "npz"),
            "png_dir": str(tmp_path / "dataset" / "png"),
            "rain_snapshots": 3,
            "snapshot_stride": 1,
        }
    )
    config["training"].update({"split_ratios": [0.5, 0.0, 0.5]})
    path = tmp_path / "config.yaml"
    path.write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf-8")
    return config, path
