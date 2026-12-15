import json
from copy import deepcopy

import numpy as np

from drl.data_generator import generate_training_dataset
from drl.deep_dataset import DeepRoutingDataset


def test_generator_writes_versioned_physical_arrays(small_config, tmp_path):
    config, config_path = small_config
    output = tmp_path / "dataset"
    generate_training_dataset(config_path, output, workers=1)

    manifest = json.loads((output / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["schema_version"] == 2
    sample_paths = sorted((output / "npz").glob("sample_*.npz"))
    assert len(sample_paths) == config["dataset"]["num_samples"]
    with np.load(sample_paths[0], allow_pickle=False) as sample:
        assert sample["dem"].ndim == 2
        assert sample["rain"].shape[0] == config["dataset"]["rain_snapshots"]
        assert sample["h_sample"].shape == sample["dem"].shape
        assert sample["rain"].max() <= config["rainfall"]["intensity_range"][1]

    dataset = DeepRoutingDataset(config, split="train")
    x, y = dataset[0]
    assert x.shape[0] == 1 + config["dataset"]["rain_snapshots"]
    assert y.shape == (1, *x.shape[1:])
    assert float(x[1:].max()) <= 1.0
    assert float(y.min()) >= 0.0


def test_generator_rejects_unversioned_mixed_output(small_config, tmp_path):
    _, config_path = small_config
    output = tmp_path / "dataset"
    (output / "png" / "sample_00000").mkdir(parents=True)
    try:
        generate_training_dataset(config_path, output, workers=1)
    except RuntimeError as error:
        assert "unversioned dataset" in str(error)
    else:
        raise AssertionError("unversioned output should not be reused")


def test_dataset_rejects_configuration_mismatch(small_config, tmp_path):
    config, config_path = small_config
    output = tmp_path / "dataset"
    generate_training_dataset(config_path, output, workers=1)

    changed = deepcopy(config)
    changed["routing"]["manning_n"] *= 2
    try:
        DeepRoutingDataset(changed, split="train")
    except RuntimeError as error:
        assert "does not match" in str(error)
    else:
        raise AssertionError("a dataset from another configuration was accepted")


def test_parallel_generation_matches_serial_generation(small_config, tmp_path):
    config, config_path = small_config
    serial = tmp_path / "serial"
    parallel = tmp_path / "parallel"
    generate_training_dataset(config_path, serial, workers=1)
    generate_training_dataset(config_path, parallel, workers=2)

    for index in range(config["dataset"]["num_samples"]):
        filename = f"sample_{index:05d}.npz"
        with (
            np.load(serial / "npz" / filename, allow_pickle=False) as expected,
            np.load(parallel / "npz" / filename, allow_pickle=False) as actual,
        ):
            for key in ("dem", "rain", "h_sample", "snapshot_times"):
                np.testing.assert_array_equal(actual[key], expected[key])
