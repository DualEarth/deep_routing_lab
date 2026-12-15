"""PyTorch dataset for physical routing arrays stored in compressed NPZ files."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset

from .dataset_provenance import DATASET_SCHEMA_VERSION, config_digest


class DeepRoutingDataset(Dataset):
    """Load, validate, and consistently scale deep-routing samples."""

    def __init__(self, cfg: dict, split: str = "train"):
        dataset_cfg = cfg["dataset"]
        training_cfg = cfg["training"]
        self.root_dir = Path(dataset_cfg.get("npz_dir", "dataset/npz"))
        manifest_path = self.root_dir.parent / "manifest.json"
        if not manifest_path.exists():
            raise RuntimeError(
                f"missing dataset manifest at {manifest_path}; regenerate the dataset"
            )
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if manifest.get("schema_version") != DATASET_SCHEMA_VERSION:
            raise RuntimeError(
                f"dataset schema is {manifest.get('schema_version')!r}; "
                f"expected {DATASET_SCHEMA_VERSION}"
            )
        if manifest.get("config_sha256") != config_digest(cfg):
            raise RuntimeError(
                "dataset configuration does not match the active configuration; "
                "regenerate the dataset"
            )

        all_samples = sorted(self.root_dir.glob("sample_*.npz"))
        expected_count = int(dataset_cfg["num_samples"])
        if len(all_samples) != expected_count:
            raise RuntimeError(
                f"expected {expected_count} NPZ samples in {self.root_dir}, "
                f"found {len(all_samples)}; regenerate the dataset from one config"
            )

        split_ratios = np.asarray(training_cfg["split_ratios"], dtype=float)
        if split_ratios.shape != (3,) or not np.isclose(split_ratios.sum(), 1.0):
            raise ValueError("training.split_ratios must contain three values summing to 1")

        rng = np.random.default_rng(int(training_cfg.get("split_seed", 42)))
        shuffled = [all_samples[i] for i in rng.permutation(len(all_samples))]
        train_end = int(split_ratios[0] * len(shuffled))
        val_end = train_end + int(split_ratios[1] * len(shuffled))
        split_slices = {
            "train": slice(0, train_end),
            "val": slice(train_end, val_end),
            "test": slice(val_end, None),
        }
        if split not in split_slices:
            raise ValueError(f"unknown split: {split}")
        self.sample_files = shuffled[split_slices[split]]
        self.samples = [path.stem for path in self.sample_files]

        elevation_range = cfg["dem"].get("elevation_range", [0.0, 10.0])
        self.dem_offset = float(elevation_range[0])
        self.dem_scale = float(elevation_range[1]) - self.dem_offset
        self.rain_scale = float(cfg["rainfall"]["intensity_range"][1])
        self.depth_scale = float(dataset_cfg["depth_scale"])
        if min(self.dem_scale, self.rain_scale, self.depth_scale) <= 0:
            raise ValueError("DEM, rainfall, and depth scales must be positive")
        self.num_rain_frames = int(dataset_cfg["rain_snapshots"])

    def __len__(self) -> int:
        return len(self.sample_files)

    def _load_sample(self, path: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        with np.load(path, allow_pickle=False) as sample:
            missing = {"dem", "rain", "h_sample"} - set(sample.files)
            if missing:
                raise ValueError(f"{path} is missing arrays: {sorted(missing)}")
            dem = np.asarray(sample["dem"], dtype=np.float32)
            rain = np.asarray(sample["rain"], dtype=np.float32)
            depth = np.asarray(sample["h_sample"], dtype=np.float32)

        if dem.ndim != 2 or depth.shape != dem.shape:
            raise ValueError(f"invalid DEM/depth shapes in {path}")
        if rain.shape != (self.num_rain_frames, *dem.shape):
            raise ValueError(
                f"rain shape {rain.shape} in {path} does not match "
                f"({self.num_rain_frames}, {dem.shape[0]}, {dem.shape[1]})"
            )
        if not all(np.isfinite(array).all() for array in (dem, rain, depth)):
            raise ValueError(f"non-finite values in {path}")
        if np.any(rain < 0) or np.any(depth < 0):
            raise ValueError(f"negative rainfall or depth in {path}")
        return dem, rain, depth

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        dem, rain, depth = self._load_sample(self.sample_files[idx])
        dem = (dem - self.dem_offset) / self.dem_scale
        rain = rain / self.rain_scale
        depth = depth / self.depth_scale

        x = np.concatenate((dem[None, ...], rain), axis=0).astype(np.float32)
        y = depth[None, ...].astype(np.float32)
        return torch.from_numpy(x), torch.from_numpy(y)

    def denormalize_dem(self, value):
        """Convert normalized DEM values back to elevation units."""

        return value * self.dem_scale + self.dem_offset

    def denormalize_depth(self, value):
        """Convert normalized model targets back to depth units."""

        return value * self.depth_scale
