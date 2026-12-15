"""Generate reproducible training samples for the routing surrogate."""

from __future__ import annotations

import argparse
import json
import os
import shutil
from multiprocessing import Pool, cpu_count
from pathlib import Path

import numpy as np
from tqdm import tqdm

from .dataset_provenance import DATASET_SCHEMA_VERSION, config_digest
from .dem_generator import DEMSimulator
from .overland_router import create_router
from .rain_generator import RainfallSimulator
from .utils.cloud_mask import generate_elliptical_cloud_mask
from .utils.config_loader import load_config
from .utils.quality_control import check_mass_balance
from .utils.viz import save_array_as_image


def _reference_router(config: dict) -> str:
    dataset = config["dataset"]
    if "router" in dataset:
        return dataset["router"]
    if "use_momentum_routing" in dataset:
        return "shallow_water" if dataset["use_momentum_routing"] else "diffusive"
    return config["routing"].get("solver", "diffusive")


def _prepare_output(
    out_dir: Path,
    config: dict,
    clean: bool,
) -> tuple[Path, Path]:
    npz_dir = out_dir / "npz"
    png_dir = out_dir / "png"
    manifest_path = out_dir / "manifest.json"

    if clean:
        shutil.rmtree(npz_dir, ignore_errors=True)
        shutil.rmtree(png_dir, ignore_errors=True)
        if manifest_path.exists():
            manifest_path.unlink()

    existing_samples = list(npz_dir.glob("sample_*.npz")) if npz_dir.exists() else []
    existing_images = list(png_dir.glob("sample_*")) if png_dir.exists() else []
    expected_digest = config_digest(config)

    if existing_samples or existing_images:
        if not manifest_path.exists():
            raise RuntimeError(
                f"{out_dir} contains an unversioned dataset; choose a new output "
                "directory or rerun with --clean"
            )
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if manifest.get("config_sha256") != expected_digest:
            raise RuntimeError(
                f"{out_dir} was generated with a different configuration; "
                "choose a new output directory or rerun with --clean"
            )

    npz_dir.mkdir(parents=True, exist_ok=True)
    png_dir.mkdir(parents=True, exist_ok=True)
    manifest = {
        "schema_version": DATASET_SCHEMA_VERSION,
        "config_sha256": expected_digest,
        "num_samples": int(config["dataset"]["num_samples"]),
        "router": _reference_router(config),
    }
    manifest_path.write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return npz_dir, png_dir


def _generate_one_sample(task: tuple) -> int:
    i, config_path, npz_dir, png_dir = task
    npz_dir = Path(npz_dir)
    png_dir = Path(png_dir)
    config = load_config(config_path)
    dataset_config = config["dataset"]
    seed = int(dataset_config.get("seed", 42)) + i
    rng = np.random.default_rng(seed)

    dem_simulator = DEMSimulator(config_path, seed=seed)
    rain_simulator = RainfallSimulator(config_path, seed=seed + 1_000_000)
    dem = dem_simulator.trim_edges(dem_simulator.generate_dem()).astype(np.float32)
    rainfall = rain_simulator.generate(dem)

    router_name = _reference_router(config)
    router = create_router(router_name, dem, config_path)
    depth_sequence = router.run(rainfall, progress=False)
    check_mass_balance(
        i, rainfall, depth_sequence[-1], router.total_boundary_outflow,
        dt=router.dt, dx=router.dx,
    )

    frame_count = int(dataset_config["rain_snapshots"])
    stride = int(dataset_config["snapshot_stride"])
    earliest = (frame_count - 1) * stride
    if earliest >= rainfall.shape[0]:
        raise ValueError(
            "rain_snapshots and snapshot_stride require more storm frames than "
            "the rainfall simulator produced"
        )
    sample_time = int(rng.integers(earliest, rainfall.shape[0]))
    snapshot_times = np.arange(
        sample_time - (frame_count - 1) * stride,
        sample_time + 1,
        stride,
        dtype=np.int32,
    )
    rain_stack = rainfall[snapshot_times].copy()

    if dataset_config.get("apply_cloud_mask", False):
        cloud_mask = generate_elliptical_cloud_mask(
            dem.shape,
            max_coverage=float(dataset_config.get("max_cloud_coverage", 0.2)),
            rng=rng,
        )
        rain_stack[:, cloud_mask == 1] = 0.0

    depth = depth_sequence[sample_time].astype(np.float32)
    npz_path = npz_dir / f"sample_{i:05d}.npz"
    temporary_path = npz_dir / f"sample_{i:05d}.tmp.npz"
    np.savez_compressed(
        temporary_path,
        dem=dem,
        rain=rain_stack.astype(np.float32),
        h_sample=depth,
        sample_time=np.int32(sample_time),
        snapshot_times=snapshot_times,
        router=np.asarray(router_name),
    )
    os.replace(temporary_path, npz_path)

    sample_png_dir = png_dir / f"sample_{i:05d}"
    sample_png_dir.mkdir(parents=True, exist_ok=True)
    elevation_range = config["dem"].get("elevation_range", [0.0, 10.0])
    rain_max = float(config["rainfall"]["intensity_range"][1])
    depth_max = float(dataset_config.get("depth_scale", max(float(depth.max()), 0.01)))
    save_array_as_image(
        dem,
        sample_png_dir / "dem.png",
        cmap="terrain",
        vmin=float(elevation_range[0]),
        vmax=float(elevation_range[1]),
    )
    for j, rain_frame in enumerate(rain_stack):
        save_array_as_image(
            rain_frame,
            sample_png_dir / f"rain_{j:03d}.png",
            cmap="Blues",
            vmin=0.0,
            vmax=rain_max,
        )
    save_array_as_image(
        depth,
        sample_png_dir / "h_sample.png",
        cmap="Blues",
        vmin=0.0,
        vmax=depth_max,
    )
    return i


def generate_training_dataset(
    config_path: str | Path = "config/config.yaml",
    out_dir: str | Path = "dataset",
    *,
    workers: int = 1,
    clean: bool = False,
) -> None:
    """Generate a versioned dataset of physical arrays and preview images."""

    config_path = str(Path(config_path).resolve())
    config = load_config(config_path)
    out_dir = Path(out_dir)
    npz_dir, png_dir = _prepare_output(out_dir, config, clean=clean)
    sample_count = int(config["dataset"]["num_samples"])
    tasks = [
        (i, config_path, str(npz_dir), str(png_dir)) for i in range(sample_count)
    ]

    if workers == 0:
        workers = cpu_count()
    if workers < 1:
        raise ValueError("workers must be non-negative; use 0 for all CPU cores")

    if workers == 1:
        iterator = map(_generate_one_sample, tasks)
        for _ in tqdm(iterator, total=sample_count, desc="Generating samples"):
            pass
    else:
        with Pool(processes=workers) as pool:
            iterator = pool.imap_unordered(_generate_one_sample, tasks)
            for _ in tqdm(iterator, total=sample_count, desc="Generating samples"):
                pass

    if config["dataset"].get("run_catchment_delineation", False) and sample_count:
        from .catchment import run_catchment_delineation

        run_catchment_delineation(npz_dir, png_dir, max_files=sample_count)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="config/config.yaml")
    parser.add_argument("--out-dir", "--out_dir", default="dataset")
    parser.add_argument(
        "--workers",
        type=int,
        default=1,
        help="worker processes; use 0 for all available CPU cores",
    )
    parser.add_argument(
        "--clean",
        action="store_true",
        help="replace an existing generated dataset in the output directory",
    )
    args = parser.parse_args()
    generate_training_dataset(
        args.config,
        args.out_dir,
        workers=args.workers,
        clean=args.clean,
    )


if __name__ == "__main__":
    main()
