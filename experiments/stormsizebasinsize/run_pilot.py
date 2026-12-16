"""Paired outlet hydrographs under fine and box-averaged precipitation."""

from __future__ import annotations

import argparse
import csv
import itertools
import json
import tempfile
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from importlib.metadata import version
from pathlib import Path

import numpy as np
import scipy
from scipy.ndimage import zoom
from scipy.optimize import brentq
from scipy.stats import spearmanr
import yaml

from drl import DEMSimulator, create_router
from drl.catchment import compute_flow_products, delineate_catchments
from drl.cross_section import BoundaryCrossSection
from drl.dataset_provenance import config_digest
from drl.rain_generator import gaussian_rainfall
from drl.utils.config_loader import load_config

PROJECT = Path(__file__).resolve().parent
ROOT = PROJECT.parents[1]
STORM_SHAPES = ("gaussian", "disk", "band", "two_cores")


def largest_basin(dem):
    _, _, directions, _ = compute_flow_products(dem)
    _, border = delineate_catchments(directions)
    if not border:
        raise ValueError("the DEM has no boundary-draining D8 catchment")
    basin = min(border, key=lambda item: (-item["size"], item["sink"]))
    return basin["mask"], BoundaryCrossSection(dem.shape, basin["sink"])


def centered_storm(mask, dx, sigma, rain_dx=None, *, shape="gaussian"):
    """Create a unit-peak storm matched to the local Gaussian effective length."""
    cells = np.argwhere(mask)
    nearest = np.argmin(np.sum((cells - cells.mean(axis=0)) ** 2, axis=1))
    row, col = cells[nearest]
    rain_dx = dx if rain_dx is None else rain_dx
    height, width = (round(n * dx / rain_dx) for n in mask.shape)
    y = (np.arange(height) + 0.5) * rain_dx - (row + 0.5) * dx
    x = (np.arange(width) + 0.5) * rain_dx - (col + 0.5) * dx
    y, x = y[:, None], x[None, :]
    gaussian = gaussian_rainfall(y**2 + x**2, 1.0, sigma)
    if shape == "gaussian":
        return gaussian

    angle = np.deg2rad(35.0)
    along = x * np.cos(angle) - y * np.sin(angle)
    across = x * np.sin(angle) + y * np.cos(angle)
    target = storm_length(gaussian, rain_dx)

    def tapered_core(radius, plateau):
        edge = np.clip((radius - plateau) / (1 - plateau), 0, 1)
        return np.where(radius < 1, np.cos(np.pi * edge / 2)**2, 0)

    def profile(width):
        if shape == "disk":
            return tapered_core(np.hypot(x, y) / width, 0.8)
        if shape == "band":
            return tapered_core(np.hypot(along / 2, 2 * across) / width, 0)
        if shape == "two_cores":
            return sum(tapered_core(np.hypot(along / width - offset, across / width), 0)
                       for offset in (-1.35, 1.35))
        raise ValueError(f"unknown storm shape {shape!r}")

    def length_error(width):
        field = profile(width)
        return storm_length(field, rain_dx) - target if field.any() else -target

    widths = np.geomspace(rain_dx / 4, 10 * max(target, dx), 48)
    for lower, upper in itertools.pairwise(widths):
        if length_error(upper) >= 0:
            break
    else:
        raise ValueError(f"unable to match the effective length for {shape!r}")
    width = brentq(length_error, lower, upper)
    field = profile(width)
    # Use the same sampled peak intensity as the matched Gaussian.
    return field / field.max() * gaussian.max()


def _overlap_lengths(count, dx, spacing):
    fine = np.arange(count + 1) * dx
    coarse = np.r_[np.arange(0, fine[-1], spacing), fine[-1]]
    starts = np.maximum(coarse[:-1, None], fine[None, :-1])
    ends = np.minimum(coarse[1:, None], fine[None, 1:])
    return np.maximum(ends - starts, 0)


def average_blocks(field, dx, spacing):
    """Return the remapped block means and unresolved squared rainfall fraction."""
    return rainfall_on_router(field, dx, dx, spacing)


def rainfall_on_router(field, rain_dx, route_dx, spacing=None):
    """Project fine rain or coarse cell means straight onto the routing grid."""
    if spacing is None:
        spacing = rain_dx
    if field.ndim != 2 or min(field.shape) == 0:
        raise ValueError("reference rainfall must be a nonempty 2-D field")
    if not 0 < rain_dx <= min(spacing, route_dx):
        raise ValueError("reference rainfall grid must resolve both target grids")
    shape = tuple(round(n * rain_dx / route_dx) for n in field.shape)
    if any(not np.isclose(fine * rain_dx, routed * route_dx)
           for fine, routed in zip(field.shape, shape)):
        raise ValueError("fine rainfall and routing grids must span the same domain")
    rain_y = _overlap_lengths(field.shape[0], rain_dx, spacing)
    rain_x = _overlap_lengths(field.shape[1], rain_dx, spacing)
    area = rain_y.sum(axis=1)[:, None] * rain_x.sum(axis=1)[None, :]
    coarse = (rain_y @ field @ rain_x.T) / area
    route_y = _overlap_lengths(shape[0], route_dx, spacing)
    route_x = _overlap_lengths(shape[1], route_dx, spacing)
    routed = (route_y.T @ coarse @ route_x) / route_dx**2
    energy = float(np.square(field).sum()) * rain_dx**2
    coarse_energy = float(np.sum(area * np.square(coarse)))
    loss = max(0.0, 1.0 - coarse_energy / energy) if energy else 0.0
    return routed, loss


def storm_length(event_depth, dx):
    """Equivalent square side of rainfall's effective area in metres."""
    total = float(event_depth.sum())
    if total <= 0:
        raise ValueError("storm scale requires positive event rainfall")
    return dx * total / np.sqrt(np.square(event_depth).sum())


def sine_pulse(dt, duration):
    """Return exact interval means for a unit-peak half-sine pulse."""
    edges = np.minimum(np.arange(int(np.ceil(duration / dt)) + 1) * dt, duration)
    return -np.diff(np.cos(np.pi * edges / duration)) * duration / (np.pi * dt)


def route(router, spatial, pulse, intensity, steps):
    rainfall = spatial[None] * pulse[:, None, None] * (intensity / 3_600_000)
    depth = router.run(rainfall, drain_steps=steps - len(pulse))[-1]
    discharge = np.asarray(router.section_discharge)
    rain_volume = rainfall.sum() * router.dt * router.dx**2
    storage = depth.sum() * router.dx**2
    outflow = router.total_boundary_outflow
    residual = rain_volume - storage - outflow
    if not np.isfinite(discharge).all() or np.any(discharge < 0):
        raise RuntimeError("invalid discharge at dry-exterior boundary")
    if not np.isclose(residual, 0, atol=1e-9 * max(rain_volume, 1)):
        raise RuntimeError(f"routing mass residual {residual:.5g} m³")
    return discharge, (rain_volume, storage, outflow, residual)


def time_to_half_volume(discharge, dt):
    cumulative = np.r_[0.0, np.cumsum(discharge) * dt]
    if cumulative[-1] <= 0:
        raise ValueError("calibration event produced no outlet discharge")
    return float(np.interp(cumulative[-1] / 2, cumulative, np.arange(len(cumulative)) * dt))


def efficiency(reference, constructed):
    variance = np.sum((reference - reference.mean())**2)
    if variance == 0:
        return np.nan
    return float(1 - np.sum((reference - constructed)**2) / variance)


def compare(reference, constructed, dt):
    return {
        "nse": efficiency(reference, constructed),
        "peak_ratio": float(constructed.max() / reference.max()),
        "peak_lag_min": (int(constructed.argmax()) - int(reference.argmax())) * dt / 60,
        "volume_ratio": float(constructed.sum() / reference.sum()),
        "true_tail_fraction": float(reference[-1] / reference.max()),
        "coarse_tail_fraction": float(constructed[-1] / constructed.max()),
    }


def write_rows(path, rows):
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def summarize(rows, basins):
    nse = np.array([row["nse"] for row in rows])
    valid = np.isfinite(nse)
    predictors = (
        "pi_index", "unresolved_fraction", "storm_basin", "grid_storm", "grid_basin",
        "intensity_ratio", "flashiness", "reference_depth_ratio",
    )

    def rank_correlation(group, key):
        pairs = [(row[key], 1 - row["nse"]) for row in group if np.isfinite(row["nse"])]
        if len(pairs) < 2:
            return None
        x, y = np.asarray(pairs).T
        if np.ptp(x) == 0 or np.ptp(y) == 0:
            return None
        return float(spearmanr(x, y).statistic)

    out = {
        "n_cases": len(rows),
        "basins": basins,
        "n_defined": int(valid.sum()),
        "rho_loss": {key: rank_correlation(rows, key) for key in predictors},
        "by_spacing": {},
    }
    for spacing in sorted({row["spacing_m"] for row in rows}):
        group = [row for row in rows if row["spacing_m"] == spacing]
        values = np.array([row["nse"] for row in group])
        out["by_spacing"][str(spacing)] = {
            "n": len(group),
            "nse_min": float(np.nanmin(values)),
            "nse_median": float(np.nanmedian(values)),
            "nse_max": float(np.nanmax(values)),
            "peak_ratio_median": float(np.median([row["peak_ratio"] for row in group])),
            "rho_index_loss": rank_correlation(group, "pi_index"),
        }
    pairs = {}
    for row in rows:
        key = (row["seed"], row["sigma_m"], row["intensity_mm_h"])
        pairs.setdefault(key, {})[row["spacing_m"]] = row["nse"]
    changes = np.array([scores[max(scores)] - scores[min(scores)] for scores in pairs.values()])
    out["coarsest_minus_finest_nse"] = {
        "median": float(np.nanmedian(changes)),
        "n_decreased": int((changes < 0).sum()),
        "n_events": len(changes),
    }
    out["n_monotonic_decreases"] = sum(
        bool(np.all(np.diff([scores[spacing] for spacing in sorted(scores)]) < 0))
        for scores in pairs.values()
    )
    out["max_mass_residual_m3"] = max(
        max(abs(row["true_mass_residual_m3"]), abs(row["coarse_mass_residual_m3"]))
        for row in rows
    )
    out["n_coarse_peaks_at_window_end"] = sum(row["coarse_tail_fraction"] == 1 for row in rows)
    out["by_spacing_and_sigma"] = [
        {
            "spacing_m": spacing, "sigma_m": sigma, "n": len(group),
            "nse_median": float(np.nanmedian([row["nse"] for row in group])),
            "peak_ratio_median": float(np.median([row["peak_ratio"] for row in group])),
        }
        for (spacing, sigma), combined in itertools.groupby(
            sorted(rows, key=lambda row: (row["spacing_m"], row["sigma_m"])),
            key=lambda row: (row["spacing_m"], row["sigma_m"]),
        )
        if (group := list(combined))
    ]
    return out


def _run_terrain(seed, *, config_path, settings, duration):
    config = load_config(config_path)
    i0 = settings["calibration_mm_h"]
    rows, basins, arrays, shorter = [], [], {}, []
    refinement = settings.get("routing_refinement", 1)
    with tempfile.TemporaryDirectory(prefix="drl-routing-") as temporary:
        terrain = DEMSimulator(config_path, seed=seed)
        dem = terrain.trim_edges(terrain.generate_dem())
        route_config = config_path
        if refinement > 1:
            dem = zoom(dem, refinement, order=1, mode="nearest", grid_mode=True)
            config["routing"]["dx"] /= refinement
            route_config = Path(temporary) / "routing.yaml"
            route_config.write_text(yaml.safe_dump(config), encoding="utf-8")
        mask, section = largest_basin(dem)
        router = create_router("diffusive", dem, route_config, cross_section=section)
        dt, dx = router.dt, router.dx
        rain_dx = settings.get("rain_grid_m", dx)
        area = int(mask.sum()) * dx**2
        peak_time = duration / 2
        pulse = sine_pulse(dt, duration)
        steps = int(np.ceil(60 * settings["window_min"] / dt))
        half_steps = steps // 2
        calibration, _ = route(router, mask, pulse, i0, steps)
        response = time_to_half_volume(calibration, dt) - peak_time
        if response <= 0:
            raise ValueError(f"nonpositive calibrated response time for seed {seed}")
        flashiness = duration / response
        basins.append({
            "seed": seed, "area_m2": area, "outlet": list(map(int, section.cell)),
            "response_min": response / 60, "calibration_tail": float(calibration[-1] / calibration.max()),
        })
        arrays.update({
            "time_min": (np.arange(steps) + 0.5) * dt / 60,
            f"dem_{seed}": dem, f"mask_{seed}": mask, f"calibration_{seed}": calibration,
            f"outlet_{seed}": section.cell,
        })
        for sigma in settings["storm_sigma_m"]:
            storm = centered_storm(
                mask, dx, sigma, rain_dx, shape=settings.get("storm_shape", "gaussian")
            )
            reference_rain, _ = rainfall_on_router(storm, rain_dx, dx)
            arrays[f"rain_{seed}_{sigma}"] = reference_rain
            arrays[f"reference_rain_{seed}_{sigma}"] = storm
            # The common time envelope cancels from the effective-area ratio.
            length = storm_length(storm, rain_dx)
            coarse_fields = {}
            for spacing in settings["spacing_m"]:
                coarse, unresolved = rainfall_on_router(storm, rain_dx, dx, spacing)
                np.testing.assert_allclose(coarse.sum(), reference_rain.sum(), rtol=1e-14)
                coarse_fields[spacing] = (coarse, unresolved)
            for intensity in settings["intensity_mm_h"]:
                reference, true_qc = route(router, reference_rain, pulse, intensity, steps)
                anchor = f"{seed}_{sigma}_{intensity}"
                arrays[f"true_{anchor}"] = reference
                i = intensity / i0
                s = length / np.sqrt(area)
                for spacing, (coarse, unresolved) in coarse_fields.items():
                    constructed, coarse_qc = route(router, coarse, pulse, intensity, steps)
                    arrays[f"coarse_{anchor}_{spacing:g}"] = constructed
                    rows.append({
                        "seed": seed, "sigma_m": sigma, "intensity_mm_h": intensity,
                        "spacing_m": spacing, "area_m2": area, "storm_length_m": length,
                        "response_min": response / 60, "storm_basin": s,
                        "grid_storm": spacing / length, "grid_basin": spacing / np.sqrt(area),
                        "intensity_ratio": i, "flashiness": flashiness,
                        "reference_depth_ratio": (i0 / 3_600_000) * response / np.sqrt(area),
                        "unresolved_fraction": unresolved,
                        "pi_index": i * flashiness * s**2 * unresolved,
                        "rain_peak_ratio": float(coarse.max() / reference_rain.max()),
                        "basin_rain_ratio": float(coarse[mask].sum() / reference_rain[mask].sum()),
                        "true_peak_m3_s": float(reference.max()),
                        "true_section_outflow_fraction": float(reference.sum() * dt / true_qc[2]),
                        "coarse_section_outflow_fraction": float(constructed.sum() * dt / coarse_qc[2]),
                        "true_storage_fraction": float(true_qc[1] / true_qc[0]),
                        "coarse_storage_fraction": float(coarse_qc[1] / coarse_qc[0]),
                        "true_mass_residual_m3": true_qc[3], "coarse_mass_residual_m3": coarse_qc[3],
                        **compare(reference, constructed, dt),
                    })
                    if half_steps >= len(pulse):
                        shorter.append({
                            "seed": seed, "sigma_m": sigma, "intensity_mm_h": intensity,
                            "spacing_m": spacing,
                            "nse": efficiency(reference[:half_steps], constructed[:half_steps]),
                        })
        print(f"Terrain {seed} | {area / 1e6:.3f} km² | response {response / 60:.1f} min",
              flush=True)
    return rows, basins, arrays, shorter


def run(config_path, settings, output, workers=1):
    config = load_config(config_path)
    if config["routing"].get("boundary") != "open":
        raise ValueError("the outlet experiment requires routing.boundary: open")
    settings = dict(settings)
    if "spacing_range_m" in settings:
        first, last, step = settings["spacing_range_m"]
        settings["spacing_m"] = list(range(first, last + 1, step))
    output.mkdir(parents=True, exist_ok=True)
    duration = 60 * settings["duration_min"]
    if duration <= 0 or settings["window_min"] * 60 < duration:
        raise ValueError("the storm duration must be positive and fit inside the window")
    run_terrain = partial(_run_terrain, config_path=config_path, settings=settings, duration=duration)
    seeds = settings["terrain_seeds"]
    if workers > 1:
        with ProcessPoolExecutor(max_workers=workers) as executor:
            batches = list(executor.map(run_terrain, seeds))
    else:
        batches = list(map(run_terrain, seeds))
    rows, basins, arrays, shorter = [], [], {}, []
    for terrain_rows, terrain_basins, terrain_arrays, terrain_shorter in batches:
        rows.extend(terrain_rows)
        basins.extend(terrain_basins)
        arrays.update(terrain_arrays)
        shorter.extend(terrain_shorter)
    write_rows(output / "metrics.csv", rows)
    if shorter:
        write_rows(output / "half_window_nse.csv", shorter)
    np.savez_compressed(output / "hydrographs.npz", **arrays)
    (output / "summary.json").write_text(
        json.dumps(summarize(rows, basins), indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    (output / "run_config.json").write_text(
        json.dumps({
            "design": settings, "lab_config": config, "lab_config_sha256": config_digest(config),
            "routing_grid_m": config["routing"]["dx"] / settings.get("routing_refinement", 1),
            "reference_rain_grid_m": settings.get("rain_grid_m", config["routing"]["dx"]),
            "software": {"numpy": np.__version__, "scipy": scipy.__version__, "pysheds": version("pysheds")},
        }, indent=2) + "\n", encoding="utf-8"
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "config" / "config.yaml")
    parser.add_argument("--design", type=Path, default=PROJECT / "pilot.json")
    parser.add_argument("--output", type=Path, default=PROJECT / "results")
    parser.add_argument("--workers", type=int, default=1, help="Parallel terrain runs")
    parser.add_argument("--storm-shape", choices=STORM_SHAPES, help="Override the design's storm shape")
    args = parser.parse_args()
    settings = json.loads(args.design.read_text(encoding="utf-8"))
    if args.storm_shape:
        settings["storm_shape"] = args.storm_shape
    run(args.config, settings, args.output, args.workers)


if __name__ == "__main__":
    main()
