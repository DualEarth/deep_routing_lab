# src/drl/rain_generator.py

from __future__ import annotations

from pathlib import Path

import numpy as np
from scipy.special import erf

from .utils.config_loader import load_config


DIRECTIONS_8 = [
    "north",
    "northeast",
    "east",
    "southeast",
    "south",
    "southwest",
    "west",
    "northwest",
]


def gaussian_rainfall(distance_squared, intensity, sigma):
    """Rainfall rate at a given squared distance from a Gaussian storm center."""
    return intensity * np.exp(-distance_squared / (2 * sigma**2))


class RainfallSimulator:
    """Generate a moving Gaussian pulse or flat rain band on a DEM grid."""

    def __init__(self, config_path: str | Path, seed: int | None = None):
        self.config = load_config(config_path)
        self.rain_cfg = self.config["rainfall"]
        self.dem_cfg = self.config["dem"]
        self.size = self.dem_cfg["size"]
        self.intensity_range = tuple(self.rain_cfg["intensity_range"])
        self.speed_range = tuple(self.rain_cfg["speed_range"])
        self.sigma_range = (
            self.rain_cfg["sigma_fraction_range"][0] * self.size,
            self.rain_cfg["sigma_fraction_range"][1] * self.size,
        )
        self.rng = np.random.default_rng(seed)
        self.storm_shape = str(self.rain_cfg.get("storm_shape", "blob")).lower()
        if self.storm_shape not in ("blob", "flat"):
            raise ValueError(
                f"Invalid rainfall.storm_shape '{self.storm_shape}'. Expected 'blob' or 'flat'."
            )
        self.edge_smoothing_fraction = float(self.rain_cfg.get("edge_smoothing_fraction", 0.25))
        self.min_edge_smoothing_cells = float(self.rain_cfg.get("min_edge_smoothing_cells", 0.5))

    def _leading_trailing_taper(self, proj_parallel, front_thickness, sigma):
        """Gaussian-smoothed box profile along travel direction."""
        edge_sigma = max(sigma * self.edge_smoothing_fraction, self.min_edge_smoothing_cells)
        if edge_sigma <= 0:
            return ((proj_parallel >= 0.0) & (proj_parallel <= front_thickness)).astype(np.float32)

        norm = np.sqrt(2.0) * edge_sigma
        leading = erf(proj_parallel / norm)
        trailing = erf((proj_parallel - front_thickness) / norm)
        taper = 0.5 * (leading - trailing)
        return np.clip(taper, 0.0, 1.0).astype(np.float32)

    def _generate_storm_params(self):
        intensity = self.rng.uniform(*self.intensity_range)
        speed = self.rng.uniform(*self.speed_range)
        sigma = self.rng.uniform(*self.sigma_range)
        return intensity, speed, sigma

    def _get_direction_params(self, shape, direction):
        """Return the entry point, inward unit vector, and travel distance."""
        height, width = shape
        south, east = height - 1, width - 1
        entry_and_exit = {
            "north": ((0, width // 2), (south, width // 2)),
            "south": ((south, width // 2), (0, width // 2)),
            "east": ((height // 2, east), (height // 2, 0)),
            "west": ((height // 2, 0), (height // 2, east)),
            "northeast": ((0, east), (south, 0)),
            "southeast": ((south, east), (0, 0)),
            "southwest": ((south, 0), (0, east)),
            "northwest": ((0, 0), (south, east)),
        }
        if direction not in entry_and_exit:
            raise ValueError(f"Invalid direction: {direction}")
        start, end = entry_and_exit[direction]
        dy, dx = end[0] - start[0], end[1] - start[1]
        distance = np.hypot(dy, dx)
        unit_vector = (dy / distance, dx / distance) if distance else (0, 0)
        return start, unit_vector, distance

    def _generate_storm(self, dem, direction, intensity, speed, sigma):
        H, W = dem.shape
        (y0, x0), (dy, dx), travel_distance = self._get_direction_params((H, W), direction)
        duration = int(np.ceil(travel_distance / speed)) + 1
        rainfall = np.zeros((duration, H, W), dtype=np.float32)
        yy, xx = np.ogrid[:H, :W]

        if self.storm_shape == "flat":
            if direction in ["north", "south"]:
                front_span = W
            elif direction in ["east", "west"]:
                front_span = H
            else:
                front_span = np.hypot(H, W)
            front_thickness = 2 * sigma
            half_span = front_span / 2.0

        for t in range(duration):
            distance = min(t * speed, travel_distance)
            yt = y0 + distance * dy
            xt = x0 + distance * dx

            if self.storm_shape == "blob":
                distance_sq = (yy - yt) ** 2 + (xx - xt) ** 2
                rainfall[t] = gaussian_rainfall(distance_sq, intensity, sigma)
            else:
                proj_parallel = (yy - yt) * dy + (xx - xt) * dx
                proj_perp = (yy - yt) * (-dx) + (xx - xt) * dy

                side_mask = np.abs(proj_perp) <= half_span
                edge_taper = self._leading_trailing_taper(proj_parallel, front_thickness, sigma)
                rainfall[t] = intensity * side_mask * edge_taper

        return rainfall

    def generate(self, dem: np.ndarray) -> np.ndarray:
        """Generate a rainfall field in a single random direction."""
        direction = self.rng.choice(DIRECTIONS_8)
        intensity, speed, sigma = self._generate_storm_params()
        return self._generate_storm(dem, direction, intensity, speed, sigma)

    def generate_all_directions(self, dem: np.ndarray) -> dict:
        """Generate rainfall fields for all 8 directions using the same storm parameters."""
        intensity, speed, sigma = self._generate_storm_params()
        return {
            direction: self._generate_storm(dem, direction, intensity, speed, sigma)
            for direction in DIRECTIONS_8
        }
