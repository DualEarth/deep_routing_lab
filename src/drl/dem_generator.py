# src/drl/dem_generator.py

from __future__ import annotations

from pathlib import Path

import numpy as np
import scipy.ndimage

from .utils.config_loader import load_config


class DEMSimulator:
    """Generate compact synthetic terrains with smooth relief and channels."""

    def __init__(self, config_path: str | Path, seed: int | None = None):
        """Load terrain parameters and initialize a local random generator."""
        cfg = load_config(config_path)
        self.config = cfg["dem"]
        self.num_dems = self.config["num_dems"]
        self.size = self.config["size"]
        self.hilliness_range = tuple(self.config["hilliness_range"])
        self.elevation_range = tuple(self.config.get("elevation_range", [0.0, 10.0]))
        self.total_iterations = self.config["total_iterations"]
        self.river_freq = self.config["river_freq"]
        self.trim_width = self.config["trim_width"]

        self.default_smoothing_strength = self.config["default_smoothing_strength"]
        self.light_smoothing_strength = self.config["light_smoothing_strength"]
        self.river_max_steps = self.config["river_max_steps"]
        self.river_carve_depth = float(self.config.get("river_carve_depth", 0.15))
        self.rng = np.random.default_rng(seed)

        self.dems = []

    def generate_dem(self):
        """
        Generates an evolving DEM by introducing spatially continuous elevation changes over time,
        with a probability-based choice of smoothing, light smoothing, or river carving.
        """
        hilliness = self.rng.uniform(*self.hilliness_range)

        # Step 1: Create a low-frequency noise map for smooth elevation variation
        coarse_size = max(2, int(np.ceil(self.size / 4)))
        base_noise = self.rng.normal(0, hilliness, (coarse_size, coarse_size))
        zoom = self.size / coarse_size
        base_noise = scipy.ndimage.zoom(base_noise, zoom, order=3)
        base_noise = base_noise[: self.size, : self.size]

        # Normalize into the configured physical elevation range.
        zmin, zmax = self.elevation_range
        noise_range = max(float(np.ptp(base_noise)), np.finfo(float).eps)
        dem = (base_noise - base_noise.min()) / noise_range
        dem = zmin + dem * (zmax - zmin)

        # Step 2: Iteratively evolve the terrain with gradual changes
        for iteration in range(self.total_iterations):
            # Generate a low-frequency noise map to modify the existing terrain
            noise = self.rng.normal(0, hilliness, (self.size, self.size))
            noise = scipy.ndimage.gaussian_filter(noise, sigma=hilliness / 2)  # Smooth noise for continuity
            dem += noise * 0.01 * (zmax - zmin)

            # Clip elevations to stay within a reasonable range
            dem = np.clip(dem, zmin, zmax)

            # Step 3: Randomly apply terrain adjustments
            if self.river_freq > 0 and (iteration + 1) % self.river_freq == 0:
                self.carve_river(dem)
            elif self.rng.random() < 0.65:
                self.smooth_dem(dem, self.default_smoothing_strength)
            else:
                self.smooth_dem(dem, self.light_smoothing_strength)

        return dem

    def trim_edges(self, dem):
        """
        Trims the outer edges of the DEM to eliminate edge artifacts.
        """
        tw = int(self.trim_width)
        if tw < 0 or 2 * tw >= min(dem.shape):
            raise ValueError("trim_width must leave at least one interior cell")
        return dem.copy() if tw == 0 else dem[tw:-tw, tw:-tw]

    def smooth_dem(self, dem, strength=1.0):
        """
        Smooths the DEM by averaging selected cells with their neighbors.
        The 'strength' parameter controls how much smoothing is applied.
        A strength of 1.0 applies full smoothing, while lower values retain some roughness.
        """
        strength = float(np.clip(strength, 0.0, 1.0))
        smoothed = scipy.ndimage.gaussian_filter(dem, sigma=1.0, mode="reflect")
        dem[:] = (1.0 - strength) * dem + strength * smoothed

    def carve_river(self, dem):
        """
        Carves a river path from a randomly chosen edge point across the DEM according to a random slope.
        """
        edge_cells = np.concatenate(
            (
                np.column_stack((np.zeros(self.size, dtype=int), np.arange(self.size))),
                np.column_stack(((self.size - 1) * np.ones(self.size, dtype=int), np.arange(self.size))),
                np.column_stack((np.arange(1, self.size - 1), np.zeros(self.size - 2, dtype=int))),
                np.column_stack((np.arange(1, self.size - 1), (self.size - 1) * np.ones(self.size - 2, dtype=int))),
            )
        )
        edge_values = dem[edge_cells[:, 0], edge_cells[:, 1]]
        high_edge = edge_cells[edge_values >= np.quantile(edge_values, 0.7)]
        i, j = high_edge[self.rng.integers(len(high_edge))]
        visited: set[tuple[int, int]] = set()

        for _ in range(self.river_max_steps):
            visited.add((int(i), int(j)))
            dem[i, j] = max(self.elevation_range[0], dem[i, j] - self.river_carve_depth)
            candidates: list[tuple[int, int]] = []
            for di in (-1, 0, 1):
                for dj in (-1, 0, 1):
                    if di == 0 and dj == 0:
                        continue
                    ni, nj = int(i + di), int(j + dj)
                    if (
                        0 <= ni < self.size
                        and 0 <= nj < self.size
                        and (ni, nj) not in visited
                    ):
                        candidates.append((ni, nj))
            if not candidates:
                break
            scores = np.array([dem[ni, nj] for ni, nj in candidates])
            scores += self.rng.uniform(0.0, self.river_carve_depth, len(scores))
            i, j = candidates[int(np.argmin(scores))]
            if len(visited) > 2 and (i in {0, self.size - 1} or j in {0, self.size - 1}):
                dem[i, j] = max(
                    self.elevation_range[0], dem[i, j] - self.river_carve_depth
                )
                break

    def generate_all_dems(self):
        """
        Generate all DEMs as per the specified number.
        """
        for _ in range(self.num_dems):
            dem = self.generate_dem()
            trimmed_dem = self.trim_edges(dem)
            self.dems.append(trimmed_dem)

    def get_dems(self):
        """
        Returns the list of generated DEMs.
        """
        return self.dems
