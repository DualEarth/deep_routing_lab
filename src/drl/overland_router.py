"""Fast, inspectable overland-flow routers.

Three routers expose the same interface:

``KinematicWaveRouter``
    Uses terrain slope and Manning discharge. It is the fastest option.
``DiffusiveWaveRouter``
    Uses water-surface slope, allowing backwater and spreading effects.
``ShallowWaterRouter``
    Retains depth and both momentum components of the Saint-Venant equations.

The implementations favor short runtimes and readable numerical methods over
high-order accuracy. They are suitable for controlled synthetic experiments,
not site-specific flood-hazard decisions.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from pathlib import Path

import numpy as np
from tqdm import tqdm

from .cross_section import BoundaryCrossSection
from .routing_numerics import (
    assemble_saint_venant_fluxes,
    assemble_scalar_fluxes,
    boundary_outflow_rate,
    centered_gradient,
    diffusion_timestep,
    divergence,
    face_slopes,
    limit_scalar_outflow,
    stable_timestep,
)
from .routing_physics import (
    GRAVITY,
    manning_diffusivity,
    manning_discharge,
    manning_friction_factor,
)
from .utils.config_loader import load_config


class BaseOverlandRouter(ABC):
    """Shared configuration and time integration for overland routers."""

    name = "base"

    def __init__(
        self,
        dem: np.ndarray,
        config_path: str | Path,
        *,
        cross_section: BoundaryCrossSection | None = None,
    ):
        self.dem = np.asarray(dem, dtype=np.float64)
        if self.dem.ndim != 2 or not np.isfinite(self.dem).all():
            raise ValueError("dem must be a finite two-dimensional array")

        config = load_config(config_path)["routing"]
        self.dx = float(config["dx"])
        self.dt = float(config["dt"])
        self.n = float(config["manning_n"])
        self.cfl = float(config.get("cfl", 0.4))
        self.boundary = str(config.get("boundary", "open"))
        self.drain_steps = int(config.get("drain_steps", 0))
        self.min_depth = float(config.get("min_depth", 1.0e-7))
        self.max_substeps = int(config.get("max_substeps", 256))
        self.gravity = float(config.get("gravity", GRAVITY))

        if self.dx <= 0 or self.dt <= 0 or self.n <= 0:
            raise ValueError("dx, dt, and manning_n must be positive")
        if not 0 < self.cfl <= 1:
            raise ValueError("cfl must be in (0, 1]")
        if self.boundary not in {"open", "closed"}:
            raise ValueError("boundary must be 'open' or 'closed'")

        if cross_section is not None and cross_section.shape != self.dem.shape:
            raise ValueError("cross section must match the DEM shape")
        self.cross_section = cross_section
        self.reset()

    @abstractmethod
    def reset(self) -> None:
        """Reset the router state to a dry surface."""
        self.h_over_time: list[np.ndarray] = []
        self.total_boundary_outflow = 0.0  # m³ since the last reset
        self.section_volume = 0.0  # net m³ since the last reset
        self.section_discharge: list[float] = []  # interval-mean m³/s from run()

    def _record_boundary_flux(self, qx: np.ndarray, qy: np.ndarray, dt: float) -> None:
        if self.boundary == "open":
            self.total_boundary_outflow += dt * boundary_outflow_rate(qx, qy, self.dx)
            if self.cross_section is not None:
                self.section_volume += dt * self.cross_section.discharge(qx, qy, self.dx)

    @abstractmethod
    def step(self, rain_input: np.ndarray) -> np.ndarray:
        """Advance by one configured model timestep."""

    def _validate_rain(self, rain_input: np.ndarray) -> np.ndarray:
        rain = np.asarray(rain_input, dtype=np.float64)
        if rain.shape != self.dem.shape:
            raise ValueError(
                f"rain shape {rain.shape} does not match DEM shape {self.dem.shape}"
            )
        if not np.isfinite(rain).all() or np.any(rain < 0):
            raise ValueError("rainfall must be finite and non-negative")
        return rain

    def run(
        self,
        rainfall_3d: np.ndarray,
        *,
        drain_steps: int | None = None,
        reset: bool = True,
        progress: bool = False,
    ) -> np.ndarray:
        """Route rainfall and return exactly one depth map per model timestep."""

        rain = np.asarray(rainfall_3d, dtype=np.float64)
        if rain.ndim != 3 or rain.shape[1:] != self.dem.shape:
            raise ValueError(
                "rainfall_3d must have shape [time, height, width] matching the DEM"
            )
        if reset:
            self.reset()

        extra = self.drain_steps if drain_steps is None else int(drain_steps)
        if extra < 0:
            raise ValueError("drain_steps must be non-negative")
        forcing = np.concatenate(
            (rain, np.zeros((extra, *self.dem.shape), dtype=np.float64)),
            axis=0,
        )

        self.h_over_time = []
        self.section_discharge = []
        iterator = tqdm(forcing, desc=f"{self.name} routing", disable=not progress)
        for rain_frame in iterator:
            previous_volume = self.section_volume
            self.h_over_time.append(self.step(rain_frame).copy())
            if self.cross_section is not None:
                self.section_discharge.append((self.section_volume - previous_volume) / self.dt)
        return np.asarray(self.h_over_time)


class _ManningWaveRouter(BaseOverlandRouter):
    """Shared scalar-depth solver for kinematic and diffusive waves."""

    diffusion_slope_floor: float | None = None

    @abstractmethod
    def _hydraulic_potential(self) -> np.ndarray:
        """Return the potential whose gradient drives discharge."""

    def reset(self) -> None:
        super().reset()
        self.h = np.zeros_like(self.dem, dtype=np.float64)

    def _face_discharges(self) -> tuple[np.ndarray, np.ndarray, float]:
        potential = self._hydraulic_potential()
        slope_x, slope_y = face_slopes(potential, self.dx)
        upstream_x = np.where(slope_x <= 0.0, self.h[:, :-1], self.h[:, 1:])
        upstream_y = np.where(slope_y <= 0.0, self.h[:-1, :], self.h[1:, :])
        slope_floor = self.diffusion_slope_floor
        if slope_floor is not None:
            diffusivity_x = manning_diffusivity(upstream_x, slope_x, self.n, slope_floor)
            diffusivity_y = manning_diffusivity(upstream_y, slope_y, self.n, slope_floor)
            max_diffusivity = max(
                diffusivity_x.max(initial=0.0), diffusivity_y.max(initial=0.0)
            )
            return -diffusivity_x * slope_x, -diffusivity_y * slope_y, float(max_diffusivity)
        return (
            manning_discharge(upstream_x, slope_x, self.n),
            manning_discharge(upstream_y, slope_y, self.n),
            0.0,
        )

    def step(self, rain_input: np.ndarray) -> np.ndarray:
        rain = self._validate_rain(rain_input)
        remaining = self.dt
        substeps = 0

        while remaining > 1.0e-12:
            qx_internal, qy_internal, max_diffusivity = self._face_discharges()
            qx, qy = assemble_scalar_fluxes(
                qx_internal,
                qy_internal,
                self.h,
                boundary=self.boundary,
                gravity=self.gravity,
            )

            max_depth = max(float(np.max(self.h)), self.min_depth)
            max_flux_speed = max(
                float(np.max(np.abs(qx))) / max_depth,
                float(np.max(np.abs(qy))) / max_depth,
            )
            gravity_speed = float(np.sqrt(self.gravity * np.max(self.h)))
            dt_sub = stable_timestep(
                self.dx,
                max_flux_speed + gravity_speed,
                self.cfl,
                remaining,
            )
            dt_sub = diffusion_timestep(self.dx, max_diffusivity, self.cfl, dt_sub)
            qx, qy = limit_scalar_outflow(
                qx,
                qy,
                self.h,
                rain,
                dt_sub,
                self.dx,
            )
            self.h += dt_sub * (rain - divergence(qx, qy, self.dx))
            self._record_boundary_flux(qx, qy, dt_sub)
            self.h = np.maximum(self.h, 0.0)
            remaining -= dt_sub
            substeps += 1
            if substeps > self.max_substeps:
                raise RuntimeError(
                    "routing exceeded max_substeps; reduce dt or increase dx"
                )
        return self.h


class KinematicWaveRouter(_ManningWaveRouter):
    """Fast router driven by fixed terrain slope."""

    name = "kinematic"

    def _hydraulic_potential(self) -> np.ndarray:
        return self.dem


class DiffusiveWaveRouter(_ManningWaveRouter):
    """Manning router driven by the evolving water-surface slope."""

    name = "diffusive"
    # Use a linear flux response below this dimensionless water-surface slope.
    diffusion_slope_floor = 1.0e-4

    def _hydraulic_potential(self) -> np.ndarray:
        return self.dem + self.h


class ShallowWaterRouter(BaseOverlandRouter):
    """First-order finite-volume solver for the 2-D Saint-Venant equations."""

    name = "shallow-water"

    def reset(self) -> None:
        super().reset()
        self.state = np.zeros((3, *self.dem.shape), dtype=np.float64)
        self.h = self.state[0]

    def _max_signal_speed(self) -> float:
        h, hu, hv = self.state
        wet = h > self.min_depth
        u = np.divide(hu, h, out=np.zeros_like(h), where=wet)
        v = np.divide(hv, h, out=np.zeros_like(h), where=wet)
        c = np.sqrt(self.gravity * np.maximum(h, 0.0))
        return float(np.max(np.abs(u) + np.abs(v) + 2.0 * c))

    def step(self, rain_input: np.ndarray) -> np.ndarray:
        rain = self._validate_rain(rain_input)
        remaining = self.dt
        substeps = 0
        bed_grad_x, bed_grad_y = centered_gradient(self.dem, self.dx)

        while remaining > 1.0e-12:
            dt_sub = stable_timestep(
                self.dx,
                self._max_signal_speed(),
                self.cfl,
                remaining,
            )
            flux_x, flux_y = assemble_saint_venant_fluxes(
                self.state,
                boundary=self.boundary,
                gravity=self.gravity,
                min_depth=self.min_depth,
            )
            self.state -= dt_sub * divergence(flux_x, flux_y, self.dx)
            self.state[0] += dt_sub * rain
            self._record_boundary_flux(flux_x[0], flux_y[0], dt_sub)

            h, hu, hv = self.state
            h[:] = np.maximum(h, 0.0)
            hu -= dt_sub * self.gravity * h * bed_grad_x
            hv -= dt_sub * self.gravity * h * bed_grad_y

            dry = h <= self.min_depth
            # Damp momentum in near-dry cells while retaining their water volume.
            hu[dry] = 0.0
            hv[dry] = 0.0

            damping = 1.0 + dt_sub * manning_friction_factor(
                h,
                hu,
                hv,
                self.n,
                gravity=self.gravity,
                min_depth=self.min_depth,
            )
            hu /= damping
            hv /= damping

            if not np.isfinite(self.state).all():
                raise FloatingPointError("non-finite Saint-Venant state")

            remaining -= dt_sub
            substeps += 1
            if substeps > self.max_substeps:
                raise RuntimeError(
                    "routing exceeded max_substeps; reduce dt or increase dx"
                )
        return self.h


def create_router(
    router_name: str,
    dem: np.ndarray,
    config_path: str | Path,
    *,
    cross_section: BoundaryCrossSection | None = None,
) -> BaseOverlandRouter:
    """Construct a router by its concise configuration name."""

    normalized = router_name.lower().replace("_", "-")
    router_types = {
        "kinematic": KinematicWaveRouter,
        "simple": KinematicWaveRouter,
        "diffusive": DiffusiveWaveRouter,
        "shallow-water": ShallowWaterRouter,
        "saint-venant": ShallowWaterRouter,
        "momentum": ShallowWaterRouter,
    }
    try:
        router_type = router_types[normalized]
    except KeyError as exc:
        choices = ", ".join(sorted(router_types))
        raise ValueError(f"unknown router '{router_name}'; choose from {choices}") from exc
    return router_type(dem, config_path, cross_section=cross_section)
