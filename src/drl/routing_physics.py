"""Physical relationships used by the overland-flow routers.

The functions in this module contain equations, not grid bookkeeping. Keeping
them independent of the time integrators makes it easier to compare what each
router assumes about the flow.
"""

from __future__ import annotations

import numpy as np


GRAVITY = 9.81


def manning_discharge(
    upstream_depth: np.ndarray,
    surface_slope: np.ndarray,
    manning_n: float,
) -> np.ndarray:
    """Return unit-width discharge from Manning's equation.

    Positive discharge follows the positive array direction. ``surface_slope``
    is the rise in hydraulic potential per unit horizontal distance.
    """

    depth = np.maximum(upstream_depth, 0.0)
    return (
        -np.sign(surface_slope)
        * depth ** (5.0 / 3.0)
        * np.sqrt(np.abs(surface_slope))
        / manning_n
    )


def manning_diffusivity(
    upstream_depth: np.ndarray,
    surface_slope: np.ndarray,
    manning_n: float,
    slope_floor: float,
) -> np.ndarray:
    """Return D [m²/s] for q = -D * slope with a bounded near-flat limit."""

    slope_scale = np.sqrt(np.maximum(np.abs(surface_slope), slope_floor))
    return upstream_depth ** (5.0 / 3.0) / (manning_n * slope_scale)


def saint_venant_flux_x(
    state: np.ndarray,
    gravity: float = GRAVITY,
    min_depth: float = 1.0e-8,
) -> np.ndarray:
    """Physical x-flux for the two-dimensional Saint-Venant equations."""

    h, hu, hv = state
    wet = h > min_depth
    u = np.divide(hu, h, out=np.zeros_like(h), where=wet)
    v = np.divide(hv, h, out=np.zeros_like(h), where=wet)
    return np.stack((hu, hu * u + 0.5 * gravity * h * h, hu * v))


def saint_venant_flux_y(
    state: np.ndarray,
    gravity: float = GRAVITY,
    min_depth: float = 1.0e-8,
) -> np.ndarray:
    """Physical y-flux for the two-dimensional Saint-Venant equations."""

    h, hu, hv = state
    wet = h > min_depth
    u = np.divide(hu, h, out=np.zeros_like(h), where=wet)
    v = np.divide(hv, h, out=np.zeros_like(h), where=wet)
    return np.stack((hv, hu * v, hv * v + 0.5 * gravity * h * h))


def saint_venant_signal_speed(
    state: np.ndarray,
    axis: int,
    gravity: float = GRAVITY,
    min_depth: float = 1.0e-8,
) -> np.ndarray:
    """Return the gravity-wave signal speed normal to a cell face."""

    h = state[0]
    momentum = state[1] if axis == 0 else state[2]
    velocity = np.divide(
        momentum,
        h,
        out=np.zeros_like(h),
        where=h > min_depth,
    )
    return np.abs(velocity) + np.sqrt(gravity * np.maximum(h, 0.0))


def manning_friction_factor(
    h: np.ndarray,
    hu: np.ndarray,
    hv: np.ndarray,
    manning_n: float,
    gravity: float = GRAVITY,
    min_depth: float = 1.0e-8,
) -> np.ndarray:
    """Return the semi-implicit Manning momentum damping coefficient."""

    wet = h > min_depth
    u = np.divide(hu, h, out=np.zeros_like(h), where=wet)
    v = np.divide(hv, h, out=np.zeros_like(h), where=wet)
    speed = np.hypot(u, v)
    return np.divide(
        gravity * manning_n * manning_n * speed,
        np.maximum(h, min_depth) ** (4.0 / 3.0),
    )
