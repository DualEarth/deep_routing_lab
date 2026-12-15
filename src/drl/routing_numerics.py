"""Grid operations shared by the overland-flow routers."""

from __future__ import annotations

import numpy as np

from .routing_physics import (
    GRAVITY,
    saint_venant_flux_x,
    saint_venant_flux_y,
    saint_venant_signal_speed,
)


def face_slopes(field: np.ndarray, dx: float) -> tuple[np.ndarray, np.ndarray]:
    """Return x- and y-directed slopes at internal cell faces."""

    return np.diff(field, axis=1) / dx, np.diff(field, axis=0) / dx


def centered_gradient(field: np.ndarray, dx: float) -> tuple[np.ndarray, np.ndarray]:
    """Return cell-centered x and y gradients using second-order interiors."""

    grad_y, grad_x = np.gradient(field, dx, edge_order=1)
    return grad_x, grad_y


def divergence(qx: np.ndarray, qy: np.ndarray, dx: float) -> np.ndarray:
    """Return divergence from face-centered fluxes."""

    return (np.diff(qx, axis=-1) + np.diff(qy, axis=-2)) / dx


def boundary_outflow_rate(qx: np.ndarray, qy: np.ndarray, dx: float) -> float:
    """Integrate net outward unit-width discharge along the domain edge [m³/s]."""

    return float(dx * (np.sum(qx[:, -1] - qx[:, 0]) + np.sum(qy[-1, :] - qy[0, :])))


def assemble_scalar_fluxes(
    qx_internal: np.ndarray,
    qy_internal: np.ndarray,
    depth: np.ndarray,
    boundary: str,
    gravity: float = GRAVITY,
) -> tuple[np.ndarray, np.ndarray]:
    """Place internal discharges on faces and apply a boundary condition."""

    height, width = depth.shape
    qx = np.zeros((height, width + 1), dtype=np.float64)
    qy = np.zeros((height + 1, width), dtype=np.float64)
    qx[:, 1:-1] = qx_internal
    qy[1:-1, :] = qy_internal

    if boundary == "open":
        # A dry exterior state gives a simple critical-outflow approximation.
        c = np.sqrt(gravity * np.maximum(depth, 0.0))
        qx[:, 0] = -0.5 * depth[:, 0] * c[:, 0]
        qx[:, -1] = 0.5 * depth[:, -1] * c[:, -1]
        qy[0, :] = -0.5 * depth[0, :] * c[0, :]
        qy[-1, :] = 0.5 * depth[-1, :] * c[-1, :]
    elif boundary != "closed":
        raise ValueError("boundary must be 'open' or 'closed'")

    return qx, qy


def limit_scalar_outflow(
    qx: np.ndarray,
    qy: np.ndarray,
    depth: np.ndarray,
    rain_rate: np.ndarray,
    dt: float,
    dx: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Limit donor-cell outflow so an explicit update stays non-negative."""

    outgoing = (
        np.maximum(qx[:, 1:], 0.0)
        + np.maximum(-qx[:, :-1], 0.0)
        + np.maximum(qy[1:, :], 0.0)
        + np.maximum(-qy[:-1, :], 0.0)
    )
    available = np.maximum(depth + dt * rain_rate, 0.0)
    required = dt * outgoing / dx
    factor = np.ones_like(depth)
    np.divide(available, required, out=factor, where=required > available)
    factor = np.clip(factor, 0.0, 1.0)

    internal_x = qx[:, 1:-1]
    donor_x = np.where(internal_x >= 0.0, factor[:, :-1], factor[:, 1:])
    qx[:, 1:-1] *= donor_x
    qx[:, 0] *= factor[:, 0]
    qx[:, -1] *= factor[:, -1]

    internal_y = qy[1:-1, :]
    donor_y = np.where(internal_y >= 0.0, factor[:-1, :], factor[1:, :])
    qy[1:-1, :] *= donor_y
    qy[0, :] *= factor[0, :]
    qy[-1, :] *= factor[-1, :]
    return qx, qy


def rusanov_flux(
    left: np.ndarray,
    right: np.ndarray,
    axis: int,
    gravity: float = GRAVITY,
    min_depth: float = 1.0e-8,
) -> np.ndarray:
    """Return a first-order local Lax-Friedrichs (Rusanov) face flux."""

    flux_function = saint_venant_flux_x if axis == 0 else saint_venant_flux_y
    flux_left = flux_function(left, gravity=gravity, min_depth=min_depth)
    flux_right = flux_function(right, gravity=gravity, min_depth=min_depth)
    speed = np.maximum(
        saint_venant_signal_speed(
            left, axis=axis, gravity=gravity, min_depth=min_depth
        ),
        saint_venant_signal_speed(
            right, axis=axis, gravity=gravity, min_depth=min_depth
        ),
    )
    return 0.5 * (flux_left + flux_right) - 0.5 * speed * (right - left)


def assemble_saint_venant_fluxes(
    state: np.ndarray,
    boundary: str,
    gravity: float = GRAVITY,
    min_depth: float = 1.0e-8,
) -> tuple[np.ndarray, np.ndarray]:
    """Construct Saint-Venant fluxes on every grid face."""

    _, height, width = state.shape
    flux_x = np.zeros((3, height, width + 1), dtype=np.float64)
    flux_y = np.zeros((3, height + 1, width), dtype=np.float64)
    flux_x[:, :, 1:-1] = rusanov_flux(
        state[:, :, :-1], state[:, :, 1:], axis=0, gravity=gravity,
        min_depth=min_depth,
    )
    flux_y[:, 1:-1, :] = rusanov_flux(
        state[:, :-1, :], state[:, 1:, :], axis=1, gravity=gravity,
        min_depth=min_depth,
    )

    if boundary == "closed":
        left_ghost = state[:, :, 0].copy()
        left_ghost[1] *= -1.0
        right_ghost = state[:, :, -1].copy()
        right_ghost[1] *= -1.0
        top_ghost = state[:, 0, :].copy()
        top_ghost[2] *= -1.0
        bottom_ghost = state[:, -1, :].copy()
        bottom_ghost[2] *= -1.0
    elif boundary == "open":
        left_ghost = np.zeros_like(state[:, :, 0])
        right_ghost = np.zeros_like(state[:, :, -1])
        top_ghost = np.zeros_like(state[:, 0, :])
        bottom_ghost = np.zeros_like(state[:, -1, :])
    else:
        raise ValueError("boundary must be 'open' or 'closed'")

    flux_x[:, :, 0] = rusanov_flux(
        left_ghost, state[:, :, 0], axis=0, gravity=gravity,
        min_depth=min_depth,
    )
    flux_x[:, :, -1] = rusanov_flux(
        state[:, :, -1], right_ghost, axis=0, gravity=gravity,
        min_depth=min_depth,
    )
    flux_y[:, 0, :] = rusanov_flux(
        top_ghost, state[:, 0, :], axis=1, gravity=gravity,
        min_depth=min_depth,
    )
    flux_y[:, -1, :] = rusanov_flux(
        state[:, -1, :], bottom_ghost, axis=1, gravity=gravity,
        min_depth=min_depth,
    )
    return flux_x, flux_y


def stable_timestep(
    dx: float,
    max_signal_speed: float,
    cfl: float,
    remaining: float,
) -> float:
    """Return a CFL-limited substep no longer than ``remaining``."""

    if max_signal_speed <= 1.0e-12:
        return remaining
    return min(remaining, cfl * dx / max_signal_speed)


def diffusion_timestep(dx: float, diffusivity: float, cfl: float, limit: float) -> float:
    """Apply the explicit diffusion limit for a 2-D square grid."""

    if diffusivity <= 0:
        return limit
    return min(limit, min(cfl, 0.25) * dx**2 / diffusivity)
