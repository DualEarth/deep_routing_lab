"""Flux measurements at a grid-aligned outlet on the model boundary."""

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class BoundaryCrossSection:
    """Exterior face of one outlet cell, or both exterior faces at a corner.

    Cell and shape use (row, column) order. Signed positive flux is outward.
    """

    shape: tuple[int, int]
    cell: tuple[int, int]

    def __post_init__(self) -> None:
        height, width = self.shape
        row, col = self.cell
        if min(self.shape) < 2 or not (0 <= row < height and 0 <= col < width):
            raise ValueError("outlet cell must belong to a grid of at least 2 by 2")
        if row not in (0, height - 1) and col not in (0, width - 1):
            raise ValueError("outlet cell must touch the domain boundary")

    def discharge(self, qx: np.ndarray, qy: np.ndarray, dx: float) -> float:
        """Integrate outward unit-width face fluxes to discharge in m³/s."""
        height, width = self.shape
        row, col = self.cell
        flow = 0.0
        if row == 0:
            flow -= qy[0, col]
        if row == height - 1:
            flow += qy[height, col]
        if col == 0:
            flow -= qx[row, 0]
        if col == width - 1:
            flow += qx[row, width]
        return float(flow * dx)
