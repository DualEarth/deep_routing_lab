# src/drl/utils/quality_control.py

import numpy as np


def check_mass_balance(sample_index, rain, h_final, total_boundary_outflow, *, dt, dx):
    """Report and return the volume residual in m³ for a run starting dry.

    Rainfall is in m/s, final depth in m, and boundary outflow in m³.
    """
    cell_area = dx**2
    rainfall_volume = float(np.sum(rain, dtype=np.float64)) * dt * cell_area
    stored_volume = float(np.sum(h_final, dtype=np.float64)) * cell_area
    residual = rainfall_volume - stored_volume - total_boundary_outflow

    status = "passed" if abs(residual) <= max(0.01 * rainfall_volume, 1e-12) else "WARNING"
    print(f"Sample {sample_index:05d} mass balance {status} (residual {residual:.4g} m³).")
    return residual
