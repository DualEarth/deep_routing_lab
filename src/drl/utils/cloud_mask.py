# src/drl/utils/cloud_mask.py

import numpy as np


def draw_ellipse_mask(mask, center, axes, angle):
    """Draw a filled ellipse onto a binary mask using NumPy only."""
    H, W = mask.shape
    cy, cx = center
    ay, ax = axes
    angle = np.deg2rad(angle)

    y, x = np.ogrid[:H, :W]
    x_shifted = x - cx
    y_shifted = y - cy

    cos_a = np.cos(angle)
    sin_a = np.sin(angle)

    x_rot = x_shifted * cos_a + y_shifted * sin_a
    y_rot = -x_shifted * sin_a + y_shifted * cos_a

    ellipse_mask = ((x_rot / ax) ** 2 + (y_rot / ay) ** 2) <= 1
    mask[ellipse_mask] = 1
    return mask


def generate_elliptical_cloud_mask(
    shape,
    max_coverage=0.3,
    max_ellipses=2,
    rng=None,
):
    """
    Generate a binary cloud mask with elliptical shadows (NumPy-only).

    Args:
        shape (tuple): (H, W) of the image
        max_coverage (float): Maximum fraction of image area to be occluded (0 to 1)
        max_ellipses (int): Max number of ellipses to draw

    Returns:
        np.ndarray: Binary mask (1 = occluded, 0 = visible)
    """
    if not 0 <= max_coverage <= 1:
        raise ValueError("max_coverage must be between 0 and 1")
    if max_ellipses < 1:
        raise ValueError("max_ellipses must be positive")
    rng = np.random.default_rng() if rng is None else rng
    H, W = shape
    mask = np.zeros((H, W), dtype=np.uint8)

    num_ellipses = int(rng.integers(1, max_ellipses + 1))
    max_area = int(max_coverage * H * W)

    for _ in range(num_ellipses):
        if np.count_nonzero(mask) >= max_area:
            break

        cx = int(rng.integers(0, W))
        cy = int(rng.integers(0, H))
        ax = int(rng.integers(max(1, W // 20), max(2, W // 5 + 1)))
        ay = int(rng.integers(max(1, H // 20), max(2, H // 5 + 1)))
        angle = float(rng.uniform(0, 360))

        candidate = draw_ellipse_mask(mask.copy(), (cy, cx), (ay, ax), angle)
        if np.count_nonzero(candidate) <= max_area:
            mask = candidate

    return mask
