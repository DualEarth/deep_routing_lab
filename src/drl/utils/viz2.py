# src/drl/utils/viz.py

import os
import warnings
from pathlib import Path

import imageio
import matplotlib.pyplot as plt
import numpy as np

from drl.utils.tensor_ops import pad_or_crop_array_to_match


# ---------------------------------------------------------------------
# Small utilities
# ---------------------------------------------------------------------

def _ensure_dir(path):
    Path(path).mkdir(parents=True, exist_ok=True)


def _as_numpy(x):
    if hasattr(x, "detach"):
        x = x.detach().cpu().numpy()
    return np.asarray(x)


def _finite_minmax(arr):
    arr = _as_numpy(arr)
    finite = np.isfinite(arr)
    if not finite.any():
        return 0.0, 1.0
    return float(np.nanmin(arr)), float(np.nanmax(arr))


def _global_vmax(arrays, default=1.0):
    vmax = default
    found = False

    for arr in arrays:
        if arr is None:
            continue
        arr = _as_numpy(arr)
        finite = np.isfinite(arr)
        if finite.any():
            vmax = max(vmax, float(np.nanmax(arr)))
            found = True

    return vmax if found else default


def _prepare_dem(dem):
    dem = _as_numpy(dem)

    if dem.ndim == 2:
        return dem.astype(np.float32)

    if dem.ndim == 3:
        # Common cases:
        #   [1, H, W]
        #   [C, H, W] where first channel is elevation
        return dem[0].astype(np.float32)

    if dem.ndim == 4:
        # Common case:
        #   [B, C, H, W]
        return dem[0, 0].astype(np.float32)

    raise ValueError(f"Unsupported DEM shape: {dem.shape}")


def _to_2d_map(arr, name="array", index=0, time_index=0, channel_index=0):
    """
    Convert common model/routing array layouts to one 2D map.

    Supported:
      [H, W]
      [T, H, W] or [C, H, W]
      [B, T, H, W] or [B, C, H, W]
      [B, C, T, H, W]

    This intentionally assumes channel/time are leading dimensions, which is
    consistent with the routing code and PyTorch conventions.
    """
    arr = _as_numpy(arr)

    if arr.ndim == 2:
        return arr.astype(np.float32)

    if arr.ndim == 3:
        # Usually [T, H, W] or [C, H, W].
        i = min(time_index, arr.shape[0] - 1)
        return arr[i].astype(np.float32)

    if arr.ndim == 4:
        # Usually [B, T, H, W] or [B, C, H, W].
        b = min(index, arr.shape[0] - 1)
        t = min(time_index, arr.shape[1] - 1)
        return arr[b, t].astype(np.float32)

    if arr.ndim == 5:
        # Usually [B, C, T, H, W].
        b = min(index, arr.shape[0] - 1)
        c = min(channel_index, arr.shape[1] - 1)
        t = min(time_index, arr.shape[2] - 1)
        return arr[b, c, t].astype(np.float32)

    raise ValueError(f"{name} has unsupported shape: {arr.shape}")


def _match_dem_to_arr(dem, arr, allow_pad_crop=True):
    dem = _prepare_dem(dem)
    arr = _as_numpy(arr)

    if dem.shape == arr.shape:
        return dem

    if not allow_pad_crop:
        raise ValueError(
            f"DEM shape {dem.shape} does not match array shape {arr.shape}. "
            "Refusing to silently pad/crop because this plot is being used "
            "to diagnose alignment."
        )

    warnings.warn(
        f"DEM shape {dem.shape} does not match array shape {arr.shape}; "
        "using pad_or_crop_array_to_match. This may hide alignment problems.",
        RuntimeWarning,
    )
    return pad_or_crop_array_to_match(dem, arr.shape).astype(np.float32)


def _contour_levels(dem, n_contours):
    zmin, zmax = _finite_minmax(dem)

    if zmax <= zmin:
        return None

    return np.linspace(zmin, zmax, n_contours)


def _draw_dem_contours(ax, dem, n_contours=20):
    levels = _contour_levels(dem, n_contours)

    if levels is None:
        return

    ax.contour(
        dem,
        levels=levels,
        colors="black",
        linewidths=0.5,
        alpha=0.6,
    )


def _draw_map(
    ax,
    arr,
    dem=None,
    title=None,
    cmap="Blues",
    vmin=0,
    vmax=None,
    alpha=0.6,
    n_contours=20,
    interpolation="none",
):
    arr = _as_numpy(arr).astype(np.float32)

    if dem is not None:
        _draw_dem_contours(ax, dem, n_contours=n_contours)

    im = ax.imshow(
        arr,
        cmap=cmap,
        vmin=vmin,
        vmax=vmax,
        alpha=alpha,
        interpolation=interpolation,
    )

    if title is not None:
        ax.set_title(title)

    ax.axis("off")
    return im


def _save_figure(fig, path, dpi=150):
    fig.savefig(path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)


def _sorted_frame_paths(out_dir, prefix):
    return sorted(
        os.path.join(out_dir, f)
        for f in os.listdir(out_dir)
        if f.startswith(prefix) and f.endswith(".png")
    )


def _make_gif_from_frames(out_dir, prefix, gif_name, fps=5, cleanup=True):
    frame_paths = _sorted_frame_paths(out_dir, prefix)

    if len(frame_paths) == 0:
        raise FileNotFoundError(
            f"No frames found in {out_dir} with prefix '{prefix}'."
        )

    images = [imageio.v3.imread(f) for f in frame_paths]
    gif_path = os.path.join(out_dir, gif_name)
    imageio.mimsave(gif_path, images, fps=fps)

    if cleanup:
        for f in frame_paths:
            os.remove(f)

    return gif_path


# ---------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------

def plot_comparison(
    y_true,
    y_pred,
    dem,
    index=0,
    save_dir="validation_plots",
    vmin=0,
    vmax=None,
    alpha=0.6,
    n_contours=20,
    cmap="Blues",
):
    """
    Plot true vs. predicted water-depth maps with DEM contours.

    This is intentionally stricter than the routing animation functions:
    it refuses to silently pad/crop the DEM. If this plot looks wrong, we
    want the function to expose shape/alignment issues instead of hiding them.
    """
    _ensure_dir(save_dir)
    save_path = os.path.join(save_dir, f"comparison_{index:03d}.png")

    true_map = _to_2d_map(y_true, "y_true", index=index)
    pred_map = _to_2d_map(y_pred, "y_pred", index=index)

    if true_map.shape != pred_map.shape:
        raise ValueError(
            f"y_true shape {true_map.shape} does not match "
            f"y_pred shape {pred_map.shape}."
        )

    dem_map = _match_dem_to_arr(dem, true_map, allow_pad_crop=False)

    if vmax is None:
        vmax = _global_vmax([true_map, pred_map])

    fig, axes = plt.subplots(1, 2, figsize=(10, 5), sharex=True, sharey=True)

    im = None
    for ax, arr, title in zip(
        axes,
        [true_map, pred_map],
        ["True", "Predicted"],
    ):
        im = _draw_map(
            ax,
            arr,
            dem=dem_map,
            title=f"{title} sample #{index}",
            cmap=cmap,
            vmin=vmin,
            vmax=vmax,
            alpha=alpha,
            n_contours=n_contours,
        )

    cbar_ax = fig.add_axes([0.92, 0.25, 0.015, 0.5])
    fig.colorbar(im, cax=cbar_ax, label="Water Depth")

    plt.tight_layout(rect=[0, 0, 0.9, 1])
    _save_figure(fig, save_path)

    print(f"✅ Comparison image saved to {save_path}")


def save_array_as_image(arr, path, cmap="gray", vmin=None, vmax=None):
    """
    Save a single array as an image.
    """
    arr = _as_numpy(arr)

    parent = os.path.dirname(path)
    if parent:
        _ensure_dir(parent)

    plt.imsave(path, arr, cmap=cmap, vmin=vmin, vmax=vmax)


def save_h(
    h_over_time,
    dem,
    out_dir="outputs/routing",
    vmin=0,
    vmax=None,
    cmap="Blues",
    alpha=0.6,
    n_contours=20,
):
    """
    Save a sequence of water-depth images as PNG frames.
    """
    _ensure_dir(out_dir)

    h_over_time = [_to_2d_map(h, "h") for h in h_over_time]
    dem_map = _match_dem_to_arr(dem, h_over_time[0], allow_pad_crop=True)

    if vmax is None:
        vmax = _global_vmax(h_over_time)

    for t, h in enumerate(h_over_time):
        fig, ax = plt.subplots(figsize=(6, 5))

        im = _draw_map(
            ax,
            h,
            dem=dem_map,
            title=f"Timestep {t}",
            cmap=cmap,
            vmin=vmin,
            vmax=vmax,
            alpha=alpha,
            n_contours=n_contours,
        )

        cbar = plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
        cbar.set_label("Water Depth [L]")

        plt.tight_layout()
        path = os.path.join(out_dir, f"frame_{t:04d}.png")
        _save_figure(fig, path)

    print(f"✅ Routing images saved to {out_dir}")


def make_routing_gif(
    out_dir="outputs/routing",
    gif_name="animation.gif",
    fps=5,
    cleanup=True,
):
    """
    Convert routing PNG frames into a GIF.
    """
    gif_path = _make_gif_from_frames(
        out_dir=out_dir,
        prefix="frame_",
        gif_name=gif_name,
        fps=fps,
        cleanup=cleanup,
    )

    print(f"✅ GIF saved to {gif_path}")


def make_rainfall_gif(
    rain,
    dem,
    out_dir="outputs/rain",
    gif_name="rainfall.gif",
    fps=5,
    cleanup=True,
    n_contours=20,
):
    """
    Create a GIF showing rainfall over DEM contours.
    """
    _ensure_dir(out_dir)

    rain = _as_numpy(rain).astype(np.float32)

    if rain.ndim != 3:
        raise ValueError(f"rain must have shape [T, H, W], got {rain.shape}")

    dem_map = _match_dem_to_arr(dem, rain[0], allow_pad_crop=True)
    vmax = _global_vmax([rain], default=1.0)

    for t in range(rain.shape[0]):
        fig, ax = plt.subplots(figsize=(6, 5))

        im = _draw_map(
            ax,
            rain[t],
            dem=dem_map,
            title=f"Rainfall - Timestep {t}",
            cmap="Blues",
            vmin=0,
            vmax=vmax,
            alpha=1.0,
            n_contours=n_contours,
        )

        cbar = plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
        cbar.set_label("Rainfall Intensity [L/T]")

        plt.tight_layout()
        path = os.path.join(out_dir, f"rain_{t:04d}.png")
        _save_figure(fig, path)

    gif_path = _make_gif_from_frames(
        out_dir=out_dir,
        prefix="rain_",
        gif_name=gif_name,
        fps=fps,
        cleanup=cleanup,
    )

    print(f"✅ Rainfall GIF saved to {gif_path}")


def make_quad_rainfall_gif(
    rain_dict,
    dem,
    out_dir="outputs/rain",
    gif_name="rainfall_quadrants.gif",
    fps=5,
    cleanup=True,
    n_contours=20,
):
    """
    Create a GIF showing rainfall from four directions in a quadrant layout.
    """
    _ensure_dir(out_dir)

    directions = ["north", "south", "east", "west"]

    missing = [d for d in directions if d not in rain_dict]
    if missing:
        raise KeyError(f"rain_dict is missing directions: {missing}")

    rain_dict = {
        d: _as_numpy(rain_dict[d]).astype(np.float32)
        for d in directions
    }

    for d in directions:
        if rain_dict[d].ndim != 3:
            raise ValueError(
                f"rain_dict['{d}'] must have shape [T, H, W], "
                f"got {rain_dict[d].shape}"
            )

    T = max(rain_dict[d].shape[0] for d in directions)
    reference = rain_dict[directions[0]][0]
    dem_map = _match_dem_to_arr(dem, reference, allow_pad_crop=True)
    vmax = _global_vmax(rain_dict.values(), default=1.0)

    ax_map_idx = {
        "north": (0, 0),
        "south": (1, 0),
        "east": (0, 1),
        "west": (1, 1),
    }

    for t in range(T):
        fig, axes = plt.subplots(2, 2, figsize=(10, 9))

        im = None
        for direction in directions:
            ax = axes[ax_map_idx[direction]]
            rainfall = rain_dict[direction]

            if t < rainfall.shape[0]:
                frame = rainfall[t]
            else:
                frame = np.zeros_like(dem_map, dtype=np.float32)

            if frame.shape != dem_map.shape:
                frame = pad_or_crop_array_to_match(frame, dem_map.shape)

            im = _draw_map(
                ax,
                frame,
                dem=dem_map,
                title=f"{direction.capitalize()} (t={t})",
                cmap="Blues",
                vmin=0,
                vmax=vmax,
                alpha=1.0,
                n_contours=n_contours,
            )

        cbar_ax = fig.add_axes([0.92, 0.25, 0.015, 0.5])
        fig.colorbar(im, cax=cbar_ax, label="Rainfall Intensity [L/T]")

        plt.tight_layout(rect=[0, 0, 0.9, 1])
        path = os.path.join(out_dir, f"rainquad_{t:04d}.png")
        _save_figure(fig, path)

    gif_path = _make_gif_from_frames(
        out_dir=out_dir,
        prefix="rainquad_",
        gif_name=gif_name,
        fps=fps,
        cleanup=cleanup,
    )

    print(f"✅ Quadrant rainfall GIF saved to {gif_path}")


def save_h_quads(
    h_dict,
    dem,
    out_dir="outputs/routing",
    vmin=0,
    vmax=None,
    alpha=0.6,
    n_contours=20,
    cmap="Blues",
):
    """
    Save frames showing water-depth evolution from four directions.
    """
    _ensure_dir(out_dir)

    directions = ["north", "south", "east", "west"]

    missing = [d for d in directions if d not in h_dict]
    if missing:
        raise KeyError(f"h_dict is missing directions: {missing}")

    h_dict_2d = {}

    for direction in directions:
        h_dict_2d[direction] = [
            _to_2d_map(h, f"h_dict['{direction}']")
            for h in h_dict[direction]
        ]

    T = max(len(h_dict_2d[d]) for d in directions)
    reference = h_dict_2d[directions[0]][0]
    dem_map = _match_dem_to_arr(dem, reference, allow_pad_crop=True)

    if vmax is None:
        vmax = _global_vmax(
            h
            for direction in directions
            for h in h_dict_2d[direction]
        )

    ax_map_idx = {
        "north": (0, 0),
        "south": (1, 0),
        "east": (0, 1),
        "west": (1, 1),
    }

    for t in range(T):
        fig, axes = plt.subplots(2, 2, figsize=(10, 9))

        im = None
        for direction in directions:
            ax = axes[ax_map_idx[direction]]
            h_list = h_dict_2d[direction]

            if t < len(h_list):
                h = h_list[t]
            else:
                h = np.zeros_like(dem_map, dtype=np.float32)

            if h.shape != dem_map.shape:
                h = pad_or_crop_array_to_match(h, dem_map.shape)

            im = _draw_map(
                ax,
                h,
                dem=dem_map,
                title=f"{direction.capitalize()} (t={t})",
                cmap=cmap,
                vmin=vmin,
                vmax=vmax,
                alpha=alpha,
                n_contours=n_contours,
            )

        cbar_ax = fig.add_axes([0.92, 0.25, 0.015, 0.5])
        fig.colorbar(im, cax=cbar_ax, label="Water Depth [L]")

        plt.tight_layout(rect=[0, 0, 0.9, 1])
        path = os.path.join(out_dir, f"routingquad_{t:04d}.png")
        _save_figure(fig, path)

    print(f"✅ Quadrant routing images saved to {out_dir}")


def make_quad_routing_gif(
    out_dir="outputs/routing",
    gif_name="routing_quads.gif",
    fps=5,
    cleanup=True,
):
    """
    Create a GIF from quadrant routing images.
    """
    gif_path = _make_gif_from_frames(
        out_dir=out_dir,
        prefix="routingquad_",
        gif_name=gif_name,
        fps=fps,
        cleanup=cleanup,
    )

    print(f"✅ Quadrant routing GIF saved to {gif_path}")
