"""Make manuscript figures from a completed pilot run."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.cm import ScalarMappable
from matplotlib.colors import Normalize, PowerNorm
from matplotlib.patches import Rectangle

from run_pilot import PROJECT, rainfall_on_router

TRUE, FINE, COARSE = "#142d46", "#127d77", "#c25729"
SECTION = "#940e55"


def support_colors(rows):
    supports = sorted({row["spacing_m"] for row in rows})
    palette = (FINE, "#4c78a8", "#82649b", COARSE)
    if len(supports) > len(palette):
        palette = plt.get_cmap("viridis")(np.linspace(0.1, 0.9, len(supports)))
    return dict(zip(supports, palette))


def save(fig, path):
    fig.savefig(path, dpi=220, facecolor="white")
    plt.close(fig)


def scale_figure(rows, output):
    fig, axes = plt.subplots(1, 4, figsize=(9.4, 3.0), layout="constrained", sharey=True)
    loss = 1 - np.array([row["nse"] for row in rows])
    spacing = np.array([row["spacing_m"] for row in rows])
    norm = Normalize(vmin=spacing.min(), vmax=spacing.max())
    cmap = plt.get_cmap("viridis")
    panels = (("grid_storm", r"Grid / storm, $\Delta/L_s$"),
              ("unresolved_fraction", r"Unresolved rain, $U_\Delta$"),
              ("grid_basin", r"Grid / basin, $\Delta/L_b$"),
              ("pi_index", "Composite index, $X$"))
    for ax, (key, label) in zip(axes, panels):
        values = np.array([row[key] for row in rows])
        valid = (loss > 0) & (values > 0) & np.isfinite(loss)
        ax.scatter(values[valid], loss[valid], c=spacing[valid], cmap=cmap, norm=norm,
                   s=10, linewidths=0, alpha=0.42, rasterized=True)
        ax.set(xscale="log", yscale="log", xlabel=label)
        ax.axhline(0.1, color="0.45", lw=0.8, ls="--")
        ax.grid(alpha=0.2, which="major")
    axes[0].set_ylabel("Hydrograph loss, 1 − NSE")
    fig.colorbar(ScalarMappable(norm=norm, cmap=cmap), ax=axes,
                 label="Rainfall spacing (m)", shrink=0.84,
                 ticks=np.linspace(norm.vmin, norm.vmax, 5))
    save(fig, output / "scale_and_efficiency.png")


def read_metrics(directory):
    with (directory / "metrics.csv").open(encoding="utf-8", newline="") as file:
        return [{key: float(value) for key, value in row.items()} for row in csv.DictReader(file)]


def outlet_figure(project, output):
    sweep = project / "results" / "sweep"
    sweep_rows = read_metrics(sweep)
    spacings = sorted({row["spacing_m"] for row in sweep_rows})
    norm = Normalize(vmin=spacings[0], vmax=spacings[-1])
    cmap = plt.get_cmap("viridis")
    examples = ((97, 45, 100), (7, 45, 25))
    fig, axes = plt.subplots(2, 4, figsize=(10, 5.2), layout="constrained",
                             gridspec_kw={"width_ratios": [1, 1, 1, 2.35]})
    settings = json.loads((sweep / "run_config.json").read_text())
    dx, rain_dx = settings["routing_grid_m"], settings["reference_rain_grid_m"]
    with np.load(sweep / "hydrographs.npz", allow_pickle=False) as data:
        draw_outlet_examples(axes, examples, data, fig, spacings, norm, cmap,
                             dx, rain_dx, sweep_rows)
    fig.colorbar(ScalarMappable(norm=norm, cmap=cmap), ax=axes[:, -1], shrink=0.85,
                 ticks=np.linspace(norm.vmin, norm.vmax, 5), label="Spacing (m)")
    save(fig, output / "outlet_examples.png")


def draw_outlet_examples(axes, examples, data, fig, spacings, norm, cmap,
                         dx, rain_dx, sweep_rows):
    map_spacings = (100, spacings[-1])
    titles = ("Reference", *(f"{spacing:g} m" for spacing in map_spacings))
    for index, ((seed, sigma, intensity), ax_row) in enumerate(zip(examples, axes)):
        event = f"{seed}_{sigma}_{intensity}"
        dem, mask = data[f"dem_{seed}"], data[f"mask_{seed}"]
        fine = data[f"reference_rain_{seed}_{sigma}"] * intensity
        reference = data[f"rain_{seed}_{sigma}"] * intensity
        fields = [reference, *(rainfall_on_router(fine, rain_dx, dx, spacing)[0]
                               for spacing in map_spacings)]
        outlet_row, outlet_col = data[f"outlet_{seed}"]
        for ax, field, title in zip(ax_row[:3], fields, titles):
            # The nonlinear display scale shows both the faint coarse field and the fine peak.
            image = ax.imshow(field, cmap="Blues", norm=PowerNorm(0.45, 0, intensity))
            ax.contour(dem, colors="#596679", linewidths=0.35, levels=8, alpha=0.45)
            ax.contour(mask, levels=[0.5], colors="#a65a23", linewidths=1)
            ax.scatter(outlet_col, outlet_row, c="#940e55", s=27, clip_on=False,
                       edgecolors="white", linewidths=0.6, zorder=5)
            ax.set(xticks=[], yticks=[])
            ax.set_title(title, fontsize=10)
        fig.colorbar(image, ax=ax_row[:3], shrink=0.7, ticks=np.linspace(0, intensity, 3),
                     label="Rain (mm/h)")
        hydro = ax_row[3]
        time = data["time_min"] / 60
        for spacing in spacings:
            hydro.plot(time, data[f"coarse_{event}_{spacing:g}"] * 1000,
                       color=cmap(norm(spacing)), lw=0.95, alpha=0.85)
        hydro.plot(time, data[f"true_{event}"] * 1000, color=TRUE, label="Reference", lw=1.5)
        hydro.set(xlim=(0, time[-1]), ylabel="Outlet discharge (L/s)", xlabel="Event time (h)")
        row = next(row for row in sweep_rows
                   if (row["seed"], row["sigma_m"], row["intensity_mm_h"]) == (seed, sigma, intensity))
        hydro.set_title(f"Terrain {seed} · $L_s$ = {row['storm_length_m']:.0f} m · {intensity} mm/h",
                        fontsize=10)
        hydro.grid(alpha=0.2)
        if index == 0:
            hydro.legend(frameon=False, fontsize=7, ncol=1)


def pilot_outlet_figure(rows, data, dx, output):
    """Draw the discrete-spacing examples from the earlier pilot."""
    colors = support_colors(rows)
    largest = max(colors)
    events = [row for row in rows if row["spacing_m"] == largest]
    picks = (min(events, key=lambda row: row["peak_ratio"]),
             max(events, key=lambda row: row["peak_ratio"]))
    fig, axes = plt.subplots(2, 2, figsize=(8, 5), layout="constrained")
    for row, (rain_ax, hydro_ax) in zip(picks, axes):
        seed, sigma, intensity = (int(row[k]) for k in ("seed", "sigma_m", "intensity_mm_h"))
        event = f"{seed}_{sigma}_{intensity}"
        reference = data[f"rain_{seed}_{sigma}"]
        coarse, _ = rainfall_on_router(reference, dx, dx, largest)
        rain_ax.imshow(coarse * intensity, cmap="Blues", vmin=0, vmax=intensity)
        rain_ax.contour(data[f"mask_{seed}"], levels=[0.5], colors=[COARSE], linewidths=1)
        rain_ax.set(title=f"Terrain {seed} · {largest:g} m rain", xticks=[], yticks=[])
        time = data["time_min"] / 60
        hydro_ax.plot(time, 1000 * data[f"true_{event}"], color=TRUE, label="Reference")
        for spacing, color in colors.items():
            hydro_ax.plot(time, 1000 * data[f"coarse_{event}_{spacing:g}"],
                          color=color, label=f"{spacing:g} m")
        hydro_ax.set(xlabel="Event time (h)", ylabel="Outlet discharge (L/s)")
        hydro_ax.legend(fontsize=7, frameon=False)
    save(fig, output / "outlet_examples_pilot.png")


def cross_section_figure(seed, data, dx, output):
    dem, mask = data[f"dem_{seed}"], data[f"mask_{seed}"]
    row, col = data[f"outlet_{seed}"]
    height, width = dem.shape
    x, y = col * dx, (height - 1 - row) * dx
    half = dx / 2
    edges = (-half, (width - 0.5) * dx, -half, (height - 0.5) * dx)
    faces = []
    if row == 0:
        faces.append(((x-half, x+half), (y+half, y+half), (0, 1)))
    if row == height-1:
        faces.append(((x-half, x+half), (y-half, y-half), (0, -1)))
    if col == 0:
        faces.append(((x-half, x-half), (y-half, y+half), (-1, 0)))
    if col == width-1:
        faces.append(((x+half, x+half), (y-half, y+half), (1, 0)))

    fig, axes = plt.subplots(1, 2, figsize=(8.2, 3.15), layout="constrained")
    for ax in axes:
        ax.set_facecolor("#f0f3f5")
        im = ax.imshow(dem, extent=edges, cmap="gist_earth", interpolation="nearest")
        ax.contour(np.arange(width) * dx, np.arange(height) * dx, mask[::-1],
                   levels=[0.5], colors=["#ffd078"], linewidths=1.2)
        ax.set(xlabel="Easting (m)", ylabel="Northing (m)", aspect="equal")
    axes[0].scatter(x, y, s=33, color=SECTION, edgecolors="white", zorder=5)
    axes[0].add_patch(Rectangle((x-2.5*dx, y-2.5*dx), 5*dx, 5*dx,
                                fill=False, color="white", lw=1.0))
    axes[0].set_title(f"Terrain {seed} · largest D8 outlet basin", fontsize=11)
    axes[1].set(xlim=(x-2.5*dx, x+2.5*dx), ylim=(y-2.5*dx, y+2.5*dx))
    axes[1].set_title("Measured boundary face", fontsize=11)
    axes[1].add_patch(Rectangle((x-half, y-half), dx, dx, fill=False,
                                color="white", lw=1.3))
    for i in range(-2, 4):
        axes[1].axhline(y+(i-0.5)*dx, color="white", alpha=0.35, lw=0.6)
        axes[1].axvline(x+(i-0.5)*dx, color="white", alpha=0.35, lw=0.6)
    for xs, ys, (nx, ny) in faces:
        xx, yy = sum(xs)/2, sum(ys)/2
        axes[1].plot(xs, ys, color=SECTION, lw=3, solid_capstyle="butt")
        axes[1].annotate("", xy=(xx+nx*dx, yy+ny*dx), xytext=(xx, yy),
                         arrowprops={"arrowstyle": "-|>", "color": SECTION, "lw": 1.8})
        axes[1].text(xx+nx*1.35*dx, yy+ny*1.35*dx, "Dry exterior", ha="center",
                     va="center", color=SECTION, fontsize=8)
    fig.colorbar(im, ax=axes, shrink=0.7, label="Elevation (m)")
    save(fig, output / "cross_section.png")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=PROJECT / "results")
    parser.add_argument("--output", type=Path, default=PROJECT / "figures")
    parser.add_argument("--outlet-sweep", action="store_true",
                        help="Draw the scale comparison and outlet examples from the spacing sweep")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    if args.outlet_sweep:
        scale_figure(read_metrics(PROJECT / "results" / "sweep"), args.output)
        outlet_figure(PROJECT, args.output)
        return
    rows = read_metrics(args.results)
    config = json.loads((args.results / "run_config.json").read_text())
    dx = config["lab_config"]["routing"]["dx"]
    scale_figure(rows, args.output)
    with np.load(args.results / "hydrographs.npz", allow_pickle=False) as data:
        pilot_outlet_figure(rows, data, dx, args.output)
        cross_section_figure(int(rows[0]["seed"]), data, dx, args.output)


if __name__ == "__main__":
    main()
