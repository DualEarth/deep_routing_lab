"""Compare storm-shape bends using matched events from the spacing sweep."""

from __future__ import annotations

import json

import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import spearmanr

from analyze_sweep import crossings, event_key, fit_bend, fit_curve, load_rows, predict_curve
from run_pilot import PROJECT, STORM_SHAPES

RESULTS = PROJECT / "results" / "storm_shapes"
NAMES = dict(zip(STORM_SHAPES, ("Gaussian", "Tapered disk", "Elongated band", "Two separated cores")))
COLORS = dict(zip(STORM_SHAPES, ("#185574", "#915133", "#05786e", "#7c5195")))


def log_data(rows, min_spacing):
    selected = [row for row in rows if row["spacing_m"] >= min_spacing
                and row["spacing_m"] != 30 and np.isfinite(row["nse"]) and row["nse"] < 1]
    x = np.log10([row["grid_storm"] for row in selected])
    y = np.log10([1 - row["nse"] for row in selected])
    terrain = np.array([row["seed"] for row in selected])
    return x, y, terrain


def compare_bends(rows, min_spacing):
    x, y, terrain = log_data(rows, min_spacing)
    fixed_bend = np.log10(0.3)
    bends, slopes, errors = [], [], {"straight": [], "fixed_0.3": [], "free_bend": []}
    for seed in np.unique(terrain):
        held = terrain == seed
        x_train, y_train = x[~held], y[~held]
        bend, free = fit_bend(x_train, y_train)
        bends.append(10**bend)
        slopes.append([float(free[1]), float(free[1] + free[2])])
        models = {
            "straight": (fit_curve(x_train, y_train), None),
            "fixed_0.3": (fit_curve(x_train, y_train, fixed_bend), fixed_bend),
            "free_bend": (free, bend),
        }
        for name, (coefficients, knot) in models.items():
            error = predict_curve(x[held], coefficients, knot) - y[held]
            errors[name].append(float(np.sqrt(np.mean(error**2))))
    return {
        "minimum_spacing_m": min_spacing,
        "log_loss_pairs": len(x),
        "fold_bends": bends,
        "fold_slopes": slopes,
        "fold_rmse": errors,
        "mean_rmse": {name: float(np.mean(values)) for name, values in errors.items()},
        "spearman_grid_storm": float(spearmanr(x, y).statistic),
    }


def morphology_figure(by_shape, gauss_results, output):
    seed, sigma = 18, 45
    fig, axes = plt.subplots(2, 4, figsize=(9.2, 5.1), layout="constrained",
                             gridspec_kw={"height_ratios": [1.05, 1]})
    for ax in axes[1, 1:]:
        ax.sharex(axes[1, 0])
        ax.sharey(axes[1, 0])
    for col, (shape, rows) in enumerate(by_shape.items()):
        data_dir = gauss_results if shape == "gaussian" else RESULTS / shape
        with np.load(data_dir / "hydrographs.npz", allow_pickle=False) as data:
            storm = data[f"reference_rain_{seed}_{sigma}"]
        # Rainfall-weighted centroid also places the view between separated cores.
        yy, xx = np.indices(storm.shape)
        row = float(np.sum(yy * storm) / storm.sum())
        column = float(np.sum(xx * storm) / storm.sum())
        coord = (-column * 10 - 5, (storm.shape[1] - column) * 10 - 5,
                 (storm.shape[0] - row) * 10 - 5, -row * 10 - 5)
        ax = axes[0, col]
        map_image = ax.imshow(storm * 50, extent=coord, cmap="Blues", vmin=0, vmax=50)
        ax.set(xlim=(-260, 260), ylim=(260, -260), xticks=[], yticks=[])
        ax.set_title(NAMES[shape], fontsize=10, fontweight="semibold")
        ax.plot([-220, -120], [209, 209], color="#182b44", lw=1.6)
        ax.text(-170, 193, "100 m", ha="center", fontsize=7, color="#182b44")

        ax = axes[1, col]
        x, y, _ = log_data(rows, 40)
        bend, coefficients = fit_bend(x, y)
        support = np.linspace(x.min(), x.max(), 160)
        ax.scatter(10**x, 10**y, color=COLORS[shape], s=8, alpha=0.27, linewidths=0)
        ax.plot(10**support, 10**predict_curve(support, coefficients, bend), color=COLORS[shape], lw=2)
        ax.axvline(0.3, color="0.4", lw=0.9, ls="--")
        ax.axvline(10**bend, color=COLORS[shape], lw=0.9, ls=":")
        ax.set(xscale="log", yscale="log")
        ax.set_xticks([0.15, 0.3, 0.6, 1.2], labels=["0.15", "0.30", "0.60", "1.20"])
        ax.grid(alpha=0.18, which="major")
        if col:
            ax.tick_params(labelleft=False)
    axes[1, 0].set_ylabel("Hydrograph loss, 1 − NSE")
    fig.supxlabel(r"Precipitation spacing / effective storm length, $\Delta/L_s$", fontsize=10)
    fig.colorbar(map_image, ax=axes[0, :], label="Peak rain (mm/h)", shrink=0.84)
    fig.savefig(output, dpi=260, facecolor="white")
    plt.close(fig)


def validation_figure(summary, output):
    fig, axes = plt.subplots(1, 2, figsize=(8.7, 2.75), layout="constrained")
    order = list(summary)
    offsets = [-0.12, -0.04, 0.04, 0.12]
    for i, shape in enumerate(order):
        stats = summary[shape]["coarser_than_router"]
        axes[0].scatter(stats["fold_bends"], i + np.array(offsets), s=22,
                        color=COLORS[shape], alpha=0.85, zorder=3)
        for key, marker, label in (("straight", "o", "Straight"),
                                   ("fixed_0.3", "D", "Fixed 0.30"),
                                   ("free_bend", "^", "Fitted bend")):
            axes[1].scatter(stats["mean_rmse"][key], i, s=30, marker=marker,
                            color=COLORS[shape], edgecolors="white", linewidths=0.5,
                            label=label if i == 0 else None, zorder=3)
    axes[0].axvline(0.3, color="0.45", ls="--", lw=0.9)
    axes[0].set(xlabel=r"Fitted bend, $\Delta/L_s$",
                title="Bend in each training fold")
    axes[1].set(xlabel=r"Held-out RMSE, $\log_{10}(1-\mathrm{NSE})$",
                title="Mean error on held-out terrains")
    axes[1].legend(loc="upper center", bbox_to_anchor=(0.5, -0.22), ncol=3,
                   fontsize=8, frameon=False, labelcolor="#263645")
    for ax in axes:
        ax.set_yticks(range(len(order)), labels=[NAMES[shape] for shape in order])
        ax.set_ylim(len(order) - 0.5, -0.5)
        ax.grid(alpha=0.2)
        ax.set_axisbelow(True)
    axes[1].tick_params(labelleft=False)
    fig.savefig(output, dpi=260, facecolor="white")
    plt.close(fig)


def main():
    gaussian_results = PROJECT / "results" / "sweep"
    combined = {shape: load_rows(RESULTS / shape) for shape in STORM_SHAPES if shape != "gaussian"}
    keys = {event_key(row) for row in combined["disk"]}
    gaussian = [row for row in load_rows(gaussian_results) if event_key(row) in keys]
    by_shape = {"gaussian": gaussian, **combined}
    summary = {}
    base = {(event_key(row), row["spacing_m"]): row for row in gaussian}
    last_spacing = max(row["spacing_m"] for row in gaussian)
    for shape, rows in by_shape.items():
        observed_keys = {(event_key(row), row["spacing_m"]) for row in rows}
        if len(rows) != len(base) or observed_keys != base.keys():
            raise ValueError("shape comparison must match events and spacings")
        for row in rows:
            match = base[event_key(row), row["spacing_m"]]
            if not np.isclose(row["storm_length_m"], match["storm_length_m"], rtol=1e-9):
                raise ValueError("shape comparison must match reference effective storm lengths")
        failures = [event for event in crossings(rows, 0.90)
                    if event["first_persistent_fail_m"] is not None]
        data_dir = gaussian_results if shape == "gaussian" else RESULTS / shape
        with (np.load(data_dir / "hydrographs.npz", allow_pickle=False) as other,
              np.load(gaussian_results / "hydrographs.npz", allow_pickle=False) as reference):
            volumes = [
                other[f"reference_rain_{seed:g}_{sigma:g}"].sum()
                / reference[f"reference_rain_{seed:g}_{sigma:g}"].sum()
                for seed, sigma, _ in sorted(keys)
            ]
        summary[shape] = {
            "n_reference": len(keys),
            "n_pairs": len(rows),
            "n_nse_0.90_crossings": len(failures),
            "all_spacings": compare_bends(rows, 20),
            "coarser_than_router": compare_bends(rows, 40),
            "rain_volume_ratio_to_gaussian": {
                "min": float(np.min(volumes)), "median": float(np.median(volumes)),
                "max": float(np.max(volumes)),
            },
            "coarsest_spacing_m": last_spacing,
            "peak_ratio_median_coarsest": float(np.median([
                row["peak_ratio"] for row in rows if row["spacing_m"] == last_spacing
            ])),
        }
    with (RESULTS / "comparison.json").open("w", encoding="utf-8") as file:
        json.dump(summary, file, indent=2, allow_nan=False)
        file.write("\n")
    morphology_figure(by_shape, gaussian_results, PROJECT / "figures" / "storm_shape_bends.png")
    validation_figure(summary, PROJECT / "figures" / "storm_shape_validation.png")


if __name__ == "__main__":
    main()
