"""Evaluate hydrograph fidelity across precipitation spacings."""

from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from run_pilot import PROJECT

PREDICTORS = ("grid_storm", "grid_basin", "unresolved_fraction", "pi_index")
LABELS = {
    "grid_storm": r"Grid / storm, $\Delta/L_s$",
    "grid_basin": r"Grid / basin, $\Delta/L_b$",
    "unresolved_fraction": r"Unresolved fraction, $U_\Delta$",
    "pi_index": r"Composite index, $X$",
}


def load_rows(directory):
    with (directory / "metrics.csv").open(newline="", encoding="utf-8") as file:
        return [{key: float(value) for key, value in row.items()} for row in csv.DictReader(file)]


def event_key(row):
    return row["seed"], row["sigma_m"], row["intensity_mm_h"]


def crossings(rows, target):
    """Bracket the first sampled below-target point that stays below."""
    events = defaultdict(list)
    for row in rows:
        events[event_key(row)].append(row)
    found = []
    for key, event in events.items():
        event.sort(key=lambda row: row["spacing_m"])
        passing = [index for index, row in enumerate(event) if row["nse"] >= target]
        lo = max(passing, default=-1)
        below = event[lo + 1] if lo + 1 < len(event) else None
        found.append({
            "seed": int(key[0]), "sigma_m": key[1], "intensity_mm_h": key[2],
            "last_pass_m": event[lo]["spacing_m"] if lo >= 0 else None,
            "first_persistent_fail_m": below["spacing_m"] if below else None,
            "grid_storm_at_fail": below["grid_storm"] if below else None,
        })
    return found


def fit_curve(x, y, bend=None):
    columns = [np.ones_like(x), x]
    if bend is not None:
        columns.append(np.maximum(x - bend, 0))
    return np.linalg.lstsq(np.column_stack(columns), y, rcond=None)[0]


def predict_curve(x, coefficients, bend=None):
    predicted = coefficients[0] + coefficients[1] * x
    if bend is not None:
        predicted += coefficients[2] * np.maximum(x - bend, 0)
    return predicted


def fit_bend(x, y):
    candidates = np.linspace(*np.quantile(x, [0.15, 0.85]), 45)
    best = None
    for bend in candidates:
        coefficients = fit_curve(x, y, bend)
        loss = np.square(predict_curve(x, coefficients, bend) - y).sum()
        if best is None or loss < best[0]:
            best = loss, float(bend), coefficients
    return best[1:]


def terrain_holdouts(rows, identity_spacing):
    """Compare a linear and continuous broken line on log-log axes."""
    seed = np.array([row["seed"] for row in rows])
    loss = 1 - np.array([row["nse"] for row in rows])
    spacing = np.array([row["spacing_m"] for row in rows])
    scores = {}
    for key in PREDICTORS:
        value = np.array([row[key] for row in rows])
        valid = (loss > 0) & (value > 0) & np.isfinite(loss) & (spacing != identity_spacing)
        x, y = np.log10(value[valid]), np.log10(loss[valid])
        folds = []
        for terrain in np.unique(seed[valid]):
            test = seed[valid] == terrain
            train = ~test
            straight = fit_curve(x[train], y[train])
            bend, broken = fit_bend(x[train], y[train])
            folds.append({
                "terrain": int(terrain), "bend": 10**bend,
                "linear_rmse": float(np.sqrt(np.mean(
                    (predict_curve(x[test], straight) - y[test])**2))),
                "broken_rmse": float(np.sqrt(np.mean(
                    (predict_curve(x[test], broken, bend) - y[test])**2))),
                "slope_before": float(broken[1]),
                "slope_after": float(broken[1] + broken[2]),
            })
        scores[key] = {"folds": folds, **{
            key: float(np.mean([fold[key] for fold in folds]))
            for key in ("linear_rmse", "broken_rmse")
        }}
    return scores


def sensitivity(main, refined):
    base = {(event_key(row), row["spacing_m"]): row for row in main}
    match = [row for row in refined if (event_key(row), row["spacing_m"]) in base]
    paired = [{
        "seed": row["seed"], "sigma_m": row["sigma_m"], "spacing_m": row["spacing_m"],
        "nse_30m": base[event_key(row), row["spacing_m"]]["nse"], "nse_15m": row["nse"],
    } for row in match]
    return paired


def sweep_figure(rows, identity_spacing, path):
    fig, axes = plt.subplots(1, 2, figsize=(8.7, 3.35), layout="constrained")
    widths = sorted({row["sigma_m"] for row in rows})
    palette = ("#a44422", "#87548d", "#3975a6", "#087a6d")
    for sigma, color in zip(widths, palette):
        group = [row for row in rows if row["sigma_m"] == sigma]
        spacings = sorted({row["spacing_m"] for row in group})
        nse = [[row["nse"] for row in group if row["spacing_m"] == spacing]
               for spacing in spacings]
        lo, median, hi = np.quantile(nse, [0.25, 0.5, 0.75], axis=1)
        axes[0].fill_between(spacings, lo, hi, color=color, alpha=0.13)
        effective = np.median([row["storm_length_m"] for row in group])
        axes[0].plot(spacings, median, color=color, label=f"{effective:.0f} m")
        ratio = [row["grid_storm"] for row in group]
        loss = [1 - row["nse"] for row in group]
        positive = np.array(loss) > 0
        axes[1].scatter(np.array(ratio)[positive], np.array(loss)[positive],
                        color=color, alpha=0.19, s=9, linewidths=0)
    axes[0].set(xlabel="Rainfall grid spacing (m)", ylabel="Nash–Sutcliffe efficiency")
    axes[0].axhline(0.9, color="#526071", lw=1, ls="--")
    axes[0].axvline(identity_spacing, color="#75808e", lw=0.9, ls=":")
    axes[0].legend(title="Median storm length", frameon=False, fontsize=8)
    axes[1].set(xscale="log", yscale="log", xlabel=LABELS["grid_storm"],
                ylabel="Hydrograph loss, 1 − NSE")
    axes[1].axhline(0.1, color="#526071", lw=1, ls="--")
    fitted = [row for row in rows if row["spacing_m"] != identity_spacing and row["nse"] < 1]
    x = np.log10([row["grid_storm"] for row in fitted])
    y = np.log10([1 - row["nse"] for row in fitted])
    bend, coefficients = fit_bend(x, y)
    support = np.linspace(x.min(), x.max(), 200)
    axes[1].plot(10**support, 10**predict_curve(support, coefficients, bend),
                 color="#152e48", lw=1.6, label="Pooled broken-line fit")
    axes[1].axvline(10**bend, color="#75808e", lw=0.9, ls=":")
    axes[1].legend(loc="lower right", frameon=False, fontsize=8)
    for ax in axes:
        ax.grid(alpha=0.2)
        ax.set_axisbelow(True)
    fig.savefig(path, dpi=250)
    plt.close(fig)


def terrains_figure(results, path):
    config = json.loads((results / "run_config.json").read_text(encoding="utf-8"))
    seeds = config["design"]["terrain_seeds"]
    area = {basin["seed"]: basin["area_m2"] for basin in json.loads(
        (results / "summary.json").read_text(encoding="utf-8"))["basins"]}
    fig, axes = plt.subplots(2, 3, figsize=(8.0, 5.0), layout="constrained")
    with np.load(results / "hydrographs.npz", allow_pickle=False) as data:
        elevations = [data[f"dem_{seed}"] for seed in seeds]
        vmin = min(dem.min() for dem in elevations)
        vmax = max(dem.max() for dem in elevations)
        for ax, seed, dem in zip(axes.flat, seeds, elevations):
            mask = data[f"mask_{seed}"]
            row, col = data[f"outlet_{seed}"]
            im = ax.imshow(dem, cmap="gist_earth", vmin=vmin, vmax=vmax)
            ax.contour(mask, levels=[0.5], colors=["#ffd078"], linewidths=1)
            ax.scatter(col, row, s=26, color="#940e55", edgecolor="white",
                       linewidths=0.7, clip_on=False)
            ax.set(xticks=[], yticks=[], title=f"Terrain {seed}   |   {area[seed]/1e6:.3f} km²")
    fig.colorbar(im, ax=axes, shrink=0.75, label="Elevation (m)")
    fig.savefig(path, dpi=220)
    plt.close(fig)


def write_spacing_table(rows, path):
    scores = defaultdict(list)
    for row in rows:
        scores[row["spacing_m"]].append((row["nse"], row["peak_ratio"]))
    with path.open("w", encoding="utf-8") as output:
        for spacing, values in sorted(scores.items()):
            nse, peaks = np.array(values).T
            lower, median, upper = np.quantile(nse, [0.25, 0.5, 0.75])
            output.write(
                f"{spacing:g} & {median:.5f} & {lower:.4f}--{upper:.4f} & "
                rf"{np.median(peaks):.3f} & {np.count_nonzero(nse < 0.90)}\\" + "\n"
            )
        output.write("\\bottomrule\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=PROJECT / "results" / "sweep")
    parser.add_argument("--sensitivity", type=Path, default=PROJECT / "results" / "routing_sensitivity")
    parser.add_argument("--figures", type=Path, default=PROJECT / "figures")
    parser.add_argument("--table", type=Path, default=PROJECT / "manuscript" / "spacing_rows.tex")
    args = parser.parse_args()
    rows = load_rows(args.results)
    metadata = json.loads((args.results / "run_config.json").read_text(encoding="utf-8"))
    brackets = {str(target): crossings(rows, target) for target in (0.95, 0.90, 0.80)}
    crossing_summary = {}
    for threshold, cases in brackets.items():
        failed = [case for case in cases if case["first_persistent_fail_m"] is not None]
        crossing_summary[threshold] = {
            "n_right_censored": len(cases) - len(failed),
            "n_left_censored": sum(case["last_pass_m"] is None for case in failed),
            "median_first_fail_m": float(np.median(
                [case["first_persistent_fail_m"] for case in failed])) if failed else None,
            "ratio_quartiles_at_first_fail": np.quantile(
                [case["grid_storm_at_fail"] for case in failed], [0.25, 0.5, 0.75]
            ).tolist() if failed else [],
            "by_width": {
                str(int(width)): {
                    "n_events": sum(case["sigma_m"] == width for case in cases),
                    "n_crossings": sum(case["sigma_m"] == width for case in failed),
                }
                for width in sorted({case["sigma_m"] for case in cases})
            },
        }
    output = {
        "thresholds": brackets,
        "crossing_summary": crossing_summary,
        "terrain_holdouts": terrain_holdouts(rows, metadata["routing_grid_m"]),
        "terrain_holdouts_coarser_than_router": terrain_holdouts(
            [row for row in rows if row["spacing_m"] > metadata["routing_grid_m"]],
            metadata["routing_grid_m"],
        ),
        "routing_sensitivity": sensitivity(rows, load_rows(args.sensitivity)),
    }
    last_spacing = max(row["spacing_m"] for row in rows)
    by_terrain = sorted({row["seed"] for row in rows})
    output["coarsest_spacing_m"] = last_spacing
    output["nse_coarsest_by_terrain"] = {
        str(int(terrain)): float(np.median([
            row["nse"] for row in rows if row["spacing_m"] == last_spacing and row["seed"] == terrain
        ])) for terrain in by_terrain
    }
    (args.results / "transition.json").write_text(json.dumps(output, indent=2) + "\n",
                                                  encoding="utf-8")
    args.figures.mkdir(parents=True, exist_ok=True)
    write_spacing_table(rows, args.table)
    sweep_figure(rows, metadata["routing_grid_m"], args.figures / "spacing_sweep.png")
    terrains_figure(args.results, args.figures / "sweep_terrains.png")


if __name__ == "__main__":
    main()
