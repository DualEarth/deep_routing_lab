# Storm size, basin size, and outlet hydrograph fidelity

This synthetic pilot compares 192 paired hydrographs under fine and spatially
averaged precipitation at 50, 100, 250, and 500 m. The 48 reference events
cross four storm widths and four intensities on three synthetic terrains.
Each terrain has one diagnostic at its largest D8 border-draining basin.
The solver uses SI units, including 30 m routing cells, 60 s output intervals,
rainfall rates in m/s, and outlet discharge in m³/s.

The spacing experiment spans six terrains and 29 rain spacings from 20 m through
300 m at 10 m increments. It builds the reference rain on a 10 m raster. Both the reference
and block-averaged products are conservatively projected to the same 30 m
routing grid. The original four-spacing pilot remains available in the
top-level results directory.

Run from the repository root in an environment with the lab installed:

```bash
python -m pip install -e ".[test]"
python experiments/stormsizebasinsize/run_pilot.py
python experiments/stormsizebasinsize/plot_results.py
python -m pytest -q tests experiments/stormsizebasinsize/test_pilot.py
```

Run and analyze the spacing experiment and the 15 m terrain-grid check:

```bash
cd experiments/stormsizebasinsize
python run_pilot.py --design sweep.json --output results/sweep --workers 4
python run_pilot.py --design routing_sensitivity.json --output results/routing_sensitivity --workers 2
python analyze_sweep.py
```

`results/sweep/transition.json` contains threshold brackets at NSE
0.95, 0.90, and 0.80, plus straight- and broken-line comparisons on held-out
terrains and the paired 30 m versus 15 m scores. A null bracket endpoint
indicates a crossing outside the sampled spacing range. The analysis
generates the spacing and terrain figures and the rows for Table 1.

To rebuild the scale comparison and the outlet examples in Figure 3
from the spacing experiment:

```bash
python plot_results.py --outlet-sweep
```

The matched storm-shape check reuses eight Gaussian references from the
spacing experiment and adds a tapered disk, an elongated band, and two separated
cores. From the experiment directory, regenerate that check after the
Gaussian sweep:

```bash
for shape in disk band two_cores; do
  python run_pilot.py --design storm_shapes.json --storm-shape "$shape" \
    --output "results/storm_shapes/$shape" --workers 2
done
python analyze_storm_shapes.py
```

`results/storm_shapes/comparison.json` records the matched bend fits,
held-out errors, and volume ratios. The corresponding figures are
`storm_shape_bends.png` and `storm_shape_validation.png`.

The runner accepts `--config`, `--design`, and `--output` for a larger
study or alternate settings. Specify a new output directory for each design.
`results/metrics.csv` contains one row per comparison.
`results/half_window_nse.csv` contains the shorter-window scores.
`results/hydrographs.npz` contains interval-midpoint times, outlet series,
DEM arrays, D8 masks, outlet cells, and the unit-peak fine rainfall maps.
`results/run_config.json` records the exact design, model configuration,
its digest, and the numerical library versions. The script uses no random
choices after each seeded DEM is built.

Build the manuscript after generating the figures:

```bash
cd experiments/stormsizebasinsize/manuscript
pdflatex -halt-on-error manuscript.tex
bibtex manuscript
pdflatex -halt-on-error manuscript.tex
pdflatex -halt-on-error manuscript.tex
cp manuscript.pdf storm_size-resolution_basin_size.pdf
```

Both PDF filenames contain the same compiled manuscript.

The `development/` records explain the changes and checks.
The `science/` records hold assumptions, the Buckingham Pi derivation,
and questions for the next experiment.
