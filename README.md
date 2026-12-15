# Deep Routing Lab

Deep Routing Lab follows a storm from a moving rainfall field, across a
synthetic terrain, to a map of surface-water depth. The same case can be routed
with three levels of physical detail and then approximated with a compact
convolutional surrogate.

The central experiment is a form of computational reduction: an explicit
router reaches a water-depth state through many stable time steps, while the
surrogate learns a shorter mapping from terrain and recent rainfall to that
state. Both paths remain visible in the code so their assumptions can be
compared rather than hidden.

## Quick start

Python 3.10 or newer is required.

```bash
python -m pip install -e ".[test]"
pytest -q
```

The routing notebook runs a seeded terrain and storm through all three solvers:

```bash
jupyter notebook notebooks/generate_dem_and_rainfall.ipynb
```

To generate a new surrogate dataset, train, and validate:

```bash
python -m drl.data_generator --config config/config.yaml --workers 0 --clean
python train_deep_router.py
python validate_deep_router.py
```

`--clean` deliberately replaces generated samples in the selected output
directory. Without it, the generator refuses to mix samples made from different
configurations.

Set `rainfall.storm_shape` to `blob` for a moving Gaussian pulse or `flat`
for a moving band. Both shapes can enter from any of eight directions.

Set `dataset.run_catchment_delineation` to `true` to add catchment boundaries,
flow accumulation, and an interactive 3D terrain view alongside each sample's
PNGs. Leave it off for routine training runs. The delineations trace terrain
drainage paths to interior sinks or border outlets. Dataset generation also
reports a water-volume balance for each routed sample, including open-edge loss.

## Three routing choices

| Router | Driving information | Useful when |
| --- | --- | --- |
| `kinematic` | terrain slope and local depth | a fast, directional first look is enough |
| `diffusive` | evolving water-surface slope | ponding and flow reversal should be represented |
| `shallow_water` | depth plus x/y momentum | acceleration and momentum exchange are part of the question |

Select a default in `config/config.yaml`, or construct any router directly:

```python
from drl import create_router

router = create_router("diffusive", dem, "config/config.yaml")
depth_over_time = router.run(rainfall)
```

The solvers share one interface and one set of boundary, roughness, grid, and
time-step controls. They use explicit, vectorized updates intended for short
experiments on modest grids. They are not substitutes for calibrated flood
models or hazard products.

## How the code is organized

- `src/drl/routing_physics.py` contains Manning discharge, Saint-Venant fluxes,
  wave speed, and friction relationships.
- `src/drl/routing_numerics.py` contains face construction, divergence, flux
  limiting, boundary treatment, and CFL and diffusion time-step control.
- `src/drl/overland_router.py` combines those pieces into the three public
  routers.
- `src/drl/dem_generator.py` and `rain_generator.py` create seeded physical
  inputs.
- `src/drl/data_generator.py` produces versioned `.npz` samples and separate
  preview PNGs. Learning always uses the physical arrays, never colormap pixels.
- `src/drl/deep_router.py` contains the compact U-Net surrogate.
- `tests/` checks conservation-related behavior, directional symmetry, native
  model shapes, dataset provenance, and physical array loading.

The manuscript in `readme/drl.pdf` develops the same sequence with figures and
equations, beginning with the explicit rules and ending with the learned
reduction.
