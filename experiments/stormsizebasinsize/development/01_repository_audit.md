# Repository audit

Reviewed branch `stormsizebasinsize` at `2dca05d` before running the experiment.

| Code path reviewed | Decision for this experiment |
| --- | --- |
| DEM generation and trimming, configuration loader, routing factory | Reuse seeded DEMs and the existing YAML interface. Keep pilot metadata outside the lab configuration. |
| Rain simulator and cloud mask | Reuse the Gaussian spatial profile. Generate a localized pulse inside the chosen basin with a controlled time envelope. The moving-storm API addresses a different question. |
| Catchment computation and plotting | Reuse D8 flow products and terminal border masks. Select one outlet by contributing cell count, without generating all catchment previews. |
| Routing physics, numerics, router classes, and mass check | Reuse diffusive-wave routing and its dry-exterior open boundary. Observe the actual face discharge after the outflow limiter at each substep. |
| Dataset generator, parallel entry point, loader, and manifest | Keep the training pipeline separate. Its sampled depth snapshots cannot recover interval outlet discharge. |
| U-Net, training and validation, toy CNN, notebooks | Keep the paired experiment on the physical router to isolate the impact of rainfall coarsening from training or inference error. |
| Plotting libraries, tensor helpers, and environments | Use the installed scientific stack and standard Matplotlib output. Keep figures specific to this study in the project directory. |
| Existing routing, rainfall, dataset and model tests | Retain the suite and add tests for outlet flux, block aggregation, and metric definitions. |

The current physical router returns one depth map per output interval and
tracks only cumulative *domain-wide* edge outflow. Deriving local discharge
from output depths would miss substep dynamics and flux limiting. The only
experimental capability needed in the library is opt-in measurement of a
grid-aligned boundary section.
