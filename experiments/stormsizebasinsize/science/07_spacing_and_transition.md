# Resolution sweep and transition criteria

Evaluate physical spacings 20–300 m at 10 m increments from a common
10 m reference rainfall raster. The constructed grids have a common
origin and cover the same physical domain. Each field is integrated
directly onto the hydraulic cells. Even precipitation finer than
30 m can redistribute its water across a 30 m routing-cell edge.
The response to the smallest spacings is conditioned on the hydraulic
cell size and the relative alignment of the two rasters.

For a smooth field at small block spacing, locally linear variation
has variance Delta² |grad P|² / 12 over a square. Integrating gives
the leading-order residual fraction proportional to Delta² times the
ratio of gradient energy to field energy. For the infinite untruncated
circular Gaussian this ratio is 1/sigma². This limit explains a gradual
increase in rainfall loss at fine spacings. The nonlinear router and
outlet response determine the shape of the hydrograph loss.

An operational crossing is the interval between the last sampled
spacing at or above a chosen NSE and the next spacing. This convention
requires the event to stay below that NSE at all larger *sampled*
spacings. It accounts for recoveries as blocks move relative to the
storm and outlet. If no crossing is seen by 300 m, report it as
right-censored. If the entire sequence is below the target, report it
as left-censored at 20 m. Use NSE 0.90 as the primary descriptive
cutoff, with 0.95 and 0.80 as sensitivity checks.

A fitted bend is a separate question. Fit a straight line and a
continuous broken line to log10(1 − NSE) against the log10 of each
candidate predictor. Locate the bend using the training terrain data
only. Pick the lowest residual sum of squares over 45 equally spaced
candidate log-predictor values between its 15th and 85th percentiles.
Score both models on the held-out terrain and average fold RMSEs.
The 30 m aggregation is the exact routing-cell mean of the reference
and is equivalent to it by construction. Keep it for threshold
brackets and exclude it from log-loss model fits.
The six folds share training sets and storms within a terrain share
hydrographs. Interpret the errors as descriptive transfer checks.

The routing sensitivity run interpolates elevations linearly to 15 m,
keeps the physical domain and time step, and delineates the maximum
drainage outlet again. Rainfall originates on a 5 m raster. The change
in discretization includes the recalculated mask, storm center, and
width of the measured face. This estimates sensitivity to the combined
workflow at a second resolution.
