# Storm shape and the fitted bend

The matched comparison uses terrains 7, 18, 42, and 97, the effective
lengths of their 45 and 90 m Gaussian width settings, and a sampled
50 mm/h peak. Each family has eight events over 29 precipitation
spacings. The topographic anchor and 20-minute stationary time envelope
are shared with the Gaussian controls. Any clipping is handled inside the
effective-length calculation. Geometry and total rainfall can both
change across families. Within each fine/coarse pair storm volume is
conserved over the domain.

For normalized radius r, use the squared cosine taper
`cos²(pi * (r - a) / (2 * (1 - a)))` for a < r < 1, with a unit
interior and zero exterior. The circular disk has a = 0.8. The band
has a = 0 and an elliptical footprint with a 4:1 axis ratio.
The two-core field sums two circular a = 0 profiles separated by
2.7 core radii. The band and core pair share a 35-degree orientation
from the positive raster-column axis toward the top of the map.
The experiment uses one orientation and one core separation.

The primary comparison fits the 40–300 m cases, excluding the two
supports at or below the routing-cell size. The sensitivity includes
20 m, and each log-loss fit omits the exact 30 m identity. Leave one
terrain out and compare equal-case RMSE for a straight line, a
continuous broken line at 0.30, and the existing free-bend fit.
Training folds overlap, so their fitted bend range is descriptive.
Use the matched Gaussian subset to account for the narrower sampling
of terrains, scales, and rates.
