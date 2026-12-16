# Precipitation spacing sweep

The main sweep uses six seeds, four storm widths, four intensities, and
29 spacings, yielding 96 reference hydrographs and 2,784 comparisons.
Three seeds from the four-spacing pilot were carried forward. Seed 42
returned from the first pilot, and seeds 29 and 71 augment the terrain
sample. The existing runner accepts a separate rainfall grid and
parallelizes terrains. The router still uses the lab's default
configuration for the main sweep.

We added a regression for a 20 m precipitation grid crossing a 30 m
routing-cell edge. It verifies that fine-scale forcing can change after
projection while conserving total rainfall. Sweep results have their
own output directory so readers can reproduce both experimental designs.

The analysis reports persistent NSE crossings and held-out terrain
errors for continuous log-log broken-line fits. It writes figures from
the archived simulations. A small supplemental run checks whether
the result changes when the terrain and outlet are evaluated at 15 m.

The 20--300 m range uses a single 10 m increment for the Gaussian
experiment and the matched shape analysis. Figure 3 draws its outlet
curves from this range, and the spacing analysis generates the LaTeX
rows for Table 1 directly from the same metrics. These changes are
local to the experiment and use the existing rainfall projection and
router.
