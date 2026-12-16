# True storms

Use a stationary circular Gaussian centered at the D8 mask cell nearest
its geometric centroid. The Gaussian extends across the DEM, so some
rain can fall outside the D8 mask. The local profile matches the lab's
Gaussian blob but uses a stationary center and a controlled 20-minute
half-sine envelope. Sigma is 45, 90, 150, or 270 m and the nominal peak
intensity is 25, 50, 75, or 100 mm/h. Samples represent interval-mean rates, with
the sine integrated analytically over each interval.

The pilot crosses the 16 storm settings with three deterministically
seeded terrains. The storm center is fixed within a terrain so location
cannot explain differences between fine and coarse forcing for a pair.
Storm motion, arbitrary placement, multiple cells, and durations
independent of this design remain open factors for a larger experiment.
Sigma is a generator setting. The analysis uses the square root of
effective rain-covered area, which also applies to a uniform patch or
band and is calculated from the fine field.
