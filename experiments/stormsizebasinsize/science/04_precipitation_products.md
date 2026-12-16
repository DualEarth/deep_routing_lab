# Constructed precipitation

For each fine interval compute the area-weighted mean within square
blocks of side 50, 100, 250, or 500 m. These grids share an origin with
the 30 m routing grid. Use exact overlapping areas to project the means
back to the fine cells. A fine cell crossing a coarse boundary receives
the weighted contribution of both sides. Only in-domain portions of
edge blocks are averaged.
This preserves domain-integrated precipitation at each interval. It can
redistribute water among D8 masks, a mechanism we measure separately.
There is no temporal averaging, interpolated reconstruction, sensor
noise, bias correction, or location perturbation. A coarse spacing
equal to the routing spacing gives the identity.

These are synthetic spatial supports motivated by precipitation
products. Their real grids, processing, and time supports differ.
[NOAA HRRR](https://rapidrefresh.noaa.gov/hrrr/) operates on a nominal
3 km grid and [ORNL Daymet V4](https://daac.ornl.gov/DAYMET/guides/Daymet_SPET.html)
provides daily 1 km data. Neither product is sampled or emulated here.
Repeat the experiment with shifted coarse-grid origins to quantify
alignment effects before generalizing about precipitation resolution.
