# Outlet and boundary

The one diagnostic site per terrain is the D8 border terminal with the
largest contributing mask. The area is the mask count times cell area.
Ties go to the first row and column. Interior sinks are not eligible
outlets. The D8 graph conditions pits and flats for its topographic
diagnostic. The hydraulic solver still receives the original trimmed DEM
with its local storage and can transfer water across D8 divides.

The section is the exterior face of the terminal pixel, with both faces
included at a corner as one L-shaped section. This is a grid-scale
surface-water discharge, not a surveyed channel or the sum over a basin
perimeter. Its width changes discretely at corners. An open, dry-exterior
boundary has no downstream stage and no incoming water in the diffusive
router. Interior ponding and redistribution remain possible. Selected
discharge is evaluated from fluxes used by the solver, including the
outflow limiter. Positive signed flux is outward.
