# Four-resolution design

Kept the 30 m terrain and solver and implemented separable area overlaps
in the experiment script. This gives exact 50, 100, 250, and 500 m target
supports, including clipped cells at the domain boundary. Routing uses
the conservative projection back to the 30 m cells. Tests check
conservation, identity, and an exact hand-computed nonaligned example.

Added an effective-area storm length and pre-reprojection residual
fraction. These work on arbitrary nonnegative depth rasters and do not
depend on generator parameters. The unit tests include a uniform
non-Gaussian storm footprint. The factorial pilot still uses one
storm family to keep its width and intensity contrasts interpretable.

The expanded design uses three of the original terrain seeds to keep
the reference count within 50. There are 48 reference runs and 192
constructed runs. The section figure uses the stored first terrain
and shows the measured face and dry exterior.
