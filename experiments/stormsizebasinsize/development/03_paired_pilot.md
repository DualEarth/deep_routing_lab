# Paired pilot

The experiment script owns terrain seeds, storm parameters, spatial
averaging, response-time calibration, hydrograph scores, and serialization.
The lab's existing diffusive solver and DEM generator drive the runs.
One small shared Gaussian profile function keeps the existing moving
rainfall generator and the stationary study pulse on the same formula.

The original design crossed four terrains, three widths, two intensities, and
two coarse supports. That yields 48 comparisons with 24 distinct
reference events. Four independent basin-response runs supply the
response times. The four-resolution design is recorded in
`05_four_resolution_design.md`. The script stores the provenance and reusable
hydrograph/terrain arrays separately from the tabulated scores.

This workflow needs no trained model or generated training dataset.
Its one-cell identity, block-volume balance, independent calibration,
and exact rainfall-rate integration guard against accidental forcing
changes when constructing comparisons.
