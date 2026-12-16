# Matched storm-shape comparison

Extended the experiment's existing storm generator with tapered disk,
elongated band, and two-core spatial profiles. A scalar width search
matches each fine-grid effective length to its local Gaussian control
before the existing rainfall projection and routing steps. Archived
Gaussian events provide the control group. The test suite checks matching
of effective length and peak intensity for all three new profiles.

The analysis verifies matching over the archived results and uses the
existing regression and threshold helpers. It compares fixed and
estimated bends on held-out terrains, documents reference rain volumes
by shape, and writes two manuscript figures. The routed outputs and
provenance are separate from the Gaussian sweep.
