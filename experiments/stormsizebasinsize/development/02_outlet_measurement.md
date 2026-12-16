# Outlet measurement

Added one optional boundary section to the existing router constructors
and factory. The cross section holds the exterior face geometry of a
boundary grid cell. Both router families pass their existing mass fluxes
through the same boundary accounting method. When a section is supplied,
the router accumulates its volume and publishes a mean discharge for each
output interval. Existing callers still receive the same depth arrays.

The experiment chooses the site with the existing D8 functions. Core
routing code has no dependency on catchment tools or experiment settings.
Tests cover outward signs, corner contributions, all three routers,
multiple substeps, conservation, and reset behavior.
