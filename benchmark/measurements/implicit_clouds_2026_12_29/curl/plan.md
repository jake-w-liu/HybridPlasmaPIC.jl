# Constant fields on distributed implicit grids

The curl of a uniform field vanishes exactly. Preserve that equilibrium,
including the stored field, zero residual and zero iterations, for
Float32 and Float64, on two, four and eight local MPI ranks. Compare
the vacuum endpoint to a serial run and use direct odd trigonometric
cardinal derivatives in 256-bit arithmetic. Check a unit transverse
jump with a large offset spanning ranks against those derivatives.
Retain the original 128 epsilon tolerance and include both field signs.

Use the unmodified coupled charged-wave driver to compare control
and changed two-rank configurations, with the driver's ABBAABBABAAB
order and six samples per arm. Retain all timings and allocations.
Require all order and accuracy tests, retain both 1.5 screens on
time and allocation and report the extra collective and storage.
The host is shared. These costs measure a single local layout.
