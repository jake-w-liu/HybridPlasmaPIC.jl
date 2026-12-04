# Moment storage validation

Moment deposition preflights its buffers before modifying outputs, scratch
or particles. A workspace that overlaps a particle weight can corrupt
both the stored macro-weight and the derived moment. The common moment
owner requires:

- Grid outputs and scratch with the expected dimensions and independent
  writable storage.
- Particle scratch with the expected element type, axes and length,
  independent of grid arrays and every population's input arrays.
- Admission of every population and destination before clearing or
  accumulating results. Independent writable views and documented
  sequential scratch reuse remain valid.

Serial and MPI moment paths share the storage checks. The MPI path
communicates predictable input rejection before deposition and reduction.
Density weighting, charge weighting and normalization retain their
respective numerical owners.
[Moment storage validation](../src/coupling/moments.jl).
[MPI moment publication](../src/parallel/mpi.jl).

## Verification scope

The recorded repair `d2c3da7` covered weight, position, velocity, output
and cross-population overlap, including late invalid components and
populations. Its real two-rank checks exercised one-rank rejection and
subsequent valid reuse. The recorded resource comparison retained the
existing allocation gate and checked complete ordinary outputs. The
pre-consolidation record at `85fa93ec` retains measured counts and
the test-fixture correction.
[Serial controls](../test/test_moment_storage.jl).
[MPI controls](../test/test_moment_storage_mpi.jl).
