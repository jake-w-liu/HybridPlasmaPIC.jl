# Case 28 — Perpendicular-shock comparison with Hybrid-VPIC

The committed [Hybrid-VPIC deck](shock_perp.cxx) produces a final magnetic
profile and a time series of the transverse-plane means of magnetic field,
electron pressure, ion number density, ion momentum and ion momentum flux.
The runner compares both scalar shock metrics and full perpendicular-shock
profiles against the local [RH-initialized shock](../../src/verification/shock_sweep.jl).

The two setups share perpendicular upstream geometry and normalized ion and
electron beta of one. Hybrid-VPIC drives the shock from a wall in a box with
one resolved transverse direction. The local run is one-dimensional and
starts with the downstream state already loaded. Grid, timestep, particle
count, smoothing, and resistivity differ. The outputs document discrepancies
in this regime. A matched-configuration refinement study remains a separate
acceptance gate. [Completeness plan](../../docs/PLASMA_COMPLETENESS_IMPLEMENTATION_PLAN.md#cap-007--independent-validation-and-comparative-evidence)

## Acceptance and artifacts

[`case_28_hybridvpic_perp_shock`](run.jl) owns these gates:

- At least 20 external profile points.
- External overshoot within `[1.1, 1.5]`.
- External compression no greater than the computed fluid RH compression.
- Relative overshoot difference between the two runs no greater than 25%.
- Relative compression difference no greater than 15%.
- Inferred external shock-frame Mach number within 5% of 6.

The scalar limits above already existed. The updated deck and profile analysis
await an end-to-end build and run on the pinned revision.

[Profile analysis](profiles.jl) uses samples at each integer gyrotime from 12
through 20. It finds the rightmost interior magnetic half-height crossing in
each snapshot, subtracts the resulting front position, and fits a constant
frame speed separately for each code. The analysis interpolates raw moments on
the shared window from −12 to +12 ion inertial lengths in steps of 0.5 and
subtracts the bulk contribution to obtain the six components of the central
ion pressure tensor. Longitudinal velocity is reported relative to the fitted
front speed. Ion velocities in both diagnostic paths receive a half-step
centering correction. Hybrid-VPIC supplies its own transverse averages and its
stored electron pressure. The local perpendicular field evolves only its
longitudinal-grid profile of Bz and has zero Bx and By by construction.
[Hybrid-VPIC ion moments](https://github.com/lanl/vpic-kokkos/blob/08f2a23c62679efd1bc9e11d000dd1c0afbc8c29/src/species_advance/standard/hyb_hydro_p.c) · [Hybrid-VPIC electron pressure](https://github.com/lanl/vpic-kokkos/blob/08f2a23c62679efd1bc9e11d000dd1c0afbc8c29/src/field_advance/standard/hyb_epress.cc)

In addition to the original metrics and final external magnetic profile, the
runner writes raw local snapshots, aligned snapshots from both solvers, the
front history and fit residual, and per-position mean, temporal sample
deviation and paired root-mean-square difference. Temporal sample deviation
describes variation over the window. Sampling uncertainty, alignment
sensitivity, independent published time series, and convergence remain open.

## Running

```bash
bash validation/28_hybridvpic_perp_shock/build_vpic.sh
julia --project=validation validation/28_hybridvpic_perp_shock/run.jl
julia --project=validation validation/28_hybridvpic_perp_shock/plot.jl
```

The builder requires Julia, Git, CMake and a working MPI C/C++ toolchain.
`MPICC`, `MPICXX` and `MPIEXEC` select executable paths; `JULIA` selects the Julia
executable used by the shell wrapper. No tools are installed automatically.
The committed deck is built through upstream CMake's `USER_DECKS` hook and run
on one MPI rank. Release flags include `-fno-strict-aliasing`, as advised in the
pinned upstream README. The source tree remains unmodified.

Both commands use the shared [reference provenance owner](../reference_provenance.jl).
The [source lock](../reference_sources.toml) pins the full Hybrid-VPIC revision
and the checksum of its README, which contains the BSD-3-Clause license.
Each attempt retains the source checkout, deck and `injection.cxx`, actual build
commands/log, compiled program, raw outputs and a TOML checksum manifest. The
runner verifies the manifest and requires both raw outputs before copying it into the
artifact directory as `28_hybridvpic_perp_shock_provenance.toml`.

New attempts live under `reference_cache/`; the older `vpic_build/` directory is
preserved and is not consumed. Changed input, builder or tool identities create
a new attempt. Modified cached artifacts fail visibly. Preserve such an attempt
for inspection and move its cache directory aside to rebuild. The shell builder
also accepts an explicit cache-directory argument. A writer lock prevents
concurrent publication; inspect a stale lock before removal. Failed attempts
never replace the last successful receipt.

Missing tools, failed builds, and missing raw outputs produce a failed
availability metric with the original diagnostic. The scalar point-count gate
and the history reader also surface short or malformed profiles.
The case remains `default=false`, outside the default physics suite. Offline
provenance mutation/failure tests run in the package test suite.

The recorded identities support local cache verification; they do not constitute
a hermetic toolchain or guarantee bitwise agreement across machines. The physics
acceptance limits above are unchanged.
