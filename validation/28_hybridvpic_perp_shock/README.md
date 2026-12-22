# Case 28 — Perpendicular-shock comparison with Hybrid-VPIC

The committed [Hybrid-VPIC deck](shock_perp.cxx) writes a final magnetic profile
and, every 1/Ω_ci, transverse-plane means of the magnetic field, electron
pressure, ion density, ion momentum and ion momentum flux. The runner compares
scalar shock metrics and aligned shock profiles against the local
[RH-initialized shock](../../src/verification/shock_sweep.jl)
(`run_perp_shock_rh`).

Both setups are perpendicular with ion and electron beta of one, but they are
not matched configurations:

| | Hybrid-VPIC | Local (`run_perp_shock_rh`) |
|---|---|---|
| Driving | reflecting wall, upstream drift 4 v_A | downstream RH state loaded at start |
| Geometry | 200 × 1 × 8 cells, 200 × 1 × 8 d_i | 1-D, 320 cells over 200 d_i |
| Particles per cell | 50 | 96 |
| Δt Ω_ci, end time | 0.005, 30 | 0.02, 20 |
| Dissipation | η = 0.001, hyper-resistivity, resistive boundary layers, smoothing | η = 0.02 |

The local run uses the shock-frame Mach number inferred from Hybrid-VPIC.

## Gates

[`case_28_hybridvpic_perp_shock`](run.jl) passes when:

- the external profile has at least 20 points;
- the external overshoot lies in `[1.1, 1.5]`;
- the external compression does not exceed the fluid Rankine–Hugoniot compression;
- the local and external overshoots differ by at most 25% (relative);
- the local and external compressions differ by at most 15% (relative);
- the inferred external shock-frame Mach number is within 5% of 6.

The [hosted build and run](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/50443741656)
passed all six gates at `4c40de80`.

| | Hybrid-VPIC | Local | Relative difference |
|---|---:|---:|---:|
| Overshoot | 1.208 | 1.425 | 17.9% |
| Compression | 3.013 | 3.176 | 5.4% |
| Shock-frame Mach number | 5.967 | | |

The overshoot difference uses most of its 25% limit. The setups differ in
driving, resolution and dissipation, so it does not isolate a solver error.

## Profile comparison (descriptive, not gated)

[`profiles.jl`](profiles.jl) samples both runs at each integer gyrotime from 12
through 20. In each snapshot it finds the rightmost interior half-height
crossing of `B_z`, fits a constant front speed per code, and interpolates the
moments onto a shared window from −12 to +12 d_i in steps of 0.5. Bulk flow is
subtracted to form the six ion pressure-tensor components, and the longitudinal
velocity is reported in the fitted shock frame. Ion velocities are half-step
centred in both codes. Hybrid-VPIC supplies its own transverse averages and
electron pressure
([ion moments](https://github.com/lanl/vpic-kokkos/blob/08f2a23c62679efd1bc9e11d000dd1c0afbc8c29/src/species_advance/standard/hyb_hydro_p.c),
[electron pressure](https://github.com/lanl/vpic-kokkos/blob/08f2a23c62679efd1bc9e11d000dd1c0afbc8c29/src/field_advance/standard/hyb_epress.cc)).
The local 1-D field evolves only `B_z`; its `B_x` and `B_y` are zero.

Besides the metric CSV, the external `B_z` profile and the provenance record
`28_hybridvpic_perp_shock_provenance.toml`, the runner writes raw local
snapshots, aligned snapshots from both codes, the front history with its fit
residual, and per-position means, temporal sample deviations and paired RMS
differences. These outputs do not establish sampling uncertainty, alignment
sensitivity, convergence or physical equivalence.

## Running

The case is `default=false`.

```bash
bash validation/28_hybridvpic_perp_shock/build_vpic.sh   # optional: run.jl builds on demand
julia --project=validation validation/28_hybridvpic_perp_shock/run.jl
julia --project=validation validation/28_hybridvpic_perp_shock/plot.jl
```

Building needs Julia, Git, CMake and an MPI C/C++ toolchain. `MPICC`, `MPICXX`
and `MPIEXEC` select those executables (defaults `mpicc`, `mpicxx`, `mpirun`);
`JULIA` selects the Julia executable used by the shell wrapper. Nothing is
installed automatically. The deck is built through upstream CMake's
`USER_DECKS` hook with `-fno-strict-aliasing` and run on one MPI rank; the
upstream source tree is left unmodified. `build_vpic.sh` accepts an optional
cache-directory argument.

## Reference provenance

`build_vpic.sh` and `run.jl` both use
[`reference_provenance.jl`](../reference_provenance.jl). The
[source lock](../reference_sources.toml) pins the full Hybrid-VPIC commit and the
checksum of its README, which carries the BSD-3-Clause license. Each attempt
under `reference_cache/` keeps the source checkout, deck, `injection.cxx`, build
log, compiled program, both raw outputs and a TOML checksum manifest; the runner
verifies the manifest before reading the outputs. Cache, lock and failure
handling are the same as in
[case 27](../27_nhds_dispersion_comparison/README.md#reference-provenance):
missing tools, a failed build or a missing raw output give a failed
availability metric, never a skip. Offline provenance failure tests are in
`validation/test/reference_provenance.jl`.
