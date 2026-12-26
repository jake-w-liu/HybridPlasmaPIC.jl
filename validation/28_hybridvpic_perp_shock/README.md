# Case 28 — A perpendicular shock in this package and in Hybrid-VPIC

Plasma streams against a wall at four Alfvén speeds, across the magnetic field. The shock that
runs back from the wall is computed with [`PerpShock`](../../src/initial_conditions/reflecting_wall_shock.jl)
and with [Hybrid-VPIC](https://github.com/lanl/vpic-kokkos), an independent hybrid code with
kinetic ions and fluid electrons. Both use the bulk equations and inflow parameters below.
Their field boundary treatments differ. The deck uses conducting faces and nudges the
last two cells toward the upstream field. The local model uses a penalty on the inflow node.

| Quantity | Value in both codes |
| --- | --- |
| Units | density, field, Alfvén speed, ion mass and ion charge of the inflow are one |
| Inflow | speed 4 against the wall, `β_i = β_e = 1` |
| Electrons | `p_e ∝ n^(5/3)`, no inertia |
| Resistivity | 0.5, no hyperresistivity and no smoothing |
| Force on the ions | without the resistive field |
| Box | 100 ion inertial lengths, one dimension |
| Markers | 400 per cell of the inflow |
| Time step | 0.005, here with two field steps |

The [deck](shock_perp.cxx) of Hybrid-VPIC points the shock along x and the field along its y axis,
and rotates its output into the frame used here. This direction matters. In the
[pinned source](https://github.com/lanl/vpic-kokkos/blob/08f2a23c62679efd1bc9e11d000dd1c0afbc8c29/src/field_advance/standard/hyb_advance_e.cc#L94)
the macro `UPDATE_EY` takes the neighbours along z for a difference along x. With the field along z
the resistivity then has no effect in one dimension. The case therefore measures the resistivity
that acted on the field.

## What is compared

[`profiles.jl`](profiles.jl) finds the front at every whole time from 12 to 20, where `B_z` crosses
the middle between its peak and the inflow, and fits a constant speed. It then averages the
profiles in the frame of the front from -12 to 12 over these times and over four seeds. In a
steady front `u_x B_z - η ∂_x B_z` is constant, and the fit of its two parts gives the resistivity.

The original limits were fixed before the first run. The differences of profiles are root mean squares over
the window, relative to the change across the front, or to the largest value for `u_y`.

| Quantity | Limit |
| --- | ---: |
| Speed of the front, compression, overshoot between the codes | 5% |
| Resistivity in each code | 0.5 ± 0.15 |
| Profiles of `n`, `B_z`, `u_x`, `u_y`, `p_e` | 5% |
| Profiles of `P_xx`, `P_yy`, `P_zz` | 10% |

The limits of the profiles apply between the codes on the fine grid, and between the coarse and
the fine grid of each code. The compression must also stay below that of the fluid shock.

The extended comparison checks all 14 profiles. The remaining components have no prescribed
jump. A difference in `B_x` or `B_y` may reach 5% of the change in `B_z`, and a difference in
`u_z` may reach 5% of the change in `u_x`. The off-diagonal ion stresses use 10% of the
change in `P_xx`. Each scale comes from the reference mean profile.

A second set of checks asks whether the two codes produce similar fluctuations. For each
seed and distance we take the RMS deviation of the nine aligned samples from their own mean,
then average those RMS values over seeds. We compare the resulting profiles with the same
scales and limits used for the means. The standard errors for both statistics use the four
independent seeds. Samples along one trajectory can be correlated.

## Results

The [earlier 30 checks passed](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/51310439751)
with 800 and 1600 cells and the time step 0.005. That deck read the inlet density at index
one of a one-element C++ array. The corrected deck uses the [pinned injector's species
index conversion](https://github.com/lanl/vpic-kokkos/blob/08f2a23c62679efd1bc9e11d000dd1c0afbc8c29/examples/shock/injection.cxx#L221-L230)
and checks the inlet density against the initial state.

The [repeat at `947380f4`](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/51886703439/job/160423383178)
rebuilt the external solver with the corrected deck. All 90 checks passed,
including the mean and temporal RMS profiles on the two meshes. The fine-grid
differences in speed, compression and overshoot were 0.100%, 0.017% and 0.033%.
For electron pressure the difference was 1.534% for the mean and 1.874%
for the temporal RMS. The tables below describe the earlier run.

| Quantity | Difference |
| --- | ---: |
| Speed of the front, compression, overshoot | 0.10%, 0.02%, 0.03% |
| `n`, `B_z` | 1.0%, 0.8% |
| `u_x`, `u_y` | 0.4%, 1.0% |
| `p_e` | 1.5% |
| `P_xx`, `P_yy`, `P_zz` | 0.9%, 1.3%, 1.5% |

The profiles of each code change alike from grid to grid. The table gives this package first.

| Profile | 200 to 400 cells | 400 to 800 cells | 800 to 1600 cells | Limit |
| --- | ---: | ---: | ---: | ---: |
| `n` | 14.1%, 13.4% | 6.5%, 7.4% | 2.4%, 3.0% | 5% |
| `B_z` | 13.3%, 13.7% | 6.2%, 7.2% | 2.2%, 3.0% | 5% |
| `p_e` | 19.5%, 17.9% | 9.2%, 10.2% | 3.3%, 4.2% | 5% |
| `u_x` | 5.7%, 6.1% | 2.6%, 2.9% | 0.9%, 1.2% | 5% |
| `u_y` | 7.6%, 7.2% | 3.7%, 4.0% | 1.8%, 1.9% | 5% |

The first two pairs come from the runs with [200 and 400 cells](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/51285460510) and with
[400 and 800 cells](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/51291687346), in which this package used a time step of 0.01. With that step its
electron pressure [changed by 6.8% from 800 to 1600 cells](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/51297686748), so the case now
uses half of it. The resistive length `η/V` is about a quarter of an ion inertial length, which
1600 cells resolve with four cells.

The runner writes the checks to `28_hybridvpic_perp_shock.csv`, the means of all profiles and
their standard errors to `28_hybridvpic_perp_shock_profiles.csv`, the scalars to
`28_hybridvpic_perp_shock_scalars.csv` and the record of the external build to
`28_hybridvpic_perp_shock_provenance.toml`. The files ending in `_temporal_rms.csv` and
`_<code>_nx<cells>_seed<seed>.csv` retain the fluctuation profiles and the aligned samples
with their times, front positions and fitted speeds.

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
log, compiled program, all raw outputs and a TOML checksum manifest; the runner
verifies the manifest before reading the outputs. Cache, lock and failure
handling are the same as in
[case 27](../27_nhds_dispersion_comparison/README.md#reference-provenance):
missing tools, a failed build or a missing raw output give a failed
availability metric, never a skip. Offline provenance failure tests are in
`validation/test/reference_provenance.jl`.
