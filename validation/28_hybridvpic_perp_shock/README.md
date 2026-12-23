# Case 28 — A perpendicular shock in this package and in Hybrid-VPIC

Plasma streams against a wall at four Alfvén speeds, across the magnetic field. The shock that
runs back from the wall is computed with [`PerpShock`](../../src/initial_conditions/reflecting_wall_shock.jl)
and with [Hybrid-VPIC](https://github.com/lanl/vpic-kokkos), an independent hybrid code with
kinetic ions and fluid electrons. Both codes solve the same equations with the same data.

| Quantity | Value in both codes |
| --- | --- |
| Units | density, field, Alfvén speed, ion mass and ion charge of the inflow are one |
| Inflow | speed 4 against the wall, `β_i = β_e = 1` |
| Electrons | `p_e ∝ n^(5/3)`, no inertia |
| Resistivity | 0.5, no hyperresistivity and no smoothing |
| Force on the ions | without the resistive field |
| Box | 100 ion inertial lengths, one dimension |
| Markers | 400 per cell of the inflow |
| Time step | 0.01 with two field steps here, 0.005 in Hybrid-VPIC |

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

The limits were fixed before the first run. The differences of profiles are root mean squares over
the window, relative to the change across the front, or to the largest value for `u_y`.

| Quantity | Limit |
| --- | ---: |
| Speed of the front, compression, overshoot between the codes | 5% |
| Resistivity in each code | 0.5 ± 0.15 |
| Profiles of `n`, `B_z`, `u_x`, `u_y`, `p_e` | 5% |
| Profiles of `P_xx`, `P_yy`, `P_zz` | 10% |

The limits of the profiles apply between the codes on the fine grid, and between the coarse and
the fine grid of each code. The compression must also stay below that of the fluid shock.

## Results

The runs with [200 and 400 cells](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/51285460510) and with [400 and 800 cells](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/51291687346)
agree between the codes and are not yet converged. On the finer grid of each pair the codes differ
as follows.

| Quantity | 400 cells | 800 cells |
| --- | ---: | ---: |
| Speed of the front | 0.96% | 0.20% |
| Compression | 0.93% | 0.10% |
| Overshoot | 1.09% | 0.24% |
| `n`, `B_z` | 3.0%, 3.1% | 1.6%, 1.6% |
| `u_x`, `u_y` | 1.3%, 2.0% | 0.8%, 1.3% |
| `p_e` | 4.1% | 2.4% |
| `P_xx`, `P_yy`, `P_zz` | 1.9%, 2.3%, 3.0% | 1.2%, 1.5%, 1.8% |

At 800 cells the front moves at 2.022 here and at 2.018 in Hybrid-VPIC, the compressions are 2.886
and 2.883 and the overshoots 1.532 and 1.528. The measured resistivities are 0.458 and 0.446.

Both codes change alike from grid to grid. The table gives this package first.

| Profile | 200 to 400 cells | 400 to 800 cells | Limit |
| --- | ---: | ---: | ---: |
| `n` | 14.1%, 13.4% | 6.5%, 7.4% | 5% |
| `B_z` | 13.3%, 13.7% | 6.2%, 7.2% | 5% |
| `p_e` | 19.5%, 17.9% | 9.2%, 10.2% | 5% |
| `u_x` | 5.7%, 6.1% | 2.6%, 2.9% | 5% |
| `u_y` | 7.6%, 7.2% | 3.7%, 4.0% | 5% |

The resistive length `η/V` is about a quarter of an ion inertial length, which 400 cells resolve
with one cell and 800 cells with two. The case now runs with 800 and 1600 cells.

The runner writes the checks to `28_hybridvpic_perp_shock.csv`, the means of all profiles and
their standard errors to `28_hybridvpic_perp_shock_profiles.csv`, the scalars to
`28_hybridvpic_perp_shock_scalars.csv` and the record of the external build to
`28_hybridvpic_perp_shock_provenance.toml`.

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
