# Case 45 — A shock in a plane with the whole Hall term

This is the shock of [case 41](../41_open_hall_shock/README.md) in a plane, with the field in the
plane and without resistivity. Whistler waves then run along the front and through it. The case
tests the jump conditions and the sensitivity to the mesh, time step and number of markers.

| Quantity | Value |
| --- | --- |
| Inflow, electrons and length | as in case 41 |
| Field | along y |
| Width | 8 ion inertial lengths |
| Cells | 256 × 16 |
| Markers | 128 per cell of the inflow |
| Steps | 100 in one inverse gyrofrequency |
| Seeds | 3 |

The run is repeated on a finer mesh, with twice the steps, with twice the markers, and with twice the
markers in the entering plasma alone. The finer mesh has twice the cells in both directions, twice the
steps and 64 markers per cell, which is twice as many in each area.

## What is compared

The profiles are means over y, rotated about x so that the field points along z in the comparison
frame. Its transverse electric field is then `−E_z` in the original coordinates. The front, the
times, the jump conditions, the differences between runs and the energy residual are those of
[case 41](../41_open_hall_shock/README.md#what-is-compared), including the additional 5% check of
the full Faraday flux.

The limits were fixed before the first run.

| Quantity | Limit |
| --- | ---: |
| Speed of the front, compression, overshoot | 5% |
| Fluxes of mass, magnetic field and momentum | 5% |
| Magnitude of the mean energy residual relative to net incoming kinetic energy | 2% |
| Profiles of `n`, `B_z`, `u_x`, `u_y`, `p_e` | 5% |
| Profiles of `P_xx`, `P_yy`, `P_zz` | 10% |

## Results

The first three completed campaigns used a single seed and fell outside the limits.

The [first one](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/51392437310) had 32 markers per cell and kept the step on the finer mesh. The fluxes, the speed and the compression met their limits. Two
settings were too coarse:

- The run with twice the markers and the one on the finer mesh agreed with each other, but differed
  from the base by 7% to 9% in the density and the field.
- The scheme created 5.1% of the energy that entered on the finer mesh, against 0.5% on the base mesh
  and 0.06% there with half the step. The fastest waves of the finer mesh turn four times as fast.

The [second one](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/51466198266) had 64 markers per cell and took half of the step on the finer mesh. It met 62 of the 64 limits. The front moved with 1.90 to 1.94 Alfvén speeds, the
compression was 2.98 to 3.00, and the finer mesh created 1.2% of the energy that entered. The run with
twice the markers differed from the base by 5.1% in the density and the electron pressure. Again the
runs with more markers and on the finer mesh were closer to each other, 1.9%, than to the base.

The [third run](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/51505780202/job/159179339118)
used 128 markers per base cell and 64 per fine cell. It passed 59 of 64 checks. Doubling the
markers changed the overshoot by 8.04%, the density and electron pressure by 10.33%, the field by
8.41% and the transverse velocity by 7.02%. Every jump, energy, step, mesh and birth check passed.
The campaign took 9,200 s and reported a peak of 5,518 MB.

The change with marker count was larger in the third run than in the second. A single seed
gives no estimate of the spread across realizations. The next campaign keeps the resolutions and
all limits of the third and uses seeds 1 through 3 for every setting. The
[combined job](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/51873906351/job/160382990223)
reached the 350-minute limit. Its partial results do not qualify the ensemble.

## Running

The case is `default=false`. It uses all threads of Julia, one for each run, and the options of
[case 41](../41_open_hall_shock/README.md#running).

```bash
julia --threads=4 --heap-target-increment=1G --gc-sweep-always-full --project=validation \
    validation/45_open_hall_shock_plane/run.jl
```

The runner writes the same three tables as case 41, with the names of this case.

The `plane-shock-seeds` group in
[`validation-cases.yml`](../../.github/workflows/validation-cases.yml)
runs each seed separately. Each job retains five TOML files with
profiles averaged in time for that seed, jumps, scalars and created energy.
The assembly job requires all 15 results from this run, checks their revision,
Julia version, seed and resolution, then computes the same 69 limits
in the original order. The [tool tests](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/51917126649/job/160515535622)
compare all three output tables byte for byte. An analytic fixture with
15 observations checks the signed means, standard errors and all 69
decisions. The [later tests](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/51934330444/job/160570317569)
also check missing and extra files, altered numeric types, nonpositive
density, negative diagonal or electron pressure, zero pressure and
signed shear stress.

At `a34fc618`, each finished setting is read back before its file
replaces an earlier observation. The job can retain those settings
even when another setting fails. Assembly checks the entire set before
clearing the previous report. Without `--artifact-dir` the seed jobs
write to `artifacts/observations` in this case directory. Set
`HPIC_PLANE_INPUT` to that directory for assembly. The default output
is `artifacts/ensemble` in this case directory. When overriding it, use
a dedicated directory. The single-case runner clears CSV and PDF files
in its output directory.
