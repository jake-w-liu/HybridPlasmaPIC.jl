# Case 45 — A shock in a plane with the whole Hall term

This is the shock of [case 41](../41_open_hall_shock/README.md) in a plane, with the field in the
plane and without resistivity. Whistler waves then run along the front and through it. The
[open Hall model](../../docs/OPEN_HALL_HYBRID.md) allows resistivity only in one row of cells. The case
checks laws that every shock obeys, and that no result depends on the mesh, the step or the markers.

| Quantity | Value |
| --- | --- |
| Inflow, electrons and length | as in case 41 |
| Field | along y |
| Width | 8 ion inertial lengths |
| Cells | 256 × 16 |
| Markers | 128 per cell of the inflow |
| Steps | 100 in one inverse gyrofrequency |
| Seeds | 1 |

The run is repeated on a finer mesh, with twice the steps, with twice the markers, and with twice the
markers in the entering plasma alone. The finer mesh has twice the cells in both directions, twice the
steps and 64 markers per cell, which is twice as many in each area.

## What is compared

The profiles are means over y. The front, the times, the jump conditions, the differences between the
runs and the created energy are those of case 41.

The limits were fixed before the first run.

| Quantity | Limit |
| --- | ---: |
| Speed of the front, compression, overshoot | 5% |
| Fluxes of mass, magnetic field and momentum | 5% |
| Created energy relative to the kinetic energy that entered | 2% |
| Profiles of `n`, `B_z`, `u_x`, `u_y`, `p_e` | 5% |
| Profiles of `P_xx`, `P_yy`, `P_zz` | 10% |

## Results

The case has not passed yet. Two complete runs had too few markers, and the limits stayed as they were.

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

## Running

The case is `default=false`. It uses all threads of Julia, one for each run, and the options of
[case 41](../41_open_hall_shock/README.md#running).

```bash
julia --threads=4 --heap-target-increment=1G --gc-sweep-always-full --project=validation \
    validation/45_open_hall_shock_plane/run.jl
```

The runner writes the same three tables as case 41, with the names of this case.
