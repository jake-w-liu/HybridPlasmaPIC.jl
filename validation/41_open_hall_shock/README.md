# Case 41 — A perpendicular shock between a wall and a reservoir

Plasma streams against a reflecting wall at four Alfvén speeds, across the magnetic field, and a
shock runs back from the wall. The [open Hall model](../../docs/OPEN_HALL_HYBRID.md) feeds the
other end from a reservoir and holds the inflow field there with its magnetic penalty. The case
asks whether this model gives the right shock, and whether its boundaries create energy.

| Quantity | Value |
| --- | --- |
| Units | density, field, Alfvén speed, ion mass and ion charge of the inflow are one |
| Inflow | speed 4 against the wall, `β_i = β_e = 1` |
| Electrons | isothermal, no inertia |
| Box | 64 ion inertial lengths, and 8 across the flow in the plane |

It has two kinds of runs, because the model allows resistivity only in one row of cells.

| Kind | Cells | Markers per cell of the inflow | Steps in one inverse gyrofrequency | Seeds |
| --- | --- | ---: | ---: | ---: |
| `resistive`: field along z, `η = 0.5` | 512 | 100 | 200 | 4 |
| `hall`: field along y in the plane, whole Hall term, `η = 0` | 256 × 16 | 32 | 100 | 1 |

Each kind is repeated with twice the cells, twice the steps, twice the markers, and twice the
markers in the entering plasma alone.

## What is compared

The front and the mean profiles are found as in [case 28](../28_hybridvpic_perp_shock/README.md),
at every whole time from 12 to 20.

- The resistive shock is compared with [`PerpShock`](../../src/initial_conditions/reflecting_wall_shock.jl)
  on the same 1024 cells. Both models use the same derivative and linear particle weights.
  `PerpShock` has its own code for the field equation, the time step, the wall and the inflow, and
  it agrees with Hybrid-VPIC in case 28.
- Both kinds must obey the jump conditions. In the frame of a steady front the fluxes of mass,
  magnetic field and momentum are the same on both sides.
- Every refinement is compared with the run that it refines.
- The energy ledger of the model gives the energy that the scheme creates. It leaves out the work
  of the magnetic penalty, which is a known exchange with the reservoir.

The limits were fixed before the first run.

| Quantity | Limit |
| --- | ---: |
| Speed of the front, compression, overshoot | 5% |
| Fluxes of mass, magnetic field and momentum | 5% |
| Created energy relative to the kinetic energy that entered | 2% |
| Resistivity in the fine runs | 0.5 ± 0.15 |
| Profiles of `n`, `B_z`, `u_x`, `u_y`, `p_e` | 5% |
| Profiles of `P_xx`, `P_yy`, `P_zz` | 10% |

## Results

The case has not finished a run yet.

## Running

The case is `default=false`. It uses all threads of Julia, one for each run.

```bash
julia --threads=4 --heap-target-increment=1G --gc-sweep-always-full --project=validation \
    validation/41_open_hall_shock/run.jl
julia --project=@v#.# validation/41_open_hall_shock/plot.jl
```

The two options of the garbage collector bound the memory. Julia 1.13 keeps a few bytes of every
small `BigInt` in its count of live memory after it has freed the number. The count then exceeds
the real memory more and more, and the collector waits longer and longer. In
[one run of the Hall case](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/51381156651)
it reached 7.0 GB in 20 units of time, while the model held 47 MB.

The runner writes the checks to `41_open_hall_shock.csv`, the means of all profiles and their
standard errors to `41_open_hall_shock_profiles.csv` and the scalars to
`41_open_hall_shock_scalars.csv`. `benchmark/open_hall_shock.jl` measures the time and the memory
of a step in each setting.
