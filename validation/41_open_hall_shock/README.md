# Case 41 — A resistive shock between a wall and a reservoir

Plasma streams against a reflecting wall at four Alfvén speeds, across the magnetic field, and a
shock runs back from the wall. The [open Hall model](../../docs/OPEN_HALL_HYBRID.md) feeds the
other end from a reservoir and holds the inflow field there with its magnetic penalty. The case
asks whether this model gives the right shock, and whether its boundaries create energy.
[Case 45](../45_open_hall_shock_plane/README.md) asks the same in a plane with the whole Hall term.

| Quantity | Value |
| --- | --- |
| Units | density, field, Alfvén speed, ion mass and ion charge of the inflow are one |
| Inflow | speed 4 against the wall, `β_i = β_e = 1` |
| Field and resistivity | along z, `η = 0.5` |
| Electrons | isothermal, no inertia |
| Box | 64 ion inertial lengths with 768 cells in one row |
| Markers | 100 per cell of the inflow |
| Steps | 200 in one inverse gyrofrequency |
| Seeds | 4 |

The mesh run doubles the cells, the steps and the markers per cell. Three other runs double
the steps alone, the markers in all plasma, and the markers in the entering plasma alone.
The fine run and its independent counterpart both use 200 markers per cell.

## What is compared

The front and the mean profiles are found as in [case 28](../28_hybridvpic_perp_shock/README.md),
at every whole time from 12 to 20.

- The shock is compared with [`PerpShock`](../../src/initial_conditions/reflecting_wall_shock.jl)
  on the same 1536 cells and with the same steps. Both models use the same derivative and linear
  particle weights.
  `PerpShock` has its own code for the field equation, the time step, the wall and the inflow, and
  it agrees with Hybrid-VPIC in case 28.
- It must obey the jump conditions. In the frame of a steady front the fluxes of mass, magnetic
  field and momentum are the same on both sides. For a front speed `s`, Faraday's law gives
  the magnetic flux `⟨E_y⟩ − s ⟨B_z⟩`. The transverse derivative averages to zero. The
  earlier estimate `(⟨n u_x⟩/⟨n⟩ − s) ⟨B_z⟩` remains a separate check. It omits the Hall and
  resistive terms and any correlations along the front.
- Every refinement is compared with the run that it refines.
- The energy ledger of the model gives the energy that the scheme creates. It leaves out the work
  of the magnetic penalty, which is a known exchange with the reservoir.

The limits were fixed before the first run. The additional check of the full Faraday flux uses
the same 5% limit as the earlier estimate.

| Quantity | Limit |
| --- | ---: |
| Speed of the front, compression, overshoot | 5% |
| Fluxes of mass, magnetic field and momentum | 5% |
| Created energy relative to the kinetic energy that entered | 2% |
| Resistivity in the fine runs | 0.5 ± 0.15 |
| Profiles of `n`, `B_z`, `u_x`, `u_y`, `p_e` | 5% |
| Profiles of `P_xx`, `P_yy`, `P_zz` | 10% |

## Results

The case has not passed yet. In the [first complete run](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/51392437310) the base had 512 cells.
The speed, the compression, the overshoot, the fluxes, the energy and the comparison with
`PerpShock` met their limits. Doubling the cells changed the profiles of the density, the field and
the electron pressure by 5.3%, so the base now has 768 cells.

In the [second run](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/51466198266) all
runs of the open Hall model finished, but `PerpShock` failed. It still took 200 steps. On 1536
cells the damping factor per magnetic substep was 2.88, above the RK4 stability limit of 2.785.
The profiles were therefore not compared. `PerpShock` now refuses such a step and takes the
400 steps of the refined run.

In the [third run](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/51490266890/job/159131310879)
all four reference seeds completed. Of 76 checks, 74 passed. Density and electron pressure
differed by 5.306% between the models. Isothermal pressure is proportional to density, so these
two errors measure the same discrepancy. The mean front speeds were 1.727 ± 0.002 and
1.807 ± 0.014 respectively, with standard errors over the four seeds. Every refinement passed.
The campaign took 13,876 s and reported a peak of 4,226 MB.

That run had 100 markers per cell on both meshes. On the base mesh, doubling the markers
changed the speed from 1.771 to 1.804. To investigate particle noise, the next comparison
doubles the markers per fine cell in **both** models. For independent deposits at fixed
density, the variance of a pressure difference scales as `1/N` for `N` markers per cell.
Dividing by the spacing `h` gives gradient variance proportional to `1/(N h²)`. Doubling
`N` when halving `h` holds the product of that estimate and the cell crossing time fixed.
This estimate does not establish the cause of the measured difference.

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
[one run of the shock of case 45](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/51381156651)
it reached 7.0 GB in 20 units of time, while the model held 47 MB.

The runner writes the checks to `41_open_hall_shock.csv`, the means of all profiles and their
standard errors to `41_open_hall_shock_profiles.csv` and the scalars to
`41_open_hall_shock_scalars.csv`. `benchmark/open_hall_shock.jl` measures the time and the memory
of a step in each setting.
