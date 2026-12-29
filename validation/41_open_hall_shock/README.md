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
  on the same 1536 cells with 400 steps per inverse gyrofrequency. Both use linear particle
  weights and the same first derivative. Their magnetic diffusion and boundary fluxes differ.
  The open Hall model advances the field on the opening ion moments, then pushes the ions.
  `PerpShock` pushes the ions first and advances the field on the new moments. Its pressure
  exponent is the next floating-point value above one. The [Hybrid-VPIC comparison in case
  28](../28_hybridvpic_perp_shock/README.md#results) uses an exponent of 5/3.
- A second `PerpShock` calculation sets the exterior resistive flux to zero,
  as in open Hall. It retains the independent three-point Laplacian and
  repeats the four seeds, sample times, scalar and profile comparisons.
  These eleven `zero_flux_*` checks follow the original 81. Both sets
  count toward the exit status.
- It must obey the jump conditions. In the frame of a steady front the fluxes of mass, magnetic
  field and momentum are the same on both sides. For a front speed `s`, Faraday's law gives
  the magnetic flux `⟨E_y⟩ − s ⟨B_z⟩`. The transverse derivative averages to zero. The
  earlier estimate `(⟨n u_x⟩/⟨n⟩ − s) ⟨B_z⟩` remains a separate check. It omits the Hall and
  resistive terms and any correlations along the front.
- Every refinement is compared with the run that it refines.
- The energy check subtracts the work of the magnetic penalty from the midpoint of the
  [signed energy residual](../../docs/OPEN_HALL_HYBRID.md#field-controller-work-and-limits).
  It divides by the net kinetic energy of injected ions after subtracting losses at the
  boundaries. The residual includes reservoir and discretization effects.

The limits were fixed before the first run. The additional check of the full Faraday flux uses
the same 5% limit as the earlier estimate.

| Quantity | Limit |
| --- | ---: |
| Speed of the front, compression, overshoot | 5% |
| Fluxes of mass, magnetic field and momentum | 5% |
| Magnitude of the mean energy residual relative to net incoming kinetic energy | 2% |
| Resistivity in the fine open Hall run | 0.5 ± 0.15 |
| Profiles of `n`, `B_z`, `u_x`, `u_y`, `p_e` | 5% |
| Profiles of `P_xx`, `P_yy`, `P_zz` | 10% |

## Results

A [fresh run of both solvers](run_51974675496/README.md) passed
**89 of 92 checks**. The original reference still missed three
profile limits. The zero-flux reference passed all eleven comparisons.
At least 96% of the original squared density and magnetic differences
lay three or more ion inertial lengths behind the front.

The [run with 200 markers per fine cell](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/51873906351/job/160382990272)
passed 78 of 81 checks. The two models differed by **7.753%** in density and electron pressure
and **6.670%** in `B_z`. All three exceed the 5% limit. Every refinement and all four flux
checks at every resolution passed. The [mean front speeds](run_51873906351/scalars.tsv) were
1.7756 ± 0.0015 for open Hall and 1.8465 ± 0.0043 for `PerpShock`, with standard errors over
four seeds. The campaign took 10,136 s and reported a peak of 4,436 MB.

In the [first complete run](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/51392437310) the base had 512 cells.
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

That run had 100 markers per cell on both meshes. The density and magnetic differences
were larger in the run with twice as many markers per fine cell. In the [saved
means](run_51873906351/profiles.tsv) the magnetic difference changes sign behind the
front. At distances −9 and −7.5, open Hall gives `B_z` of 3.058 and 3.501. The
corresponding values in `PerpShock` are 2.708 and 3.839.

## Isolating magnetic diffusion

By default the two solvers impose different resistive fluxes at the boundaries. Write `D` for
the first derivative. The quadrature weights cover half a cell at each endpoint.
[`PerpShock`](../../src/initial_conditions/reflecting_wall_shock.jl) takes the three-point
second difference at interior nodes and sets the diffusive rate to zero at both faces.
Summing the interior differences leaves a contribution to the rate of total magnetic flux
of `η [(B_N − B_{N−1}) − (B₂ − B₁)] / h` for spacing `h`. The [axial open Hall
model](../../docs/OPEN_HALL_HYBRID.md#axial-ohmic-induction) takes `η D P D B`, where `P`
zeros the two face values of the resistive electric field. Its weighted sum is zero.

[The diffusion diagnostic](../../benchmark/open_hall_shock_diffusion.jl) holds the
[open Hall result](run_51873906351/README.md) fixed. It first requires the public
`PerpShock` step to reproduce all saved means and standard errors exactly. It then repeats
the same four seeds with each of two changes.

1. Keep the three-point interior difference and close each half cell with zero resistive
   flux across the outer face. This isolates the boundary treatment.
2. Keep zero resistive flux at both faces and switch to `D P D`. This isolates the change
   of stencil at fixed boundary flux. An alternating field has zero interior first
   derivative and therefore no damping under this operator.

Run `julia --threads=4 --project=. benchmark/open_hall_shock_diffusion.jl`.
The files in `results/` give the means, standard errors, gaps to open Hall and changes
between successive calculations. Scalar gaps are absolute differences divided by the
original `PerpShock` mean magnitude. Profile gaps use the original `PerpShock` change
across the front, or its peak magnitude for `u_y`, for all 49 distances. These controls
leave the acceptance checks unchanged.

The [four-seed replay at `b9a85567`](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/51896167815/job/160448730625)
reproduced the archived means and standard errors exactly. The table shows
the gaps to open Hall in percent, using the same normalization throughout.

| Resistive operator in the reference | Speed | Density and electron pressure | Magnetic field |
| --- | ---: | ---: | ---: |
| Three-point, zero endpoint rate | 3.841 | 7.753 | 6.670 |
| Three-point, zero boundary flux | 0.903 | 1.952 | 1.647 |
| `D P D`, zero boundary flux | 0.157 | 1.240 | 0.393 |

Changing only the boundary flux reduced both profile gaps below 5% on
this mesh. Changing the interior stencil reduced them further. The
three-point operator with zero boundary flux still damps the alternating
mode. Each set of four runs took 382–386 seconds. The original Case 41
comparison still misses three limits.

### Matched exterior flux in the public step

`step_shock!(sh, ps, dt; resistive_boundary=:zero_flux)` puts
`2(B₂ − B₁)/h²` and `2(B_{N−1} − B_N)/h²` in the two half cells.
Interior differences keep their original stencil. Under the SBP volume
weights `H`, the diffusive contribution to total magnetic flux vanishes
and its magnetic energy rate is `−η sum(diff(B).^2)/h`. Advection and
the inflow penalty still exchange flux and energy. The default
`:zero_rate` retains the earlier endpoint rates.

On Windows with Julia 1.13.5 and four threads, both public steps ran
all four seeds at 1,536 cells and 200 markers per cell. The default
reproduced every archived `PerpShock` mean and standard error exactly.
With zero flux the speed was 1.79227 ± 0.00103. All eleven comparisons
to the [archived open Hall ensemble](run_51873906351/README.md) passed.
Using the zero-flux reference itself for normalization gave 0.930% for
speed, 1.957% for density and pressure, and 1.711% for the field. Using
the original scale gave the second row of the table above. This replay
reused the archived open Hall measurements. The [later campaign](run_51974675496/README.md)
recomputed all 92 checks from fresh runs of both solvers.

The [step tests](../../test/initial_conditions/reflecting_wall_shock.jl)
check the field against the negative weighted adjoint of the edge
gradient. For a cosine with no flow or inflow penalty, 8, 16 and 32
cells gave spatial orders 1.996 and 1.999 in Float64 at time 1/32.

### Separating the two resistive faces

A [four-seed comparison on 768 cells](../../benchmark/measurements/shock_controls_2026_12_29/README.md#which-resistive-boundary-changes-the-profile)
changed each resistive face independently in the three-point reference.
Matching only the wall flux removed 86.09% of the squared density
difference and 90.01% of the magnetic difference. Matching only the
inlet left both RMS gaps above 5%. The volume and energy balances
were evaluated on all 512,000 field stages. The fine-grid limits and
the original comparison remain in force.

[The 1,536-cell repeat](../../benchmark/measurements/shock_controls_2026_12_29/fine/README.md)
removed 92.48% of the squared density difference and 94.24% of the
magnetic difference by matching the wall alone. That reference passed
all eleven comparisons. Matching the inlet alone still left the three
misses in density, isothermal pressure and magnetic field.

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
