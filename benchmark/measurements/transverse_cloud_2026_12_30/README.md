# Two oppositely charged clouds on moving periodic meshes

The [Julia experiment](transverse.jl) evolves two triangular clouds
with charges +1 and −1, masses 1 and 2 and widths 3/8 and 1/2 in x
and y. Both velocities have two nonzero components. One cloud crosses
the periodic x seam. The model runs for 1/4 in a unit square.

The moving mesh refines the eastern half, then the southern half at
one quarter of the run, then the western half at three quarters.
The comparison grid has uniform resolution 2n × 2n throughout. The
original [trajectories](study/trajectory.tsv) and [final fields](study/fields.tsv)
cover n = 4, 8 and 16 with 4, 8 and 16 steps. The [additional runs](tight/trajectory.tsv)
and [fields](tight/fields.tsv) at n = 32 use 16 steps. All 20 runs
are deterministic.

## Independent reconstruction

The [Python reference](transverse.py) assembles the periodic bilinear
finite element operator on a separate integer lattice, constrains
hanging nodes, integrates the load by Gaussian quadrature and solves
by direct elimination. It differentiates each load to obtain forces.
For the continuum orbit it instead uses Fourier coefficients of the
triangular clouds and a fourth-order Runge–Kutta integration. Doubling
the Fourier cutoff changed the reference by 2.88 × 10⁻¹³ or less.
Doubling the RK4 steps from 32 to 64 changed it by 8.81 × 10⁻¹¹.

Across [240 observations and 13,208 leaf fields](r795oracle.txt), the
largest orbit difference from the discrete calculation was below
4.01 × 10⁻¹⁶. The largest field difference was below 1.72 × 10⁻¹⁴.
Keeping any one of the three refinement regions fixed gave an orbit
error above 10⁻⁵ in the control. Each mesh change preserved kinetic
energy and the reported physical defect. Its increment of mesh work
equaled the field energy change exactly.

| n | Moving orbit vs RK4 | Uniform orbit vs RK4 | Moving peak momentum drift | Uniform peak momentum drift |
| ---: | ---: | ---: | ---: | ---: |
| 4 | 0.003860 | 0.001665 | 4.307 × 10⁻⁴ | 1.419 × 10⁻⁴ |
| 8 | 0.000994 | 0.000439 | 5.453 × 10⁻⁵ | 7.365 × 10⁻⁶ |
| 16 | 0.000267 | 0.000130 | 2.186 × 10⁻⁵ | 5.217 × 10⁻⁷ |
| 32 | 0.0000861 | 0.0000524 | 6.312 × 10⁻⁶ | 5.378 × 10⁻⁸ |

Both original n = 16 orbits missed 10⁻⁴, and the moving mesh missed
10⁻⁵ in momentum. Both n = 32 runs met both limits. Time orders were
2.000–2.030 at fixed resolution. Comparing to the continuum at the
same 16 kick–drift–kick steps isolates spatial error. Orders were
1.985–2.008 on the moving mesh and 1.987–1.998 on the uniform grid.
The common time discretization still contributes 2.67 × 10⁻⁵ of
orbit error at 16 steps.

## Restart and cost

A [fresh reader](r795check.txt) loads both raw and archive records
at step 8 of 16 for each n = 8 grid. An attempted change of duration
must fail without changing state or diagnostics. Continuing across
the second mesh change then reproduces the uninterrupted record and
diagnostics exactly.

The [original](r795write.txt) and [fine](r795fine.txt) runs report
wall time, compilation, Julia allocations and process peak RSS for each
operation. At n = 32 the 16 steps alone allocated 24.09 GB on the
moving mesh and 3.54 GB on the uniform mesh. The two explicit regrids
allocated a further 7.30 GB. Peak RSS stayed below 2.51 GB. These are
single runs that include compilation and shared workstation activity.

## Reproduction

Use Julia 1.13.6 with one BLAS thread and the package project. The
snapshot used `31a26636` with the unrelated annulus pressure checks
from `a483781b`. Run the three modes in separate processes. The
writer expects new directories. Use Python 3.10 or later with the
standard library for the reference.

```
julia --startup-file=no --threads=1,0 --compiled-modules=existing --check-bounds=yes -O1 transverse.jl write new-study
julia --startup-file=no --threads=1,0 --compiled-modules=existing --check-bounds=yes -O1 transverse.jl check new-study
julia --startup-file=no --threads=1,0 --compiled-modules=existing --check-bounds=yes -O1 transverse.jl fine new-tight
python -B transverse.py new-study new-tight
```

The [adaptive cost measurements](cost/README.md) use the same pair to
compare exact corner traces, logical leaf ordering and regrid costs.
