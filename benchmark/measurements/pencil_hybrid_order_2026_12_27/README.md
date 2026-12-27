# Hybrid collision order on CPU pencils

The [driver](../../pencil_hybrid_collision_order.jl) measures the helical
wave of [Case 48](../../../validation/48_collision_split_order/run.jl)
with the direct Boris kick. The one-sided comparison uses the original
carried velocities. The [two-rank](direct-2-4096.txt) and
[four-rank](direct-4-8192.txt) files retain all 352 histories and the
individual decisions. Each file contains the numerical rows from rank
zero. A failed criterion makes the driver exit unsuccessfully after
writing the rows.

### Eight-rank topology

The [first hosted launch](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/51986044519)
at `1fd77568` failed before the first physical interval. Both pencil
dimensions must fit the second axis during transposition. A 2 × 4
process grid on 4 × 2 × 4 cells would leave empty partitions. The
eight-rank driver now uses 4 × 4 × 2 cells on 4 × 2 ranks. The x wave,
box lengths and number of collision cells per x slice stay fixed.
Append `ywide` after the marker count to run that grid on fewer ranks.
The transverse shape changed, so the original two- and four-rank rows
are separate comparisons.

## Sampling and reference

The periodic mesh has 4 × 2 × 4 cells on a cube of side 2π. The two
species have charges 1 and 2, masses 1 and 4 and density 1/3 each.
A unit field points along x. The first species starts with transverse
velocity `v_y + i v_z = 10⁻⁶ exp(ix)` at the cell centres. The second
starts at rest. The speed floor is one, the relative relaxation rate is
1/2, and each interval has four magnetic subcycles.

At each integer time from 1 through 8, project `B_y + i B_z` onto
`exp(ix)` and divide by 10⁻⁶. With zero transverse wavenumbers the two
transverse CIC factors are one. The longitudinal gather and deposition
each give `cos(π/4)`. The [reference](../../../validation/48_collision_split_order/reference.jl)
exponentiates the three-component linear generator on this grid.
Particles still move in three dimensions. The eight transverse cells
in each x slice use separate global-cell Philox streams.

Each step size has 16 histories. The seed indices 481 through 656 are
the original hybrid indices in Case 48. The serial histories use Xoshiro
and 65,536 markers of each ion per cell. Here each ion has 4,096 or 8,192
markers per x slice, evenly divided among the eight transverse cells.
Both the population and the layout change between runs. The second
run reuses the seed indices. Comparing their slopes tests sensitivity
to both changes and does not give 32 independent replicates.

The squared error uses cross products of deviations from the reference
between distinct seeds, divided by the squared norm of the reference.
The fitted slope is the base-two logarithm of the ratio of the last
two errors. Its standard error comes from jackknifing the log errors
over seeds and adding the two variances. The one-sided and Takizuka–Abe
runs use steps 1/2, 1/4, 1/8. Equal two-sided intervals are 1, 1/2 and
1/4. The unequal steps alternate 4/3 and 2/3 of a mean of 1/2 or 1/4.
The unchanged limits are 1 ± 0.35 or 2 ± 0.30, standard error ≤ 0.10,
and relative error ≤ 1.5% at mean step 1/4 for the second-order runs.

## Sensitivity to the population and layout

| Run | 2 ranks, 4,096 markers | 4 ranks, 8,192 markers | Change in order |
|---|---:|---:|---:|
| One-sided | 1.36396 ± 0.04243 | 1.31296 ± 0.03666 | −0.05100 |
| Direct, equal | 1.97280 ± 0.09595 | 2.06269 ± 0.06030 | +0.08989 |
| Direct, unequal | 2.09551 ± 0.06234 | 2.11343 ± 0.03990 | +0.01792 |
| Direct, Takizuka–Abe | 0.96658 ± 0.10407 | 1.00376 ± 0.06525 | +0.03718 |

The two-rank run passed 8 of 10 checks. Its one-sided order and
Takizuka–Abe uncertainty failed. The four-rank run passed all 10 checks.
The relative errors at the finest mean step for the direct exact-mean
split changed from 0.66014% to 0.64497% with equal steps and from
0.94247% to 0.95340% with alternating steps.

The [layout control](layouts.jl) repeated the first fine-step seed in
each fit (513, 561, 593 and 641) with the changes in `e12dc49b`,
`3de598ee` and `31d55364` applied to the same baseline. On each
original layout and population, all 64 complex observations in
[these trajectories](layouts.txt) matched the saved waves exactly.
Keeping the 4,096 population and increasing the rank count from two
to four changed the other 32 values by at most 3.11 × 10⁻¹⁷ in absolute
amplitude. The limit was 256 times Float64 epsilon. This control covers
four seeds and cannot isolate layout effects on the full ensembles.

| Ranks | Slowest-rank time | GC in those samples | Sum of peak allocations per history | Peak process memory |
|---:|---:|---:|---:|---:|
| 2 | 436.13 s | 51.84 s | 296.61 GB | 1.536 GB |
| 4 | 630.40 s | 64.51 s | 312.94 GB | 1.659 GB |

Each timing includes model construction, initialization, the trajectory
and its eight projections, including any compilation in those calls.
It excludes process startup, FFT plan construction and the final fits.
Times and allocation volumes sum over the 176 histories. Each history
contributes the largest allocation count in bytes across ranks,
independently of the slowest wall time. Peak memory is the largest
process high-water mark. These shared-machine costs cannot establish
strong scaling.

## Comparing the same loading on different pencils

At 8,192 markers per species per x slice, the [two-rank run](direct-2-8192.txt)
on `9161eeb8` passed all ten direct checks. The original
[four-rank run](direct-4-8192.txt) and this run differ by at most
8.33 × 10⁻¹⁷ over 1,408 complex amplitudes. Both used 4 × 2 × 4 cells.
The new measurements used Julia 1.13.5, MSMPI, FFTW.jl 1.10.0 and one
thread per process on Windows. Across the 176 histories the slowest
rank took 780.95 s, including 109.56 s of garbage collection. The
largest allocation counts summed to 569.68 GB. Peak memory was 1.61 GB.

The hosted [four-rank](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/51988184512)
and [eight-rank](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/51986610835)
measurements used 4 × 4 × 2 cells and the same marker count. For each
policy the two histories agree to 5.73 × 10⁻¹⁷ over all seeds, steps
and projections. In each direct run the second-order fits gave
2.06260 ± 0.06031 with uniform intervals and 2.11346 ± 0.03985 with
alternating intervals.

| Policy and ranks | Revision | Checks | Equal error | Alternating error | Slowest ranks summed | Peak memory |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| [Direct, 4](direct-4-8192-ywide.txt) | `784ad0be` | 10/10 | 0.6450% | 0.9534% | 3,619.75 s | 1.258 GB |
| [Direct, 8](direct-8-8192-ywide.txt) | `d0167288` | 10/10 | 0.6450% | 0.9534% | 2,334.51 s | 1.254 GB |
| [Joined, 4](joined-4-8192-ywide.txt) | `784ad0be` | 9/10 | 1.3639% | 2.0646% | 3,432.37 s | 1.259 GB |
| [Joined, 8](joined-8-8192-ywide.txt) | `d0167288` | 9/10 | 1.3639% | 2.0646% | 2,267.23 s | 1.255 GB |

The two joined runs exited unsuccessfully on the unchanged 1.5%
alternating-step limit. The corresponding deterministic error of
2.04156% also exceeds it. Changing the number of ranks cannot account
for this discrepancy. The hosted jobs ran Julia 1.13.5 with
MPICH_jll 5.0.4+0 on AMD EPYC 9V74 CPUs except for the four-rank
direct run on an Intel Xeon Platinum 8573C. Runner and revision
changes preclude a scaling claim.

## Initial Boris half kick

The `opening` policy applies a forward Boris half kick on the first
interval. Subsequent kicks use joined intervals. This changes the
initial staggering that produces the large alternating-step error
above. At 8,192 markers per species per x slice all four runs passed
all ten original checks. Each run retained 176 histories. The reported
times sum the slowest rank for each history, with one Julia thread per
rank on a shared Windows machine. They include concurrent workloads.

| Mesh and ranks | Equal order | Alternating order | Alternating error | Time | Peak per process |
| --- | ---: | ---: | ---: | ---: | ---: |
| [4 × 2 × 4, 2](opening-2-8192.txt) | 2.04917 ± 0.04768 | 2.05927 ± 0.03496 | 1.10394% | 539.51 s | 1.261 GB |
| [4 × 2 × 4, 4](opening-4-8192.txt) | 2.04917 ± 0.04768 | 2.05927 ± 0.03496 | 1.10394% | 381.83 s | 1.230 GB |
| [4 × 4 × 2, 4](opening-4-8192-ywide.txt) | 2.04920 ± 0.04769 | 2.05934 ± 0.03496 | 1.10388% | 387.39 s | 1.233 GB |
| [4 × 4 × 2, 8](opening-8-8192-ywide.txt) | 2.04920 ± 0.04769 | 2.05934 ± 0.03496 | 1.10388% | 416.10 s | 1.201 GB |

The equal-step error was 0.8318% on each mesh. The one-sided order
was 1.313 ± 0.037 and the Takizuka–Abe order was 0.977–0.978, with
standard error below 0.070. The [independent check](verify-opening.txt)
reproduced all decisions, including both earlier joined failures.
Across ranks at fixed mesh, the largest difference in a measured
component was 6.21 × 10⁻¹⁷.

The solver was `1291924a` with the updated [driver](../../pencil_hybrid_collision_order.jl).
The scratch copy resolved the two includes from the checkout root.
Julia 1.13.5 used MPI.jl 0.20.29, Microsoft MPI 10.1,
PencilArrays 0.19.13 and PencilFFTs 0.15.4. Repeat the first command
with two and four ranks and the second with four and eight.

```sh
mpiexec -n 2 julia --startup-file=no -t1 --heap-size-hint=1300M benchmark/pencil_hybrid_collision_order.jl opening 8192
mpiexec -n 4 julia --startup-file=no -t1 --heap-size-hint=1300M benchmark/pencil_hybrid_collision_order.jl opening 8192 ywide
```

## Conditional means

The [serial calculation](../../hybrid_collision_order.jl) replaces
random pair rotations by their mean on the cold wave. It runs the
field solver with one pair per cell and compares it with a scalar
recurrence for the linearized wave. Their [histories](means.txt)
agree to within 1.54 × 10⁻¹⁴ in relative norm for the new first-order
controls. For a Takizuka–Abe half step, `tan(θ/2)` has variance
`v = h/8`. The expected loss of relative velocity is
`E[2v Z² / (1 + v Z²)]` for a standard normal Z. The scalar and field
calculations use 48 and 96 Gauss–Hermite nodes. In [angles.txt](angles.txt)
the first two values are `gaussian_loss(h/8, 48)` and
`gaussian_loss(h/8, 96)`. A separate integral of
`2(1 − ∫ exp(−x − vx²/2) dx)`, with integration over the positive
half-line, agrees to within 2.2 × 10⁻¹⁵.

The one-sided mean slope is 1.31744 from 1/4 to 1/8. The upper limit
is only 0.03256 away, smaller than the two-rank standard error of
0.04243. Halving both steps reduces the mean slope to 1.17082.
Takizuka–Abe gives 1.05061 and 0.99534 for these two pairs of steps.
The extra 1/16 point is a deterministic diagnostic only. Neither
calculation changes the empirical fits or their pass conditions.
The joined kick still gives a deterministic unequal-step error of
2.04156% at mean interval 1/4, compared with 0.92660% for the direct
kick. The [serial seeded result](../../../docs/COLLISIONAL_HYBRID.md#direct-boris-half-kick)
for the joined kick remains above its 1.5% limit.

## Restart and refusal

[Two fresh launches](restart.txt) followed the direct two-rank
unequal-step history for seed 593. The first saved the state after
step 15, just before a short interval, and continued to step 32.
The second restored step 15, duplicated particle IDs on rank zero,
required both ranks to reject the opening, checked that the state and
stream address were unchanged and that the wrapper was released,
restored the IDs, then retried. The SHA-256 digests of the serialized
per-rank fields, clock, exact work, source state and marker arrays agree
at both boundaries. The final amplitude also matches the original
history at time 8. These checks use the same process grid. The restart
runs added the native hybrid clock checks in `ext/pencil_hybrid.jl`
and `ext/pencil_hybrid_checkpoint.jl` from `e12dc49b` to the baseline.

## Cost at high occupancy

The [two-rank cost driver](../../pencil_hybrid_collision_cost.jl)
uses a different mesh, 4 × 2 × 2, with sides 2π, 2, 2. It times
three steps of duration 1/4 at seed 601 after compiling the method
on a smaller population of 128 markers per x slice. Initialization
and the fourth, profiled step are outside the three-step means.
The [baseline](cost-before.txt) used the same frozen source as the
wave runs. The [second run](cost-after.txt) changed only
`ext/pencil_particles.jl` from `31d55364`. Both runs exercised the native clock
reproducer before the sweep. Setup and the first small run can
therefore include different amounts of compilation on a fresh launch.

| Markers per species per x slice | Mean seconds before → after | Mean allocated MB before → after |
|---:|---:|---:|
| 2,048 | 0.09050 → 0.07373 | 33.14 → 33.22 |
| 8,192 | 0.27505 → 0.21016 | 123.03 → 123.10 |
| 65,536 | 20.66845 → 1.38988 | 5,781.04 → 961.36 |

For the densest case the average wall time fell by a factor of 14.87
and allocation volume by 6.01. Average collection time fell from 4.80
to 0.28 s. Peak memory per process rose from 2.116 to 2.182 GB.
All 24 rank digests and all 12 amplitudes matched exactly. The cost
checks require at least a factor of two improvement for the dense
step and at most a factor of 1.5 increase for smaller populations,
for both mean time and allocations. The three observations on this
shared workstation are too few to resolve modest timing differences.

In the [first](profile-before-0.txt) and [second](profile-before-1.txt)
rank profiles, the exact fallback for moment preparation accounted
for 6,756 of 8,344 and 6,798 of 8,345 samples. The double-double
rounding bound grows quadratically with reduction depth. A long row
can trigger an exact replay on all ranks even when its rounded value
is accurate. Local blocks of 512 contributions shorten the deepest
path from n to at most `512 + ceil(n/512)` on crowded nodes. At each
level the subtrees contain disjoint terms. The sum of their absolute
term magnitudes cannot exceed that of the entire row. The same
quadratic bound and exact fallback therefore apply to the shorter
paths. The sum of the incoming path bounds remains conservative across
ranks. In the new profiles on [rank 0](profile-after-0.txt) and
[rank 1](profile-after-1.txt), the exact replay no longer reached
the 30-sample reporting threshold. The [regression test](../../../test/mpi/pencil_hybrid.jl)
uses cancelling beams, an empty rank, contributions from both sides
of a block boundary and residuals on opposite sides of rounding
midpoints. Ambiguous nodes still require the integer sum.

## Reproduction

The wave and conditional means used the solver at
`f258814ca234afd9b663e21c469ab00e7757c4ef` with the drivers here.
Use a Julia project containing this checkout, MPI.jl 0.20.29,
PencilArrays 0.19.13, PencilFFTs 0.15.4, FFTW.jl 1.10.0
(FFTW provider, FFTW_jll 3.3.12+0), Statistics 1.11.5 and SpectralOperators 0.1.10.
The measurements used Julia 1.13.5, Microsoft MPI 10.1.12498.52,
Windows and a single Intel Core Ultra 7 265K workstation. Set
`OPENBLAS_NUM_THREADS`, `OMP_NUM_THREADS` and `MKL_NUM_THREADS` to 1.
With the project activated, run each command from the repository root.
Use a new shared directory for the two restart launches.

```text
mpiexec -n 2 julia --startup-file=no -t1 benchmark/pencil_hybrid_collision_order.jl direct 4096
mpiexec -n 4 julia --startup-file=no -t1 benchmark/pencil_hybrid_collision_order.jl direct 8192
julia --startup-file=no -t1 -O0 benchmark/hybrid_collision_order.jl
mpiexec -n 2 julia --startup-file=no -t1 benchmark/pencil_hybrid_collision_cost.jl write restart
mpiexec -n 2 julia --startup-file=no -t1 benchmark/pencil_hybrid_collision_cost.jl replay restart
mpiexec -n 2 julia --startup-file=no -t1 benchmark/pencil_hybrid_collision_cost.jl profiles
mpiexec -n 4 julia --startup-file=no -t1 benchmark/measurements/pencil_hybrid_order_2026_12_27/layouts.jl
julia --startup-file=no -t1 benchmark/measurements/pencil_hybrid_order_2026_12_27/check.jl
```

The cost run writes one profile per rank into `profiles`. The optional
`joined` argument in place of `direct` in the order driver selects the
other synchronized method. On the wider y grid repeat these commands
on four and eight ranks. Both joined commands report one failed check.

```sh
mpiexec -n 4 julia --startup-file=no -t1 benchmark/pencil_hybrid_collision_order.jl direct 8192 ywide
mpiexec -n 4 julia --startup-file=no -t1 benchmark/pencil_hybrid_collision_order.jl joined 8192 ywide
```

The [independent checks](check.jl) use only Julia standard libraries.
They rebuild the 3 × 3 generator, explicitly sum all 120 unordered pairs
for each sample, recompute each uncertainty and check the reported
decisions, including the failures. The [initial check](checks.txt)
covered two ensembles. The [expanded check](layout-checks.txt) passed
1,855 statistical checks, 1,590 rank comparisons, 49 trajectory checks,
17 angular checks, 6 restart checks and 43 occupancy checks. A reproduced
failed decision counts as agreement with the stored result.
