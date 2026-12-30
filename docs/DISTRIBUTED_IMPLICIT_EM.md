# Coupled implicit electromagnetic PIC on physical pencils

## Contract and tests

This F13 slice of P18 and M034 starts from `6b75cade`. It uses the
[serial midpoint equations](IMPLICIT_EM.md), the
[distributed spectral operators](DISTRIBUTED_FOURIER_OPERATORS.md) and
[physical-pencil charge, current and particle transport](DISTRIBUTED_EMPIC_IMPLEMENTATION.md).
The admitted case is three periodic odd axes, CIC, TSC or PCS, CPU Float32 or Float64,
nonrelativistic velocities, exact total neutrality and fixed populations at rest.
All three velocity and field components evolve at integer times. The field
energy is `(E² + c² B²)/2` per unit volume with `ε₀ = 1`.

The tests use an independent transverse vacuum wave with the midpoint
phase `2atan(c|k|h/2)` and a uniform cold plasma mode with
`ω² = ∑ nₛ qₛ²/mₛ`. These distinguish the two curl signs, a missing current,
wrong mass or cell volume and the half-step offset. The acceptance bound for
each mode is 32 times the larger of the requested nonlinear tolerance
and 64 times machine epsilon. For the nonuniform charged trajectory, compare
all stored fields, currents, positions, velocities, marker IDs and source
metadata with the serial solution after unequal steps. Allow 128 times
the same tolerance for the two nonlinear solves and FFT roundoff. Retain
the default 256-epsilon constraint gates independently. Check the exact
signed work identity and unmodified published values after an asymmetric
rejection, exhausted solve budget and damaged checkpoint. Require matching
layout replay to preserve the saved bits. Compare changed layouts within
the same physical error budget.

The resource boundary is local field and Newton vectors, a shape-dependent halo,
routed particles and small global reductions. No step gathers the global
grid or solves a replicated system. The tests check ownership and local vector
sizes. The measurements below cover a single machine. Multi-node scaling
and production workloads need separate measurements.

## Coupled plasma and light wave

The [MPI driver](../benchmark/pencil_implicit_wave.jl) places one unit-mass
electron and a fixed neutralizing ion per cell on a 9³ grid of lengths
(9, 4.5, 4.5). The marker weight is 1/4 and c = 2. Write transverse
pairs as complex numbers. With k = 2π/9 and ω² = 1 + c²k², the wave is

```text
E = exp(i(kx − ωt)) / 16
B = ik E / ω
v = −i E / ω
```

The velocity stays parallel to B, so the longitudinal force vanishes.
Every transverse plane translates uniformly, leaving its deposited
density unchanged. The common rotation angle per midpoint step is
2 atan(ω h/2). This gives both a discrete trajectory and an independent
continuous-time limit. Electric, magnetic and electron velocity
errors are maximum complex differences divided by each wave amplitude.

At time one the errors were 0.09517, 0.02568 and 0.006551 at h = 1/2,
1/4 and 1/8. The two orders were 1.890 and 1.971 in all three variables
on 2, 4 and 8 CPU ranks. The required range was 1.8–2.2 with a finest
error under 0.01. The maximum discrepancy from the discrete trajectory
was under 7.7 × 10⁻¹⁰ and relative energy drift under 7.9 × 10⁻¹⁰.
A vacuum frequency, a plasma-only frequency and the wrong magnetic
sign each failed their discriminators. This tests the coupling in
time. The mode has no unresolved longitudinal structure.

### Exact moment replay and cost

The distributed moment accumulator first bounds each rounding error.
If a contribution lies outside the certified arithmetic range, all
ranks must rebuild every sum. Otherwise an owner recomputes only the
nodes with ambiguous rounding. Senders still form all remote exact
contributions. Each receiver applies its own mask. One test sends
opposite unit charges and a residual of 2⁻⁸⁰ from different ranks.
It forces a single-node replay. A 2⁻¹⁶⁰ input forces complete replay.

An untouched cell needs no private integer accumulators, even in a
complete replay. The first local or incoming term creates them.
Each marker supplies one signed weight for all requested components.
The stencil copies its amplitudes before the next marker reuses them.
On the [sparse 65³ test](../benchmark/measurements/pencil_exact_moments_2026_12_28/current/moments.md),
peak rank allocation per deposit fell from 59.70 to 19.55 MB.

For the [paired samples](../benchmark/measurements/pencil_implicit_2026_12_26/),
use Julia 1.13.5 with MPI.jl, PencilArrays and PencilFFTs and run

```julia
import MPI
for ranks in (2, 4)
    run(`$(MPI.mpiexec()) -n $ranks $(Base.julia_cmd()) --startup-file=no --threads=1 -O2 --project=$(Base.active_project()) benchmark/pencil_implicit_wave.jl cost`)
end
```

The baseline is `89a65b79`. The candidate uses selective exact replay.
The last five repetitions each ran eight steps at h = 1/8. The table
gives the median of the maximum per rank. Peak process memory includes
compilation. The logs record setup time, step time, step bytes,
diagnostic time and process peak bytes in that order.

| Ranks | Replay | Step ms | MB per step | Setup ms | Diagnostics ms | Peak GB |
|---|---|---:|---:|---:|---:|---:|
| 2 | Full | 128.00 | 49.68 | 50.95 | 3.98 | 1.126 |
| 2 | Selective | 106.01 | 46.27 | 75.96 | 3.80 | 1.164 |
| 4 | Full | 142.94 | 35.11 | 201.18 | 6.45 | 1.113 |
| 4 | Selective | 53.58 | 33.09 | 114.51 | 3.54 | 1.081 |

All reported numerical errors and energy drifts matched exactly at
each rank count. Allocation fell 6.9% and 5.8% per step. Setup and
process peak increased on two ranks. Timing varied with other jobs on
this shared workstation. The small grid does not establish scaling.

## Running a step

Every rank calls the same operations with a grid from
`distributed_fourier_grid`. Keep a typed population vector even on ranks
with no markers. The following example assigns each rank a neutral pair.

```julia
using HybridPlasmaPIC, MPI, PencilArrays, PencilFFTs
ensure_mpi_initialized!()
grid = distributed_fourier_grid((9, 9, 9), (4.5, 4.5, 4.5))
species = [ParticleSet{3,Float64}(1; q, m = 1) for q in (-1, 1)]
for ps in species
    ps.weight[1] = 1 / 8
    ps.x[2][1] = 4.5 * (mpi_comm_rank() + 0.5) / MPI.Comm_size(MPI.COMM_WORLD)
end
model = distributed_implicit_empic(grid, species; mobile = [true, false], c = 2)
fill!(parent(model.fields.E[3]), 0.1)
init!(model, species)
step!(model, species, 1 / 8)
d = implicit_em_diagnostics(model)
save_mpi_checkpoint("implicit-snapshot", model)
load_mpi_checkpoint!(model, "implicit-snapshot")
```

The default is `shape=CIC()`. Set `shape=TSC()` or `shape=PCS()` on
every rank for the wider shapes. The two charge deposits, current and
both force gathers use the same shape. The [cross-rank histories](../benchmark/measurements/implicit_clouds_2026_12_29/README.md)
start on two ranks, continue on four with a changed decomposition,
then resume on two ranks.

Set [`n_sub`](../benchmark/measurements/implicit_clouds_2026_12_29/gauss/lines/substeps/README.md) to the same positive integer on every rank to solve the
coupled system repeatedly within each requested interval. Each solve
uses the represented duration `dt / n_sub` and a fresh nonlinear budget.
Every positive substep must have a normal half and advance the clock.
Between substeps, the solver moves particles to their new owners,
redeposits charge and checks the completed interval. These fields and
particles remain private until the final substep passes. A rejection
at any point retains the preceding public state on every rank.

The clock adds each represented substep separately. The step counter
increases once per successful positive call and `last_dt` stores the full requested
interval in grid precision. Both current arrays and density snapshots
cover only the last substep. Its midpoint lies at `-last_report.dt / 2`
relative to the new clock. The report gives this substep's residuals,
work, iteration counts and changes in energy and momentum, with the
completed call's step number. The default `n_sub=1` keeps the original
schedule.

Set `reduce_turns=true` on every rank at construction to preserve the
subcell phase of [long periodic flights](IMPLICIT_EM.md#retaining-phase-across-periodic-turns).
The owning rank evaluates both wrapped trial positions before the
locality check or routing. A midpoint can require a different owner
even if the marker returns to its starting cell. The policy changes
neither the selected stencil nor the number of field samples per marker.
The default `false` retains the native floating-point lifts.

The nonlinearity, constraints and budget keywords have the
[serial defaults](IMPLICIT_EM.md#actual-coupled-map). Positions start inside
the periodic box. Initialization moves particles to the pencils owning
their lower cell nodes and projects E onto Gauss's law. The seed B must
already have negligible divergence. The stepper binds population order,
identity, charge, mass, weights, IDs, tags and fixed positions. A
[substitution on one rank](../benchmark/measurements/implicit_clouds_2026_12_29/owners/README.md) fails collectively
even if the replacement shares every particle array. Calls require
exclusive use of the grid, stepper and populations. Use the wrapped grid's
normal lifetime rules for FFT plans and communicators.

## How a trial crosses a rank boundary

Newton and GMRES keep all three velocity unknowns for a mobile marker on
its opening rank. Each residual forms detached midpoint and endpoint
populations using the mean of the trial and opening velocities. Each copy
travels to the owner of its own cell. This keeps both density deposits
and both field gathers within a local pencil and its stencil halo. The
midpoint copies carry a temporary return rank and row for the interpolated
fields. Public marker IDs and tags are independent of these addresses.
A [range check](../benchmark/measurements/implicit_clouds_2026_12_29/range/README.md)
replays tiny or overflowing gathered components on the interpolation
rank. It applies equally to routed and local orbits.

The raw current comes from the midpoint markers. A distributed spectral
projection sets its divergence to match the actual endpoint charge change.
The implicit solver sums the three raw current, three electric and three
magnetic components before projection. The nine exact scalar sums share
a collective reduction. The owner of the zero mode accounts for transform
scaling and restores any mean lost beyond the retained spectrum's
rounding bound. [Opposing streams](../benchmark/measurements/implicit_dc_2026_12_28/README.md) exercise this
case even when the solver would otherwise accept a zero residual.

On the odd grid, a component along an axis that depends only on that
coordinate contributes a gradient and a uniform term. The solver uses
one additional maximum reduction of 6(nx + ny + nz) plane extrema per residual
to detect [nearly planar inputs](../benchmark/measurements/implicit_dc_2026_12_28/planes/README.md).
This reduction also carries the maximum density change and a
deposit failure code. A private charge or current outside the
working range rejects the trial on all ranks before the transform.
The configured probe retry limit still applies.
If the largest plane spread is at most √ε times the peak, it subtracts
a plane value in transform scratch wherever the subtraction is exact
by the factor-of-two criterion. The original sum determines the uniform
term. When the unshifted field requires scaling, a [new bound](../benchmark/measurements/implicit_dc_2026_12_28/planes/scale/README.md)
uses the shifted transform inputs and the retained physical mean.
A mean that would become subnormal under transform scaling can
be returned in physical space after the inverse. The stored raw current
and trial fields remain available for the original checks.

That reduction also carries the largest absolute density change.
A weak current or short step can give a subnormal increment even
when the corrected current is normal. Scaling it down for the FFT
can lose the digits that division by the step would restore. Even
a normal increment can lose precision if a large transverse current
and the factor 1/h force a large common scale.

For h below one, every pencil raises the interval toward [1, 2) and
the density change by the same power of two. It can raise both further
when the largest nonzero increment is below the transform's lower
bound. The shift reserves FFT headroom for the increment and keeps
the interval finite. Stationary charges drop out of the scale estimate
when the difference fits the grid precision. The original endpoints
still determine the rounded FFT input and the continuity gate. The
moving-plane test checks the current against the Fourier series of
that represented density change with and without an independent
transverse stream. The [measured rate errors](../benchmark/measurements/pencil_exact_moments_2026_12_28/current/README.md)
include both explicit and implicit steps and checkpoint replay.

Projected endpoint E and B and the opening fields form the means used for
the Boris force and both curls. Every Arnoldi inner product, norm, block
scale and accept or retry decision uses all ranks. The right preconditioner
inverts the vacuum Maxwell equations on each rank's spectral modes. GMRES
uses at most `min(memory, 6prod(grid.n))` vectors on every rank.

A component that depends only on its own coordinate has zero curl.
The two midpoint curls use one more maximum reduction over
4(nx + ny + nz) plane extrema. If the spread of a plane is at most
√ε times the magnitude of its maximum, the solver subtracts that
maximum in scratch before the transform. The subtraction is exact
within this range. Every pencil sharing a plane uses the same offset,
preserving transverse jumps across ranks. The force and work use the
full midpoint. [Uniform fields and a transverse step](../benchmark/measurements/implicit_clouds_2026_12_29/curl/README.md)
test both cases against direct trigonometric derivatives.

Before publication the solver also [checks the two derivatives of
each curl component separately](IMPLICIT_EM.md#actual-coupled-map).
A level on a single transverse line can disappear from one derivative
and remain in the other. The two terms use separate line offsets.
Ranks sharing a split axis exchange both pairs of extrema in one
maximum reduction per vector field, reusing the idle directional probe
buffers. If any rank shifts a line, all ranks recompute the corresponding
curl component as a signed divergence. For a strongly amplified
derivative the ranks use the global peak of both shifted inputs to
agree on [a common scale](../benchmark/measurements/implicit_clouds_2026_12_29/gauss/device/lines/substeps/pencils/amplified/README.md).
The original residual and the
additional Maxwell check must both pass. See the
[rotating pair tests](../benchmark/measurements/implicit_clouds_2026_12_29/gauss/device/lines/substeps/magnetized/README.md)
for independent field, current, work and restart checks.

For each [divergence check](../benchmark/measurements/implicit_clouds_2026_12_29/gauss/lines/README.md)
the solver computes extrema along each derivative line of E, B and, on
positive intervals, J. Levels may differ between transverse lines.
When the range on a line is at most √ε times the magnitude of its
maximum, subtracting that maximum in scratch is exact. This preserves
a weak axial pulse on a large transverse wave. Complete local lines
need no communication. For a split axis, ranks sharing the lines
reduce four values per line at zero duration or six on a positive
step in one maximum reduction on their existing subcommunicator.

A vector constant along its componentwise derivative lines has zero
divergence. The solver keeps such a vector unchanged whenever its
target divergence is zero. This covers B, E with zero deposited charge
and the raw current with unchanged charge at every node. All pencils
check for jumps across rank boundaries before keeping a transverse
seed or trial. For each trial the existing plane reduction also
identifies which vectors pass the local test on every rank. For each
nonzero candidate, ranks sharing a split axis broadcast one value per
line and check equality. A global vote determines whether to project.

A fresh residual, the continuity, Gauss and magnetic-divergence gates and
the exact rational work and momentum reductions precede publication.
The final [Maxwell check](IMPLICIT_EM.md#actual-coupled-map) uses the
larger residual for the raw and projected endpoint on each pencil before
the global maximum. It reuses the same curls, current and reductions.
A failure on one pencil rejects the step on every rank, preserving the
previous work report. Earlier schema 1 reports retain their saved raw
norms on restore.
The report separates particle, interpolation, current-correction and
field work. A smaller solver tolerance need not remove correction work.
For a completed step, live validation and restore reduce the mobile mass,
kinetic energy, three momentum components, field energy and two inner
products for each of the raw and corrected currents alongside the three
constraint maxima. The same reduction includes the inner product of the
two currents so both work values must be consistent with a common
rounded electric midpoint. Each rank checks the [opening particle and field
bounds](IMPLICIT_EM.md) and the current work against these exact global
sums, even when its pencil holds no particles. Diagnostics reuse the
global sums. The final residual checks tied rows before the collective
acceptance decision, including a tie seen on just one pencil.
The zero-duration call validates without advancing the clock. If no rank
owns a mobile marker with both nonzero weight and nonzero charge, each
pencil must have unchanged charge and zero raw and corrected current.
The decision uses the separate charge and weight factors, even when their
product would underflow. If the last substep accepted
the initial Newton iterate, the particle moments cannot change. The same
source check then applies when all weighted mobile charges are at rest
across all pencils. A raw current component needs motion in that direction
on at least one rank. The density agreement reduction also checks this
condition. When the initial iterate passes and both field energies
vanish, the same reduction checks the [electric residual](IMPLICIT_EM.md#publication-and-persistence)
using the duration of the last substep. At least one rank must reach
the recorded maximum and none may exceed it. A recoverable rank-local
failure leaves all ranks at the last published boundary.
Process loss, fatal resource failures and MPI transport errors are outside
that guarantee.

## Restart and limits

The pencil manifest `pencil_implicit_empic_manifest.ser` names checksummed
rank records. Schema 1 uses native lifts and schema 2 uses
`reduce_turns=true`. The [component forcing option](../benchmark/measurements/implicit_em_turns_2026_12_27/forcing.md)
adds two to either schema. These four CIC schema numbers remain
unchanged. Add four for TSC and eight for PCS. For `n_sub > 1` add
twelve and store the common count in the configuration. A restore using
the wrong shape or count fails even for a uniform field. Component forcing uses
the maximum equation defect across
all ranks to cap the inner GMRES tolerance. The saved policies must match the destination,
including when repartitioning. The files store the full synchronous clock, the last
solver and work report, E, B, raw and corrected midpoint J, the opening and
closing densities and all local particles. Restore validates policy, report,
ownership, redeposited charge and physical constraints in private storage.
It publishes the saved arrays without recomputing the fields. Existing
explicit and serial files have separate readers.

New records include `projection = :transverse_lines_v1` in the
configuration on every rank. Older records lack this tag. On restore
they keep the earlier FFT order for solved field changes, including
through a second save. A final trial with no Newton correction still
preserves a transverse input exactly. Successful initialization selects
the new order. A mismatch between manifest and rank policies aborts
restore before publication. See the [continuation checks](../benchmark/measurements/implicit_clouds_2026_12_29/gauss/lines/trial/README.md).

The default restore requires identical ordered pencils. Pass
`repartition = true` for a different valid process grid or rank count.
Particle ownership and row order can change. Subsequent reductions and
transforms can round differently. The method makes no bitwise continuation
claim across layouts. The [pencil checkpoint limits](DISTRIBUTED_ELECTROSTATIC_IMPLEMENTATION.md)
on trusted serialization, shared storage and generation publication apply.
Relativistic motion, per-species schedules, collisions, device execution and the
implicit Yee family remain outside this spectral entry point.

## Local verification

Julia 1.13.5 on Windows with Microsoft MPI, MPI.jl 0.20.29,
PencilArrays 0.19.13, PencilFFTs 0.15.4 and FFTW 1.10.0 ran the
[focused checks](../test/mpi/pencil_implicit_empic.jl) with one Julia
thread per rank, one BLAS thread, `-O0` and bounds checks.
In the working tree based on `76ca8a14`, two, four and eight ranks
passed 546, 932 and 1,704 rank-local assertions respectively. The
adjacent explicit pencil EMPIC file passed 1,117 on four ranks.
Different local marker counts give different assertion
counts. The serial Krylov, implicit EM, implicit hybrid, implicit Yee
and shock CN checks passed 2,860 assertions on the staged implementation
against `6b75cade`.

A separate fresh-process check of the staged implementation used six
markers on a 5³ mesh of spacing 1/2. Three mobile and three fixed
markers had opposite unit charges, unit masses and weights 1/8,
1/16 and 1/16 per species. Two ranks saved after 3/8 and again after
another 1/8. Two fresh ranks on the original pencils reproduced the
second step with zero maximum differences in the stored fields, positions
and velocities. Four fresh ranks on the other pencil axis differed by
at most 3.45 × 10⁻¹⁵ in the fields and 1.15 × 10⁻¹⁴ in the particles.

The following two warm repetitions used the same first checkpoint on
one Intel Core Ultra 7 265K. Each column reports the independent maximum
over ranks in milliseconds, except allocated bytes for the step and
the process peak in decimal GB. The peak includes compilation. These
small local trials provide a resource check only.

| Ranks | Load | Step | Diagnostics | Save | Bytes per step | Peak GB |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 2 | 6.53 | 13.52 | 2.80 | 64.19 | 7,254,549 | 0.982 |
| 2 | 5.22 | 13.12 | 2.46 | 40.74 | 7,254,405 | 0.983 |
| 4 | 19.80 | 53.95 | 3.03 | 103.88 | 6,549,616 | 1.001 |
| 4 | 9.40 | 21.57 | 2.00 | 55.64 | 6,549,664 | 1.001 |

Further qualification includes multi-node costs, fully independent
particle positions, the other backend combinations of M034 and hosted
checks on the integrated revision.

## Keeping local Newton trials local

Every rank checks the anchors of both the endpoint and mobile midpoint
trials. An anchor in the owned slab or on the immediately preceding
periodic cell can reach only the slab and its stencil halo. CIC uses
offsets 0 and 1 from the lower cell. TSC and PCS use at most −1 through
2. The local drift window reserves one more cell on either side, with
each node represented once on a thin periodic axis.
When every rank satisfies this condition, the solver deposits directly,
gathers the force into the original order and avoids trial migration
and force return. Otherwise all ranks route the trial as before. Only
mobile rows participate in the midpoint current and force. Fixed charges
still enter the endpoint density. The accepted endpoint always passes
the usual ownership transfer.

The [MPI tests](../test/mpi/pencil_implicit_empic.jl) include a neutral
moving pair interleaved with stationary species, duplicate full-width
IDs and tags, a periodic seam in the halo and a remote midpoint outside
it. The focal suite passed on 2, 4 and 8 ranks. The reported rank-zero
counts were 396, 364 and 364.

For the charged wave above, all three amplitude errors, discrete errors
and energy changes matched the selective-rounding implementation at
`b32a07ae` on 2 and 4 ranks. Two-rank allocation fell from 46.27 to
41.24 MB per step. The separate median timings were 106.01 and
[104.98 ms](../benchmark/measurements/pencil_implicit_2026_12_26/local-2.txt).
The [first four-rank run](../benchmark/measurements/pencil_implicit_2026_12_26/local-4.txt)
was slower, 162.88 versus 53.58 ms. Its five repetitions ranged from
125 to 418 ms as the machine's workload changed.

A second measurement used two groups of four ranks, with one group
waiting during the other group's measured steps. Run the driver above
in two shells against the respective Julia projects. Replace `cost` with
`A directory` and `B directory`, pointing both at the same new empty
directory. After warmup the groups take turns in the order
`ABBAABBABAAB`. The table gives medians over the six trials for each
group. The result supports a reduction in allocation. The step timings
overlap and setup and diagnostic costs increased.

| Four ranks | Step ms | MB per step | Setup ms | Diagnostics ms | Peak GB |
|---|---:|---:|---:|---:|---:|
| [A, migrated trials](../benchmark/measurements/pencil_implicit_2026_12_26/paired-4a.txt) | 122.48 | 33.09 | 48.27 | 6.16 | 1.088 |
| [B, local where possible](../benchmark/measurements/pencil_implicit_2026_12_26/paired-4b.txt) | 103.10 | 30.22 | 54.99 | 7.15 | 1.076 |

## Separating time, mesh and particle errors

The [compressible sheet](../benchmark/measurements/implicit_clouds_2026_12_29/sheets/README.md)
drives both the mean field and nonuniform charge on a 3 × 9 × 5 grid.
The independent Gauss and continuity checks use all three spatial
derivatives. Each rank passed 1,119 assertions on 2, 4 and 8 CPU ranks.
The separate line study measures mesh and sampling errors.

The [standing-wave experiment](../benchmark/pencil_implicit_refinement.jl)
propagates both curl signs through a distributed axis. The grid has
3 × n × 5 cells in a box of lengths (1.5, 8, 2.5). Each cell contains
one fixed ion on the lower node and m electrons at fractional offsets
α along y. All charges and masses have unit magnitude. The ion weight
is the cell volume and the electron weight is that volume divided by m.
Each offset repeats in every cell. A sample has only m independent
offsets across all 15 × n × m electrons.

Write transverse pairs as z + i x. Set E at node j along y to
A exp(iσ2πj/n), with A = 1/8, σ = ±1, c = 2 and k = 2π/8. The
magnetic field and velocities start at zero. A CIC gather multiplies
that mode by Gα. Depositing the gathered response applies its complex
conjugate. Each electron plane translates uniformly in x and z. Its
velocity stays parallel to the gathered magnetic field, so the
longitudinal force vanishes. This makes the following amplitudes an
exact solution in real arithmetic, including the particle response.

```text
Gα = 1 − α + α exp(iσ2π/n)          R = mean |Gα|²
ω² = c²k² + R                       θ = 2 N atan(ω h/2)
E = A cos θ                          B = σ k A sin θ / ω
vα = −Gα A sin θ / ω                 Δxα = −Gα A (1 − cos θ) / ω²
```

Here Δxα denotes the transverse displacement after N midpoint steps.
Both midpoint currents have amplitude R A times the average of the
two endpoint values of sin θ / ω. The kinetic fraction of the initial
energy is R (sin θ / ω)². Its change over the final step gives a signed,
independent check of the three work sums and both energy increments.

At t = 1 the experiment changes one resolution at a time. For the
time comparison the reference uses θ = ωt at n = 9 and m = 1. The
mesh comparison keeps four steps and one centered offset, replacing
the CIC pair by point evaluation in the reference. The quadrature
comparison keeps n = 9 and four steps, places m layers at equal
subinterval centers and integrates the CIC pair over uniform α in the
reference. This gives R∞ = 1 − (2/3) sin²(π/n). Each observed order
uses consecutive resolutions and their actual ratio. The limits
were 1.85 to 2.15 for E, B and electron velocity separately. These
ranges span both signs and all three layouts on 2, 4 and 8 CPU ranks.

| Resolution | Range of the measured orders |
| --- | ---: |
| 4, 8, 16 steps | 1.902–1.993 |
| 9, 17, 33 cells along y | 1.962–2.053 |
| 1, 2, 4, 8 centered layers | 1.972–2.005 |

### Sampling uniform offsets

For one step of length one, project the computed E onto its starting
mode and divide by A to obtain e. Inverting the midpoint rotation gives
R = 4(1 − e)/(1 + e) − c²k². The experiment samples 48 deterministic
seeds at each m for positive σ. For each layer, 2α − 1 is uniform on
[−1, 1]. Thus |Gα|² is a constant plus sin²(π/n) times the square of
that random variable. The variance of R is V = 4 sin⁴(π/n)/(45m).
The standard errors of the mean deviation from R∞ and its mean square
are √(V/48) and V √((2 − 6/(7m))/48), respectively.

| Layers | Predicted RMS | Observed RMS |
| ---: | ---: | ---: |
| 1 | 0.03488 | 0.03283 |
| 4 | 0.01744 | 0.01956 |
| 16 | 0.008719 | 0.009224 |

All six estimates were within 3.5 standard errors of their targets.
The endpoint RMS exponent was 0.458, against a prediction of 0.5
and an acceptance range of 0.2 to 0.8. The [measurements and independent
dense solves](../benchmark/measurements/pencil_implicit_2026_12_27/README.md)
give the timing, memory, checks and reproduction commands. This experiment
isolates sampling of the transverse response. Fully independent particle
positions would also generate density fluctuations. The [CUDA Yee
experiment](CUDA_IMPLICIT_YEE_EM.md#separating-particle-loading-from-time-and-mesh-errors)
uses a staggered grid and a different distribution of offsets.

### Independent particle positions

For [the spatial sampling test](../benchmark/measurements/pencil_independent_2026_12_28/README.md)
the positions are independent along all three axes. Each electron has
a fixed positive partner at its initial position. At rest, the first
kinetic energy curvature measures the average of |Gα|² directly.
The normalized measurement is 2 K(h) / (V A² h²). Time orders were
1.9981 to 1.9997 on the three layouts. For 256, 1,024 and 4,096
pairs the RMS exponent was 0.446 with jackknife standard error 0.068.

One two-rank solve stopped at a small raw Maxwell row before its
projected counterpart passed. A line trial that could stop iteration
now includes the projected fields in its local maximum. Ranks use the
existing collective maximum. The final coupled check is unchanged.
On the affected sample the maximum residual fell from 1.019e−11 to
3.33e−14 against the original tolerance of 1e−11.

## Maxwell inverse and physical controls

All ranks choose the [packed or separate transforms](../benchmark/measurements/pencil_independent_2026_12_28/vacuum/README.md)
from the global scales and grid metadata. For a general field each
rank retains only its own spectra. For an exactly repeated line the
[paired inverse](../benchmark/measurements/implicit_clouds_2026_12_29/axial/planes/mixed/polarization/README.md)
uses a temporary one-dimensional spectrum per rank, derived from
the same samples that verified agreement across pencil seams. The inverse handles a wave parameter that underflows
before division by the scale ratio. The [uniform two-species test](../benchmark/measurements/pencil_independent_2026_12_28/homogeneous/README.md)
matched an exact fractional midpoint solution at 2, 4 and 8 ranks.
A separate charged-plane and traveling-wave experiment passed all
446 checks per rank at two ranks. These tests ran on a single node.

### Fixed mesh on a single workstation

[Separate charged-wave runs](../benchmark/measurements/implicit_dc_2026_12_28/separate/README.md)
on a 9³ mesh measured 54.71, 40.10 and 40.11 ms per step with two, four
and eight CPU ranks after the weak Boris increment repair. Peak per-rank
allocation per step decreased from 26.01 to 18.86 MB between two and
eight ranks. Temporal orders for the electric field, magnetic field and
particle velocity remained between 1.890 and 1.971. Scaling on larger
meshes and across nodes is still open.

[Exact moment reduction and continuity](../benchmark/measurements/pencil_exact_moments_2026_12_28/README.md)
keep integer sums with binary scales through the exchange and avoid
exact continuity arithmetic only on provably smaller residuals. A
second comparison on the same 9³ problem matched all 112 per-rank
state hashes. The two-, four- and eight-rank median step times fell
from 57.55, 50.43 and 70.27 ms to 46.06, 35.68 and 39.13 ms, respectively.
Allocation per step on the highest-allocating rank fell by 17.5–26.9%.
