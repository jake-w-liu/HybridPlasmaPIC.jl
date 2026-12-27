# Collisionless Cartesian CUDA electrostatics

The experiments used the RTX PRO 4000 Blackwell with driver 596.36
on Windows, Julia 1.13.5 with one thread and scalar indexing disabled.
The tested source was `6ae2c612` with the Cartesian electrostatic
extension, tests and driver in this change. Run the commands below
against the same checkout in separate Julia projects. The floor was
CUDA.jl 6.4.1 and the second resolution of major 6 was 6.6.0.

## Independent checks

With [bounds checking on 6.4.1](cext1.txt), 2,785 checks passed.
The [test](../../../test/device/cuda_electrostatic_cartesian.jl)
evaluates periodic spline images on each node and sums the DFT directly.
Its three-step reference uses those values for both forces. There are
22 Cartesian dispatch combinations. D1 Float64 CIC and TSC use the
existing specialized solver. The test includes signed, neutral and empty
populations, unequal spacings, repeated visits on two cells and
mixed Nyquist modes. A density with an x checkerboard and a resolved
y wave must produce the analytic y force. Extra tests cover overflow
after the opening kick, storage overlap, damaged snapshots, reloading
and changed-count restore followed by a step.

A [6.4.1 writer](cewr1.txt) wrote raw states and archives after two steps
and saved the third-step reference for every combination. A fresh
[6.6.0 reader](cerd1.txt) started with empty populations and passed
176 checks on 44 continuations. All restored snapshots matched bit for
bit apart from reader provenance. Each printed next-step maximum over
charge, electric field and velocity was zero. Atomic order can change
between runs.

## A diagonal plasma oscillation

Set the box side to 8 and the mobile charge, mass, number density
and background charge to −1, 1, 1 and 1. All active velocity components
start at cos(2π sum(x)/8)/16 and positions start on a uniform quiet
load. Before sheet crossing the continuum solution has displacement
equal to initial velocity times sin(t) and velocity equal to initial
velocity times cos(t). The largest possible initial slope along the
orbit is 3π/64, below the crossing threshold. The calculation ends at
t = 1. All trajectory errors below are maximum absolute errors across
markers and active directions divided by 1/16.

**Time.** With one particle at each cell center on eight cells per
axis, the sum of the particle indices modulo eight labels equivalent
planes. A displacement u changes each upper CIC weight to 1/2 + u/dx.
The independent solver uses the binomial multiplicities of the D+1
plane offsets to form charge and gather force. It applies the dense
real sine kernel of the Poisson inverse on these planes, then integrates
the reduced equations by RK4. Doubling 256 steps to 512 changes the
answer by less than 10⁻¹². The device steps at 1/4, 1/8 and 1/16
gave position and velocity orders 1.995–2.012 across both precisions
and D1–3.

**Mesh and loading.** At timestep 1/128 the first
[single-layer comparison](cewave1.txt) failed all six mesh checks
against the continuum solution. It passed 84 of 90 checks overall.
Each particle stays in its initial cell. In D1 the deposited charge
then contains only the first difference of displacements while the
gather samples the field at the shifted position. The load leaves
a finite contribution to the error. At 8, 16 and 32 cells per
axis, the last D1 velocity order is only 0.833. The command with
`--single` retains this failed gate, including its original bounds.

To separate that effect, keep the amplitude, interval, reference, meshes
and all thresholds unchanged. Place P translated lattices in the same
box. In direction d, the fractions within each cell are the P stratum
midpoints permuted by the odd multipliers 1, 3 and 5 respectively.
A marker weighs one cell volume divided by P. Each loading is held
fixed through its three meshes. At both P = 8 and P = 32 the orders
were 1.796–1.996. The largest D3 job advanced 1,048,576 electrons.
The [6.4.1](cewave2.txt) and [6.6.0](cewave26.txt) trials each passed
132 checks. This establishes the convergence of the two stratified
loads. It leaves the original one-particle spatial result open.

**Noise.** The [6.6.0 sampling run](cenoise1.txt) used uniformly
distributed independent particles on eight cells per axis with 2, 8
and 32 particles per cell on average. Fit seeds 1–16 and held-out
seeds 101–108 separately. The endpoint log slope of RMS electric
field against inverse loading was 0.437–0.539. The run checked
all 432 integrated charges and 12 slopes.

## Warm costs

The [6.4.1 trace](cecost1.txt) uses one marker per node, five setup
samples including upload and initialization, one warm step, 31 measured
steps and three warm samples for each service. The table gives medians.
Other workloads were active, so these are observations on this machine.

| Cube side and storage | Setup ms | Step ms | Host bytes per step | Device bytes per step | Diagnose ms | Raw save / load ms | Archive / resume ms |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 4 Float32 | 12.436 | 1.224 | 37040 | 4 | 1.265 | 14.496 / 2.665 | 66.877 / 2.594 |
| 4 Float64 | 14.674 | 1.169 | 32352 | 8 | 1.219 | 12.678 / 2.014 | 59.545 / 2.414 |
| 16 Float32 | 13.182 | 1.088 | 39120 | 20 | 5.445 | 14.549 / 2.726 | 63.890 / 3.279 |
| 16 Float64 | 11.479 | 0.999 | 34448 | 40 | 5.859 | 20.701 / 3.343 | 62.263 / 3.428 |

CUPTI observed five 24-byte status downloads, one four- or eight-byte
scalar download and one eight-byte upload per step. Process peak RSS
including compilation was 1,774,788,608 bytes. CUDA allocation accounting
excludes driver memory and library workspaces.

## Reproduction

Use a fresh directory for DIR and a project with the package checkout,
CUDA and MPI. Run outside MPI. The single-layer command intentionally
returns a nonzero exit on the observed mesh errors.

```sh
julia --startup-file=no -t1 --project=cuda641 --check-bounds=yes test/runtests.jl device/cuda_electrostatic_cartesian
julia --startup-file=no -t1 --project=cuda641 benchmark/cuda_cartesian_electrostatic.jl
julia --startup-file=no -t1 --project=cuda6 benchmark/cuda_cartesian_electrostatic.jl
julia --startup-file=no -t1 --project=cuda6 benchmark/cuda_cartesian_electrostatic.jl --loading
julia --startup-file=no -t1 --project=cuda641 benchmark/cuda_cartesian_electrostatic.jl write DIR
julia --startup-file=no -t1 --project=cuda6 benchmark/cuda_cartesian_electrostatic.jl read DIR
julia --startup-file=no -t1 --project=cuda641 benchmark/cuda_cartesian_electrostatic.jl --cost
julia --startup-file=no -t1 --project=cuda641 benchmark/cuda_cartesian_electrostatic.jl --single
```

## Gathering into a kick

The new kernel gathers the three electric components directly into
the half kick. The two force reads in a step no longer
write and reread three per-particle buffers. Scatter, Poisson and
the final kick keep one device error record. A failed deposition
still rejects the step before publication.

These paired measurements compare the original `13843fad` solver
with the fused version. The first pair ran [original](cepa.txt) then
[fused](cepb.txt), the reverse pair [fused](cepc.txt) then
[original](cepd.txt). Both used the same `--cost` driver on 6.4.1,
with the original solver overlaid on `6ae2c612` and the fused version
on `13843fad`. Each arrow runs from original to fused. Durations are
medians of 31 steps per process.

| Cube side and precision | Step ms, first pair | Step ms, reverse pair | Host bytes per step, first pair | Device setup bytes, both pairs |
| --- | ---: | ---: | ---: | ---: |
| 4 Float32 | 0.999 → 0.887 | 1.127 → 0.898 | 37024 → 32592 | 16972 → 15436 |
| 4 Float64 | 1.165 → 0.768 | 0.999 → 0.877 | 32352 → 28496 | 20352 → 17280 |
| 16 Float32 | 1.358 → 1.133 | 1.265 → 1.023 | 39120 → 34640 | 1081580 → 983276 |
| 16 Float64 | 1.196 → 1.165 | 1.209 → 0.955 | 34448 → 30464 | 1294784 → 1098176 |

Device allocations during the step were unchanged. Status downloads
fell from five to three per step. The two scalar transfers remained.
Peak RSS fell from 1.760 to 1.678 GB in the first pair and from
1.793 to 1.772 GB in the reverse pair. Some individual archive,
diagnostic and setup times increased. Other GPU and CPU work was
active, and these short samples do not measure sustained throughput.

The [original on 6.6.0](cext6.txt) passed all 2,785 Cartesian tests.
The [fused solver and primitive suite on 6.4.1](ceopt1.txt)
passed all 4,922 checks with bounds checking. The fused reader on
6.6.0 passed [176 historical checks](ceoptrd.txt) against the original
6.4.1 writer. The [fused diagonal wave](ceoptwave.txt) passed all 132 checks.
