# Common implicit substeps and transverse curl checks on one NVIDIA GPU

These tests start from `8e93ed5d`. They use Julia 1.13.5, one Julia
thread, one BLAS thread and an RTX PRO 4000 Blackwell with driver
596.36. The [driver](run.jl) checks the package path and the physical CUDA and
cuFFT backends. Scalar indexing is disabled. MPI remains uninitialized.
This is a single-device experiment. It does not exercise migration,
multiple GPUs or CPU decomposition.

## An offset on a different grid line

Use a 3 × 3 periodic vacuum grid with mesh spacings 2⁵⁸ and 2⁻⁷.
The only initial field is E_z. One long-axis index carries a uniform
level, and the other two carry a pulse at the first short-axis node.
Exchange the two axes and move the level among all three lines.
The level is one in Float64 and 2²⁹ in Float32. The pulse is signed
and ranges from ε/64 to ε in the storage precision. The light speeds
are 2⁻³² in Float64 and 2⁻²⁰ in Float32. Each fresh solve uses
an interval of 1, 2, 4, 8, 16 or 32.

The [independent check](curl.jl) subtracts adjacent samples before
multiplying by π / (L sin(π/3)). These are the two nonzero entries
of each three-node spectral derivative row, with opposite signs.
It differentiates the represented endpoints separately. It checks the
two Faraday rows and the Ampère row for E_z, and verifies that the
other components and currents vanish. The absolute limit remains 64ε.
The check reads the proposed fields after the production call returns
or rejects a Maxwell residual. Storage refusals have no completed
proposal and are counted separately.

Each interval policy gave the same counts on both CUDA releases.
Each row covers 432 trials per release and policy. The largest
residual admitted by the earlier solver reached 1,238.22ε.
The revised solver admitted at most 51.60ε in these trials.
The nearest measured residual was more than 6ε from the threshold.

| Solver | Precision | Accepted | Maxwell refusals | Storage refusals | Incorrect admissions | Incorrect refusals |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Earlier | Float32 | 309 | 81 | 42 | 66 | 34 |
| Revised | Float32 | 277 | 113 | 42 | 0 | 0 |
| Earlier | Float64 | 351 | 81 | 0 | 69 | 34 |
| Revised | Float64 | 316 | 116 | 0 | 0 | 0 |

A single constant subtracted from every input can erase the pulse
when the first node lies on the high line. If the level is elsewhere,
a multidimensional transform can still lose the pulse. The revised
certificate gives each partial derivative in both curls a separate
input. It subtracts the first midpoint of that derivative's own line.
The second batch runs when a component varies on more than one axis
or when equal shifted values conceal an endpoint difference across a
transverse line. The change preserves the original report when both
checks pass. The [device tests](../../../../../../../test/device/cuda_implicit_em_curls.jl)
also exercise both signs and every pair of distinct axes in two and
three dimensions with electric and magnetic seeds.

## Dynamics and replay

The [registered substep tests](../../../../../../../test/device/cuda_implicit_em_substeps.jl)
compare a complete call with two, three or four single-interval
solves. They compare both currents, fields, particles, displacement
remainders and the final report exactly. The recorded work and both currents describe
the last substep. The analytic uniform plasma
rotation uses the accumulated midpoint angle 2 atan(h/2) per substep
at unit plasma frequency. Two neutral tracers travel in opposite
directions at speed 512 along each axis. Their represented positions
plus remainders must equal exact rational flights reduced by the
domain length. A fixed population stays unchanged.

The [charged flights](turns.jl) use two counterstreaming particles of
charge −1, mass 256 and weight 1/64 on a 3 × 5 × 3 mesh. Two fixed
positive markers neutralize them. In each of six successive solves,
each mobile marker travels more than a full period along every axis.
The test reduces the represented midpoint velocity times the duration
with exact rationals and checks the endpoint coordinate plus its
remainder. It recomputes the CIC charge, raw current and force. It
also differentiates E, B and the corrected current directly with the
odd-grid differentiation matrix in physical space. The independent
checks run after every single solve. The corresponding three-solve
calls reproduce the same closing states and final openings exactly.

The `peak_errors` entries give the Gauss, magnetic divergence,
continuity, Ampère, Faraday, Lorentz, charge and raw current errors
in units of ε. Across the six solves under both schedules, the
first five peaks stayed below 0.115ε and the charge and current
errors stayed below 0.219ε. The force residual stayed below
7.678ε in Float32 and 16.040ε in Float64.

In the late rejection test, the one-iteration budget leaves the
trial velocity at 1/8. The electric field increases linearly.
The undamped velocity error on solve j is (2j − 1)h²/16. With
h = 7/2048 in Float32 and 5/33554432 in Float64 only the sixth
solve exceeds 64ε. The second three-solve call therefore fails at
its last solve. The test checks the complete snapshot, both opening
states and the original particle bindings after repeated refusals.

The [dense calculation](../../../../../cuda_implicit_em_2026_12_28/intervals/dense.jl)
solves the six-component physical-space system from the stored opening
of the last substep. It constructs an independent charge lift and
shape weights. All five signed work terms must agree in sign and
remain within the original 96ε absolute bound. The raw `lims` columns
measure velocity, periodic position, E, B, raw current, duration times
corrected current and signed work in units of ε. With three common
substeps the maximum errors were below 27.844ε in Float64 and
0.064ε in Float32. The maximum work discrepancies were below
0.463ε and 0.004ε, respectively.

The [wave study](wave.jl) uses a circularly polarized plasma wave
with frequency ω = √(1 + 4(2π/9)²). It holds the mesh and number of
markers fixed. A fixed call of duration one and two calls of durations
1/4 and 3/4 each use two, four or eight substeps per call. The exact
discrete phase is the sum of 2 atan(ωh/2) over the represented
substeps. Against continuous time, the electric, magnetic and
velocity orders were 1.8900–1.9708 for fixed intervals and
1.9380–1.9840 for prescribed intervals. The maximum relative
discrepancies from the discrete rotation were below 7.30 × 10⁻⁷ in Float32
and 1.01 × 10⁻¹² in Float64. Relative energy drift was below
4.10 × 10⁻⁸ and 8.22 × 10⁻¹⁵, respectively.

The [restart driver](cross.jl) writes schemas 5 and 6 after zero,
one and two calls in both precisions and dimensions one through three.
An empty destination on the opposite CUDA release loads each raw
checkpoint and run archive. It must preserve the state across a
zero-duration call and reproduce the next step exactly. The driver
checks the writer's CUDA and cuFFT package versions before comparing
the remaining state. This tests one machine and two releases.

The [historical reader](replay.jl) checks actual fixed schema 4 and
prescribed schema 3 files written by the unchanged earlier package.
The earlier solver accepted two Float64 vacuum pulses at h = 8
and reported a zero Faraday residual for both. The independent
residuals were 19.347ε for the pulse of amplitude ε/64 and
154.778ε for the pulse of amplitude ε/8.
The corrected reader preserves the valid continuation and rejects
the over-limit pulse without changing the destination.
Both raw checkpoints and run archives follow this rule.

## Work and transfers

These are the original measurements at `a4704b93`. To reproduce
the original download counts, use the driver and solver from that
revision. The [later comparison](transfers/README.md) uses the current
driver to require one work download per outer step.

The [CUPTI driver](resources.jl) profiles the uniform plasma case with
four markers per cell on 9³ and 17³ meshes. It excludes setup, replays
and snapshots. Each substep originally returned a 3,600-byte signed work record
and a bounded number of 72-byte status records. The registered tests
also check that the same device arrays circulate through the field,
particle and history banks.

Both mesh sizes and both releases gave the following totals per call.
Counts exclude device-local copies and include one eight-byte upload.

| Storage | Substeps | Kernels | Bytes across the host boundary |
| --- | ---: | ---: | ---: |
| Float32 | 1 | 93 | 3,896 |
| Float32 | 2 | 164 | 7,712 |
| Float32 | 4 | 306 | 15,344 |
| Float64 | 1 | 117 | 4,040 |
| Float64 | 2 | 200 | 7,928 |
| Float64 | 4 | 366 | 15,704 |

CUDA.jl reported zero device allocation in each of the fifteen
timed warm calls for all twelve cases per release. Median host
allocations ranged from 166,063 to 570,297 bytes on CUDA.jl 6.4.1
and 82,703 to 250,505 bytes on 6.6.0.

Warm samples record elapsed seconds, host bytes, device bytes and
the final iteration count. Timings on this shared device do not
establish scaling.

## Recorded checks

| Selection | Passed per CUDA release |
| --- | ---: |
| Registered `device/cuda_implicit_em` and `device/cuda_spectral_maxwell` | 6,275 |
| Pulse sweep summaries | 12 |
| Dense comparison for one substep | 372 |
| Dense comparison for three substeps | 372 |
| Circular waves | 432 |
| Charged flights | 248 |
| Work and transfers | 102 |
| Restart writer | 180 |
| Restart reader using the opposite release | 504 |

The historical comparison adds 12 writer and 20 reader assertions
on CUDA.jl 6.4.1.

## Reproduction

Use separate projects developed against the candidate root, one with
CUDA.jl 6.4.1 and one with 6.6.0. For the two earlier controls,
develop the corresponding projects against a clean `8e93ed5d`
archive and run from that archive. Both releases used MPI.jl 0.20.29.
GPUCompiler.jl was 2.10.1 with CUDA.jl 6.4.1 and 2.33.1 with 6.6.0.
For each project, run the following from the working tree in its own
Julia process. Replace `PROJECT` with a fresh directory and select the
intended package versions.

```julia
using Pkg
Pkg.activate("PROJECT")
Pkg.develop(path = pwd())
Pkg.add([
    Pkg.PackageSpec(name = "CUDA", version = v"6.4.1"),
    Pkg.PackageSpec(name = "GPUCompiler", version = v"2.10.1"),
    Pkg.PackageSpec(name = "MPI", version = v"0.20.29"),
])
```

Run the drivers in this directory from the corresponding working
tree root. Keep the driver paths pointed to the candidate even
when running the earlier package. Use new, absolute scratch paths
for `DIR641`, `DIR6` and `OLD`. The writers create the directories.
Use the commands below after setting `OPENBLAS_NUM_THREADS=1`.
Keep the same flags on each invocation. Run one process at a time
with access to CUPTI and the physical device.

```text
julia --startup-file=no --compiled-modules=existing --threads=1,0 -O1 --check-bounds=yes --heap-size-hint=1G --project=PROJECT DRIVER [arguments]
```

| Working tree | CUDA.jl | Driver and arguments | Raw output |
| --- | --- | --- | --- |
| Earlier | 6.6.0 | `curl.jl baseline` | [Earlier pulse sweep](before6.txt) |
| Earlier | 6.4.1 | `replay.jl baseline OLD` | [Earlier pulse sweep and histories](before641.txt) |
| Candidate | 6.4.1 | `run.jl write DIR641` | [Tests and writer](all641.txt) |
| Candidate | 6.6.0 | `run.jl read DIR641 write DIR6` | [Tests, reader and writer](all6.txt) |
| Candidate | 6.4.1 | `replay.jl read DIR6 OLD` | [Both readers](read641.txt) |
| Candidate | 6.6.0 | `turns.jl` | [Charged flights](turns6.txt) |
| Candidate | 6.4.1 | `turns.jl` | [Charged flights](turns641.txt) |

An independent run of the five `device/cuda_implicit_em` files
passed [6,085 checks on 6.4.1](r538suite641.txt) and
[6,085 on 6.6.0](r538suite6.txt). The larger selection above adds
190 checks for vacuum Maxwell. These runs use the same implicit
solver files in private trees with other changes to unrelated
models. The pulse tests exercise the curls. The [follow-up study](divergence/README.md)
checks longitudinal fields with both a high constant line and a low
nonuniform line.
