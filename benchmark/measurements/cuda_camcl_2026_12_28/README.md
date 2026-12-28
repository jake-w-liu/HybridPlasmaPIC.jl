# Resident CAM-CL on the RTX PRO 4000

## Original D1 solver

[The D1 checks](line.jl) ran on Julia 1.13.5 outside MPI, with
`--startup-file=no --threads=1,0 -O1 --check-bounds=yes` and one
OpenBLAS thread. Both [CUDA.jl 6.4.1](lg177641.txt) and
[6.6.0](lg1776.txt) passed 40 checks on the original line solver and
the RK4 control. The later Cartesian implementation expands both files.

1. Particles streaming along a uniform magnetic field with speeds one
   and one sixteenth require no Boris impulse. The batch guard was
   insufficient to certify the mixed population. Checking the individual
   rows recovers the exact stationary fields and velocities.
2. With two subdivisions the represented half subdivision for
   `prevfloat(4floatmin(T))` rounds up to the smallest normal number.
   At the next snapshot the former lower bound excluded this accepted
   initial interval. Replay of the smallest legal duration admits the
   opening and still rejects its predecessor.
3. The pair average of `nextfloat(floatmin(T))` and `-floatmin(T)`
   rounds to zero despite incomplete cancellation. The magnetic output
   rejects that case in both orders of sign. Exact cancellation and a
   mean of two maximum finite values remain representable.

## Cartesian qualification

On one RTX PRO 4000 Blackwell with Windows driver 596.36,
[CUDA.jl 6.4.1](cc172641.txt) and [6.6.0](cc1726.txt) each passed
2,935 assertions outside MPI. [test.jl](test.jl) runs the independent
drivers and the resident hybrid and model regressions in fresh Julia
modules. Run it from the package root with the D1 options above and
a CUDA test environment developed against the checkout. The baseline
here uses the original four rate buffers. The measurements cover
Float32 and Float64.

### Analytic waves

[gate140.jl](gate140.jl) follows a transverse circular wave on eight
cells per active axis. The ion velocity and current are parallel to
the magnetic perturbation, so the nonlinear cross terms vanish.
With guide magnitude B, wave number k, charge density ρ = 3/2 and
charge-to-mass ratio 2/3, the two frequencies solve

`ω² − (B k²/ρ) ω − (2/3) B² k²/ρ = 0`.

Both signed roots are checked in D1, D2 and D3, including propagation
oblique to the grid axes. The periodic displacement stays within the
initial nearest-grid-point stencil. The study checks the sign of the
phase, the half-time particle velocity, fields, current and displacement.
It also compares each cyclic copy against an independently iterated
helical advection solution. Observed temporal orders ranged from
1.986 to 2.004 for magnetic field and 1.991 to 2.079 for velocity.

[sound140.jl](sound140.jl) uses CIC on a rectangular 8 by 12 domain
with 16 by 12, 32 by 24 and 64 by 48 cells. The initial density varies
as a cosine with wave vector (π/4, −π/6). Both pressure laws have
derivative 3/8 at the mean density. This gives sound speed 1/2.
The driver checks density, velocity, electric field and pressure.
Measured spatial orders ranged from 1.957 to 2.002. The independent
serial runs of [gate140.jl cpu](cpu-first.txt) and
[sound140.jl cpu](soundcpu.txt) passed 420 and 92 assertions.

### State and replay

[audit.jl](audit.jl) follows four D2 steps with an explicit real
differentiation matrix. Maximum absolute errors were below 2.78 × 10⁻¹⁷
in Float64 and 7.22 × 10⁻⁸ in Float32. Additional tests exercise the
strict magnetic and advective limits, step rejection, pending magnetic
edits, changed subdivisions, replay into an empty population and the
next step after restoring raw and archive records. Atomic deposition
in general particle distributions can change summation order. These
checks establish exact replay on the specific fixtures.

The extension uses the original Float64 line dispatch by default.
Selecting Cartesian storage explicitly enables all four shapes there.
The existing negative controls for unsupported line shapes still run.

### Storage and copies per step

The Cartesian cyclic solver uses one vector rate. The initial velocity
replay borrows the trial, electric and current scratch vectors when no
stage or friction data is live. The four-rate RK4 path is unchanged.
The kicks read the frozen density and velocity in the opening bank
directly. The same qualification driver passed 2,935 checks each on
[CUDA.jl 6.4.1](cc178641.txt) and [6.6.0](cc1786.txt) after these changes.

Run [cost.jl](cost.jl) under CUDA.jl 6.4.1 with the same Julia options
as above. Four CIC ions per node stream along a uniform field, with
two magnetic subdivisions. The driver warms up the solve, profiles one
step with CUPTI and measures nine synchronized batches of five steps.
The [original](cc175cost.txt) and [revised](cc178cost.txt) solvers each
passed all 82 checks of the analytic drift, moments, fields and clock.
Storage counts the device arrays returned by the solver storage
inventory. It excludes FFT plans, library workspaces and allocator
caches. Values below are original → revised.

| Grid | Type | Storage in bytes | Host bytes per step | Median ms per step |
| --- | --- | ---: | ---: | ---: |
| 32² | Float64 | 1,844,248 → 1,770,520 | 359,690 → 352,115 | 11.36 → 11.31 |
| 16³ | Float32 | 4,096,408 → 3,948,952 | 377,584 → 374,800 | 11.79 → 12.39 |
| 16³ | Float64 | 7,865,112 → 7,570,200 | 383,703 → 380,925 | 16.14 → 11.48 |
| 32³ | Float32 | 32,768,792 → 31,589,144 | 377,687 → 374,887 | 14.88 → 13.84 |

All four runs saved nine grid arrays. Device-to-device copies of one
grid component fell from 19 to 15 per profiled step. Individual host
transfers were at most 24 bytes. The median device bytes allocated per
step were unchanged at 1,064, 1,344, 3,024 and 8,400 in table order.
Other jobs ran concurrently. The timings include a slower 16³ Float32
run and do not establish a general speedup.

### Restart across CUDA versions

[The independent process check](cross.jl) ran at `9a30e0d0`. From
the package root run the driver as `cross.jl write DIR` in one CUDA
environment and `cross.jl read DIR` in a second process with the other
CUDA version. Repeat in reverse with a new directory. Use the Julia
options at the top of this file.

The [6.4.1 writer](cr186write641.txt) and [6.6.0 reader](cr186read641.txt)
passed 276 and 684 checks. The [6.6.0 writer](cr186write6.txt) and
[6.4.1 reader](cr186read6.txt) passed the same counts. Each direction
covers 72 restores into empty populations, with raw checkpoints and
archives at initialization, after a step, and with a pending magnetic
edit. The D1–3 NGP runs carry a transverse helical field and the CIC
runs have uniform parallel flow. Both precisions change the subdivision
count from the constructor default, and Float32 uses compensated positions.

An initial comparison of whole snapshots failed all 144 before and
after comparisons in the first direction. The only differences in the
printed records were the CUDA and cuFFT package version strings. Each
host snapshot reports the runtime that took it. The driver checks the
writer's tags against the writer modules and expects the reader's tags
on new snapshots. The full snapshots match exactly with those expected
values, including the next accepted step and all other metadata.
