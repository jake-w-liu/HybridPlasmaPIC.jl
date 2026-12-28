# Periodic phase in the synchronous implicit Maxwell solver

The [orbit option](../../../docs/IMPLICIT_EM.md#retaining-phase-across-periodic-turns)
wraps each represented flight before rounding its endpoint. These CPU
checks use Julia 1.13.5 on Windows, one Julia thread, one BLAS thread,
FFTW.jl 1.10.0 and an Arrow Lake processor. The control uses the native
lift policy. The timing samples are from a shared machine.

## Trajectory, current and self-consistent wave

The [serial tests](../../../test/models/implicit_em.jl) compare half
and full positions with rational arithmetic. The examples include both
directions, halfway rounding, a rounded upper seam and an unwrapped
product beyond the floating-point range.

The [current check](../../../test/support/implicit_em.jl) uses a cube
of n³ cells with unit spacing, x planes 0 and 1 and initial y = 77/256.
Each plane carries a pair with q = ±1, vx = 16nq, and vy = σn with
σ = +1 and −1 on the two planes. The interval is h = 2ᵏ + 9/8,
with k = 16 in Float32 and 46 in Float64. Both x coordinates return
to their original values at both times. The y shifts modulo n are
σ9n/16 at the midpoint and σn/8 at the endpoint. Thus the raw x current
is the CIC cloud at the midpoint times 32n times the marker weight.
The other two raw components vanish. The small weight holds the opening
guess within tolerance to isolate drift and deposition. This case also
appears in the [pencil tests](../../../test/mpi/pencil_implicit_empic.jl).

A separate moving cold plasma requires a nonlinear solve. Place opposite
unit charges at the same fractional offset in each of five unit cells,
with unit number density per sign. Both populations start with vx = 1
and zero transverse velocity. Set Ey = h, B = 0, mass = h² and
h = 5 × 65,536. The uniform current cancels along x. For the transverse
oscillation, ω²h² = 2 and the midpoint phase is 2 atan(ωh/2). Thus the
final Ey/h = 1/3, vy = 2q/3 and the midpoint Jy = 2/3. The kinetic
gain, field loss and all three electric work sums equal 20h²/9 in
exact arithmetic. The serial test checks the phase, fields, velocity,
current and signed work. The time step is large enough to erase the
16ε starting offset in the native lift.

## Distributed continuation

[Local Microsoft MPI](pencils.txt) passed 532 and 404 assertions on
two ranks and 492, 408, 376 and 396 on four ranks. Each process ran
`test/mpi/pencil_implicit_empic.jl` with Julia 1.13.5 at `-O0`,
one Julia thread and one OpenBLAS thread. The checkout used
`fa78ac16` and this change. Both precisions check the deposited
midpoint, route an endpoint to another rank, refuse a mismatched
policy, restore onto the other process grid and advance again.
The [serial test](../../../test/models/implicit_em.jl) passed 580
checks with bounds checks enabled.

## Cost and limits

Run `julia --startup-file=no --threads=1 -O2 --project=. benchmark/implicit_em_turns.jl`
from the checkout in a project containing the package and its dependencies.
The [driver](../../implicit_em_turns.jl) checks both coordinates against
independent rational remainders before timing. For each of nine trials it
fills a preallocated array. Each entry has one starting coordinate, one
velocity, a step and a period. The table gives the median per pair of
output positions, with the same inputs evaluated separately by the
solver's rational fallback.

| Inputs | Precision | Entries | Reduced ns | Reduced bytes | Rational ns |
| --- | --- | ---: | ---: | ---: | ---: |
| Interior | Float32 | 2,048 | 2.54 | 0 | 4,836 |
| Interior | Float64 | 2,048 | 6.88 | 0 | 3,556 |
| Long signed flights | Float32 | 2,048 | 40.38 | 0 | 3,763 |
| Long signed flights | Float64 | 2,048 | 41.41 | 0 | 4,746 |
| Wide exponent range | Float32 | 256 | 4,156 | 3,685 | 4,049 |
| Wide exponent range | Float64 | 256 | 6,330 | 6,455 | 6,082 |

The interior inputs stay in the unit interval. The long flights use
h = 65,536.125 and L = 1.1. The wide cases start at the smallest
positive subnormal and deliberately exercise the rational fallback.

For a complete step, repeat the moving plasma with four identical
pairs per cell and weight 1/4. The quarter-cell offset survives both
policies, so this compares equal physical errors. After one warmup
per policy, the [nine pairs](cost.txt) alternated execution order.
The measurements cover the call to `step!` including its report.
Every pair matched in electric, velocity and work error and required
two Newton updates and ten residual evaluations.

| Precision | Native median ms (range) | Reduced median ms (range) | Median bytes per step for either policy |
| --- | ---: | ---: | ---: |
| Float32 | 1.073 (0.992–1.139) | 1.042 (0.951–1.154) | 651,052 |
| Float64 | 1.077 (1.009–1.387) | 1.090 (0.962–1.156) | 693,960 |

The timing ranges overlap. At **16 identical pairs per cell** and
weight 1/16, both policies in both precisions exhausted the line search
after two Newton updates. The driver reports these four failures
separately. The phase calculation alone provides no guarantee of
nonlinear convergence or time resolution.

The [component forcing study](forcing.md) reproduces those failures
and resolves them with an optional tighter inner tolerance. The
original solver policy and these measurements remain available.

## Replay in fresh processes

The [writer and reader](history.jl) use the one-pair cold plasma with
an optional fixed neutral marker. The default writer used the Maxwell
source from `642a5dac`. The candidate read its files and also wrote
the two new schemas. For both precisions, the [16 comparisons](history.txt)
matched the stored values after restore and after one further step.
Each comparison includes the fields, particles, metadata, clock and
complete signed work report. Serial raw and archive files are separate.

To reproduce, use the candidate checkout as the working directory.
Set `old` and `candidate` to the Julia project directories for the
two versions. Run the following in Julia.

```julia
driver = abspath("benchmark/measurements/implicit_em_turns_2026_12_27/history.jl")
mktempdir() do dir
    for (policy, writer) in (("default", old), ("reduced", candidate))
        for (action, project) in (("write", writer), ("replay", candidate))
            run(`$(Base.julia_cmd()) --startup-file=no --threads=1 -O0 --check-bounds=yes --project=$project $driver $action $policy $dir`)
        end
    end
end
```
