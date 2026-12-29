# Remainders for small Float32 drifts

The original [CPU sheet driver](../cpu_actual.jl) and its
[repeat with the new default](r391native.txt) passed 118/120
assertions. All 24 error triples were unchanged. With
`particle_coordinates=:compensated` on Float32 collections,
[the same 24 cases](r391sheets.txt) passed 120/120. Only the
Float32 drift policy changed. The two one-dimensional errors
that previously exceeded the 6 × 10⁻⁵ limit were as follows.

| Case | Native | Compensated |
| --- | ---: | ---: |
| CIC, single | 6.68705 × 10⁻⁵ | 3.82378 × 10⁻⁶ |
| TSC, pair | 6.22963 × 10⁻⁵ | 4.04966 × 10⁻⁶ |

Across one to three dimensions the largest Float32 position
and velocity errors were 4.263 × 10⁻⁶ and 1.201 × 10⁻⁶.
The largest Float64 error was below 1.386 × 10⁻¹³. The
[reduction](comparison.txt) checks the two unchanged limits.
The reference is a discrete particle calculation. The continuum
mesh orders and the earlier NVIDIA results stand separately.

## Restart and range

* [Model and integration tests](r391cpu.txt) passed 2,650
  checks, including an independent Fourier Green matrix.
  [JET](r391jet.txt) found no package errors.
* A [sample of 100,000 starts](r391random.txt) had zero point
  mismatches or invalid offsets against rational arithmetic for
  up to four flights within the range guard. The rounding check
  includes a low word that decides which way a midpoint rounds.
* [Longer streams](r391stress.txt) passed 42 checks including
  2,049 steps, edited counts, empty populations, raw and archive
  restarts and exact periodic displacements in D1–3.
* The [earlier writer](r391save.txt) produced four pairs of files
  from NGP, CIC, TSC and PCS. The [new reader](r391legacy.txt)
  passed 24 checks on those files. The [new writer](r391new.txt)
  matched the four native records and their next steps in 12 checks.
  The [old reader](r391old.txt) passed 32 checks on fresh native
  records and rejection of compensated schema 3.

## Memory and time

For 32,768 markers on a 16,384-cell line the collection grew from
2,426,617 to 3,999,793 bytes, about 48 extra bytes per marker for the
two banks. The [sequential sample](r391legacy.txt) after five initial
steps gave 5.208 and 4.628 ms per step. The first batches show much
higher allocation than the last. In the [alternating measurement](r391cost.txt),
each policy first took 120 steps. Then ten pairs of 20 steps, reversing
order at each pair, gave medians of 4.011 and 4.964 ms per step.
Median allocations per step were 254,396 and 264,784 bytes. Other
jobs shared the machine. Compensation trades storage and arithmetic
for more accurate displacements.

## Reproduction

Use Julia 1.13.5 on Windows, one Julia compute thread, no interactive
thread, one BLAS and FFTW thread, bounds checking and `-O1`. The
CPU candidate was `6f1ed9a2` plus the coordinate change. The pre-change
reader and writer used `9a964c1d`, whose code is identical to
`6f1ed9a2`. Use independent test projects with each source developed
into the matching project. The heap hint was 1,450 MB for the models,
sheets and alternating cost and 1,350 MB for stress and compatibility.

Run [sheets.jl](sheets.jl), [cost.jl](cost.jl), [probe.jl](probe.jl)
and [stress.jl](stress.jl) with the candidate. Pass an empty scratch
directory as the first argument to stress. In a second scratch
directory D run the following sequence in separate processes.

1. Earlier release, `legacy.jl D save`
2. Candidate, `legacy.jl D load`
3. Candidate, `bridge.jl D new`
4. Earlier release, `bridge.jl D old`

Use `test/runtests.jl models/electrostatic integrators/collisional_electrostatic integrators/ionizing_electrostatic`
for the model tests. Run `python -B compare.py` against the saved logs.
