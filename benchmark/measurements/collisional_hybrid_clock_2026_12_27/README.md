# Serial collisional clocks and the alternating hybrid wave

## Fixed clocks

The field integrator adds each represented positive step to the
previous field time. Starting at zero with Float64 step 0.1, the sixth
addition yields 0.6. Multiplying the step by six gives
0.6000000000000001. On the [original run](before.txt) the checkpoint
writer refused the latter clock but the live step advanced its random
generator and ended at 0.7000000000000001. A correct seventh addition
gives 0.7. Both field and source clocks had been moved up by one
representable value. The [two-precision probe](witness-and-fields.txt) includes
the analogous Float32 run.

The serial live boundary now reuses the checkpoint reader's
`_fixed_step_replayed_time` before saving transaction state or consuming
random numbers. The [test](../../../test/integrators/collisional_hybrid.jl)
also moves both step counts together. After either rejected edit,
repairing only the damaged values recovers the entire saved state.
The variable schedule, collision law, RNG policy and schema stay the same.
With the clock check in place [284 focused assertions](suite.txt) passed.
The additional tests below bring the [final result](final-suite.txt) to
295 of 295, including restart and recovery after a late failure.

### RNG rollback

[This probe](rollback.jl) deliberately rebinds the private backup RNG
to the live object. Normal construction always makes separate copies.
The direct two-sided opening collides a pair in the first cell, then
fails on a relative speed outside Float64 range in the second cell.
With [the damaged backup](rollback-before.txt), the time returned to zero
and particle velocities were restored, but both Xoshiro and
MersenneTwister kept the draws from the first pair.

The storage check used by CGL now applies to every closure. It rejects
the shared RNG before the first draw, including when two distinct
MersenneTwister objects share a mutable cache. Read-only seed metadata
can still be shared. The [same probe](final-suite.txt) now shows unchanged
RNG state for both generators. The focused tests repair the damaged
backup and compare the next step to a separate uninterrupted run.

### Cost of checking each step

The [timing script](timing.jl) uses two periodic cells, one ion species,
CIC, unit guide field, unit logarithm and seed 42. The first comparison
used Xoshiro and isolated the clock guard. After warmup the script
restores the same input before each of eleven samples of 64
complete steps at 1/128. Each sample also times 4,096 separate calls
to the live boundary guard. The longer clock replaces the count and
time on the previous sample's closing state. It measures clock cost
without simulating the intervening physics. The machine was a shared
Intel Core Ultra 7 265K running Windows with Julia 1.13.5, one Julia
thread, one OpenBLAS thread, FFTW.jl 1.10.0 and MPI.jl 0.20.29.
The checkout was `67e8d79f` with unrelated working-tree changes.
[Earlier samples](before.txt) and [later samples](after.txt)
retain every timing and allocated byte count.

The first comparison used separate unpinned processes. The four-marker
step at count six rose from 11.43 to 17.27 µs, or 1.511 times the earlier
median, above the 1.5 screen. The three other ratios were 1.127, 1.323
and 0.747. To compare both programs on the same logical processor, the
[repeat](pin.jl) used processor zero and reversed the run order. The
[earlier code](pinned-before.txt) came from `6ff77d1d`. The [candidate](pinned-after.txt)
used the same frozen source with only the live clock guard. Each row
shows separate medians of the guard and the complete step.

| Markers | Starting count | Guard ns before → after | Step µs before → after | Step ratio |
| ---: | ---: | ---: | ---: | ---: |
| 4 | 6 | 477 → 557 | 11.27 → 10.92 | 0.969 |
| 4 | 2⁵⁰ | 410 → 819 | 10.55 → 11.08 | 1.051 |
| 1,024 | 6 | 365 → 375 | 154.70 → 199.98 | 1.293 |
| 1,024 | 2⁵⁰ | 442 → 776 | 155.18 → 154.12 | 0.993 |

Every complete step allocated 6,960 bytes in both comparisons. The
boundary guard allocated 480 bytes per call. The [clock routine](clock.jl)
itself allocated zero at the last advancing step for both precisions.
The largest process high-water mark in this clock-only comparison
was 691.1 MiB including compilation.

For the combined repair the pinned run used the
[baseline](results-before.txt) first. With the [initial rollback
guard](results-after.txt), two MersenneTwister ratios exceeded the
1.5 screen, reaching 1.532 and 1.508. The step also allocated 512
extra bytes. Iterating over two heterogeneous tuples cost 256 bytes
per call to the RNG pair validator, called twice each step.

Mapping over the same tuples lets Julia specialize each comparison.
The [buffer test](stream_buffers.jl) shares just one live buffer and
one backup buffer at a time, using each ordered combination of
recurrence state, Float64 cache and integer cache. All nine combinations
[were rejected](buffers-after.txt). The check on two independent
streams dropped from [256 bytes](buffers-before.txt) to zero and
from 790–826 ns to 658–677 ns per call. The [final run](optimized-after.txt)
again used 6,960 bytes per complete step for both generators.

| RNG | Markers | Starting count | Step µs before → final | Ratio |
| --- | ---: | ---: | ---: | ---: |
| Xoshiro | 4 | 6 | 12.37 → 11.46 | 0.927 |
| Xoshiro | 4 | 2⁵⁰ | 11.24 → 12.32 | 1.096 |
| Xoshiro | 1,024 | 6 | 158.06 → 161.13 | 1.019 |
| Xoshiro | 1,024 | 2⁵⁰ | 162.87 → 163.90 | 1.006 |
| MersenneTwister | 4 | 6 | 11.52 → 16.80 | 1.458 |
| MersenneTwister | 4 | 2⁵⁰ | 11.34 → 15.18 | 1.339 |
| MersenneTwister | 1,024 | 6 | 156.43 → 179.69 | 1.149 |
| MersenneTwister | 1,024 | 2⁵⁰ | 158.73 → 169.04 | 1.065 |

The largest high-water mark in these timings was 692.5 MiB. Other work on this
machine limits interpretation of the timing differences. The isolated
guard timings in these files cover the clock and receipts. The complete
step also includes RNG storage validation.

### Replay and rejection

The [clock check](clock.jl) compares literal additions to the replay
routine on 1,030 histories per precision. With a step of 1/8, Float32
allows exactly 2²⁴ positive additions and Float64 allows 2⁵³. The next
addition in either format rounds back to the same time. Both that
count and the largest signed machine integer must fail.

The [restart probe](replay.jl) writes a raw state and an archive at
step six and continues to step seven. A fresh process restores each
format, edits both live clocks by one representable value and requires
a rejection without advancing the RNG. Repairing this edit and retrying
reproduced both SHA-256 digests for each size. The digests cover the
particles, public fields, floor count, clocks, phase and RNG. Compare
the [writer](write.txt), the [clock-only reader](read.txt) and the
[final reader](read-final.txt).

## Separating the first kick from later rotations

[Case 48](../../../validation/48_collision_split_order/README.md)
retains the failed seeded comparison of the joined kick. The
[linear control](prime.jl) isolates two choices that differ between
the original joined method and the direct method. On the first step
the original method primes backward by forward Euler and then takes a
full Boris kick. On subsequent steps it maps backward by the previous
half interval and rotates across the two adjacent half intervals. The
direct method takes a forward half kick in both cases.

The control solves the linearized three-variable magnetic wave by a
matrix exponential. For each trial it uses the exact mean of both
scatterings, rotates about the electric drift by
`−2 atan(Ω Δt/2)`, and integrates the magnetic equation by four
Runge–Kutta substeps. It compares the eight complex magnetic samples
against the reference using the same relative norm as the case.
Each row has five step sizes from 1/2 to 1/32. Rounded errors below
are at mean step 1/4.

| First step | Later steps | 1/3 then 1/6 | 1/6 then 1/3 |
| --- | --- | ---: | ---: |
| Euler prime | Joined | 2.04156% | 1.25150% |
| Euler prime | Direct | 1.89152% | 1.08471% |
| Direct | Joined | 1.08380% | 1.01317% |
| Direct | Direct | 0.92660% | 0.84138% |

With the original long interval first, replacing only the prime
reduces the error by 0.95776 percentage points. Replacing only the
later rotations reduces it by 0.15004 points. The original method's
last two levels give order 2.001. The intermediate combinations and
reversed sequences are mathematical controls only. The production
policies and acceptance limit stay the same.

[Pairing the saved histories](paired.jl) over seeds 593–608 of the
[4- and 8-rank runs](../pencil_hybrid_order_2026_12_27/README.md)
gives a joined-minus-direct difference of 1.11126 ± 0.00735
percentage points. Each method's relative error uses the square root
of the average inner product of errors from distinct seeds, divided
by the reference norm. Dropping the same seed from both sets gives the
jackknife standard error. The linear prediction of 1.11496 points
lies 0.503 standard errors away. The largest absolute change between
the two layouts over these 256 complex numbers was 5.56 × 10⁻¹⁷.
The two layouts share seeds and are not independent replicates.
[All results](paired.txt) come from the existing histories and a
new scalar propagation. No new MPI or accelerator run enters this
comparison.

## Repeated collisions of unequal markers

[This control](moments.jl) uses 16,384 independent cells with one pair
in each. The masses are 4 and 1, charges 2 and 1, and marker weights
3 and 1. The initial velocities are a unit vector along x and zero.
The speed floor of 2 keeps the angular variance `V` constant.
For a collision with relative velocity `g`, the exact-mean scattering
law gives `E[Rg | g] = exp(-2V)g`. Define `A = 1 − exp(-2V)`, mass
fraction `f = 1/5` and acceptance probability `p = 1/3`.
The heavier marker updates with probability `p`. If both update,
the new relative velocity is `Rg`. Otherwise it is
`f g + (1 − f) Rg`, a convex combination. These cases keep the speed
floor active and give the following multipliers per collision.

| Quantity | Multiplier |
| --- | --- |
| Mean relative velocity | `1 − (p f + 1 − f) A` |
| Mean squared relative speed | `1 − 2(1 − p) f(1 − f) A` |

Summing the mean increments gives both expected axial velocities.
The weighted axial momentum and kinetic energy have zero mean change.
At events 1, 4, 16 and 32, the [record](moments.txt) reports these five
comparisons as deviations in sample standard errors. Over Float32,
Float64, seeds 20261227 and 20261228, Xoshiro and the pencil Philox
cell stream, the largest absolute deviation was 2.747 across 160
comparisons. The screen was five standard errors. The results at
different event counts share histories.

These runs exercised the host collision kernel and the pencil scheduler
in one process. They do not test communication or device code.
At `-O0`, median times over events 2–32 ranged from 3.47 to 4.89 ms
for one Xoshiro sweep with zero allocated bytes. The Philox sweeps
took 5.03–7.17 ms with 80 allocated bytes. The entry points differ.
Xoshiro uses the public driver while Philox uses the prepared kernel.

## Integrated checks of RNG consumers

At `7b3efdc9` the [local selection](q12cpu1.txt) passed all 5,512
checks for moments, collisional and ionizing integrators and slab pairs
and electromagnetic state. [GitHub group 1](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/52063811653/job/160982862609)
then found that the serial test reference for the distributed hybrid
model supplied its own stage RNG without a storage inventory. The
reference now exposes the queue and mutable key and unread words for
each stream. Its rollback copy isolates those words as well as the
queue. Additional checks deliberately share the queue and the nested
state and repeat two draws after rollback.

The first local trial put the new draw check before its method
definition. After reordering, [four local ranks](stage2mpi.txt)
passed 313, 313, 283 and 283 checks at `3bbfae65` with the revised
reference. The Julia 1.13.5 processes used Microsoft MPI 10.1, one
thread each, optimization level zero and the test selection
`mpi/pencil_collisional_hybrid.jl`. The production RNG checks
and comparison tolerances are unchanged.

## Reproduction

Start in this directory for the clock checks. Set `JULIA_PROJECT` to
a project containing the matching source. Run each timing command in its own
Julia 1.13.5 process. Use `before` with the parent project and
`after` with the candidate. The affinity control requires Windows
and access to logical processor zero. Set OpenBLAS to one thread.
The repeated collision control needs PencilArrays and PencilFFTs.

```text
julia --startup-file=no -t1 --heap-size-hint=800M --pkgimages=existing timing.jl before
julia --startup-file=no -t1 --heap-size-hint=800M --pkgimages=existing timing.jl after
julia --startup-file=no -t1 --heap-size-hint=800M --pkgimages=existing pin.jl after
julia --startup-file=no -t1 --heap-size-hint=800M --pkgimages=existing pin.jl before
julia --startup-file=no -t1 stream_buffers.jl
julia --startup-file=no -t1 -O0 rollback.jl
julia --startup-file=no -t1 -O0 moments.jl
julia --startup-file=no -t1 replay.jl write /path/to/new/directory
julia --startup-file=no -t1 replay.jl read /path/to/new/directory
```

Run the comparison from the checkout root to read the existing
histories. The field-control script also requires FFTW.jl.

```text
julia --startup-file=no -t1 benchmark/measurements/collisional_hybrid_clock_2026_12_27/paired.jl
julia --startup-file=no -t1 benchmark/hybrid_collision_order.jl
julia --startup-file=no -t1 -O0 test/runtests.jl integrators/collisional_hybrid
```
