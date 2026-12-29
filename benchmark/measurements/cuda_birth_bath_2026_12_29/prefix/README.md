# Live first-bath validation on the latest pairs

The two source orders have different closing velocities. In both
orders the pre-bath copy must exactly equal the issued velocity in
particle precision. For delayed exposure the final velocity must
also equal that value. For immediate exposure the final velocity
must equal its bath image. The growth kernel already visits these
rows and checks the IDs, weights, positions and signed source law.
It now checks both velocity copies even for delayed exposure.

## Independent control

The [three-node reference](reference.jl) uses the explicit periodic
Green matrix, unequal charge populations, cold and thermal baths
and a separate random stream calculation. Run [falsifier.jl](falsifier.jl)
on the parent code of this change, with `STRICT_TAIL` unset to
print the original behavior. The [6.4.1](frozen641.txt) and
[6.6.0](frozen6.txt) runs used the frozen implementation published
at `801f77c6`. Both accepted a change to the last pre-bath velocity
on a zero step, snapshot and ordinary step for delayed exposure,
in Float32 and Float64 for both pair supply and photoionization.
Saving refused it. The corresponding immediate cases refused all
three live operations. These are behavioral observations alongside
6,168 passing controls per run.

Run [verify.jl](verify.jl) with this change on top of `801f77c6`.
It enables the negative controls and includes the package tests
and [transfer driver](../cost.jl). Use Julia 1.13.5 with
`--startup-file=no --threads=1,0 --check-bounds=yes -O1 --heap-size-hint=1G`,
one BLAS thread and a project pinned to each CUDA release outside
MPI. The independent [private repeat](fixed6.txt) used 6.6.0.
The parent repeats on [6.4.1](r365live641.txt) and [6.6.0](r365live6.txt)
used the Windows RTX PRO 4000 Blackwell, driver 596.36, with other
CPU work active. Each passed 6,176 independent checks, 2,356
package checks and 272 transfer checks. An older cumulative work
total changed together with its carried value still passes the
zero-flow check. This test establishes the latest transition only.

## Cost

Run `python -B compare.py` to reproduce the [32 comparisons](comparison.txt)
with the same delayed controls as the [first study](../README.md).
Each growth profile downloaded 304 bytes and each fixed profile
256 bytes. None uploaded data. All 480 timed fixed steps allocated
zero device bytes. Two profiles exceeded 1.5 on both elapsed-time
screens. Delayed cold Float32 on CUDA.jl 6.6.0 took 2.203 ms for
384 markers and 2.133 ms for 24,576 markers, or 1.774 and 1.647
times their earlier medians. These measurements include competing
CPU work. They do not isolate validation cost.
