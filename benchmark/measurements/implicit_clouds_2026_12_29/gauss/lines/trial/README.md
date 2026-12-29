# Transverse trial projections in implicit EM

A neutral pulse can already satisfy all three divergence equations.
In [flat.jl](flat.jl) each component is constant along its derivative
lines. An electric or magnetic pulse is in vacuum. A current pulse
comes from paired markers with equal and opposite charges and a
quarter-cell offset along the velocity axis. Its tiny positive step
leaves all represented marker positions unchanged. The opening
iterate passes the fixed residual gate. With no longitudinal source,
a Helmholtz projection must return the original vector.

On [the earlier implementation](r518prior.txt) all eight electric
cases failed the endpoint gate. The pencils changed B and J in all
eight magnetic and current trials. After one substep the maximum
error was 5.02e−5 in Float32 and 7.19e−14 in Float64. The serial B
and J controls were already exact. [After the correction](r518after.txt)
all 24 cases advanced with zero Newton updates and zero component
error. The eight current cases also agreed exactly with raw J.
The [separate serial check](pulse.jl) includes charged markers
in every case. Those were already accepted [before](r517prior.txt)
and [remain exact](r517after.txt). The zero-iteration case still
passes the complete residual, work and endpoint acceptance gates.

## Distributed checks and operation order

Pencils check local derivative lines, then the seams shared along
split axes. The [two](r509r2.txt), [four](r509r4.txt) and
[eight](r509r8.txt) rank suites passed 4,528, 7,938 and 14,758
assertions respectively. They include a current that is constant
locally but jumps across ranks. Its correction has to recover the
global mean. The [serial package selection](r508suite.txt) passed
2,489 assertions and the [separate line controls](r508serial.txt)
passed 3,810.

Applying the identity shortcut unconditionally changed subsequent
rounding for old solves. The [first reader](order.txt) failed all
24 bitwise continuation checks on the twelve [earlier files](../substeps/r500legacy.txt).
The [corrected reader](r509legacy.txt) passed 36 checks on each
rank. A missing projection tag preserves the old order for solved
changes through another save. An already converged opening iterate
uses the identity at final publication. Fresh initialization selects
the new policy. The test edits a manifest with a valid checksum and
requires rejection of unknown policies and mismatched rank files.

The [wave and gyromotion rerun](r509science.txt) uses the
[common substep controls](../substeps/README.md). For the same
physical duration, the [cost rerun](r509cost.txt) checked equality
between three calls and one three-substep call. Discarding the first
two of eleven alternating pairs gives median maximum-rank times of
142.31 and 116.90 ms and allocations of 30,759,268 and 30,093,726
bytes respectively. Shared CPU load limits timing comparisons.

## Reproduction

Use the [line comparison settings](../README.md) with Julia 1.13.5,
one BLAS thread, one Julia compute thread and bounds checking.
Run pulse.jl directly and flat.jl on two local CPU ranks, first
with the implicit solver at `8e93ed5d`, then with this change and
argument `check`. Unrelated source changes were present in each
private checkout. The serial solver files are identical between
the first and corrected readers. Run [serial.jl](../serial.jl) with
`check`. Select `integrators/implicit_clock models/implicit_em`
without MPI and `mpi/pencil_implicit_empic` with the indicated ranks.
Use the [substep reproduction procedure](../substeps/README.md)
for the science, cost and two-generation comparison. The primary runs used one Windows CPU host.

The [four-rank Julia 1.13.6 repeat](r522r4.txt) used MPICH under
Ubuntu on the same machine. Native Windows testing of the general
checkpoint file required symbolic-link privileges that were unavailable.
An initial two-rank launch used the wrong topology for that file.
The Linux repeat ran the complete tests with four ranks and passed
768 general checkpoint checks, 1,309 explicit EM checks and 7,938
implicit EM checks. Set `JULIA_CPU_TARGET=haswell,-rdrnd` and use
`mpi/pencil_checkpoint mpi/pencil_empic mpi/pencil_implicit_empic`
with four ranks. No multi-node claim follows.
