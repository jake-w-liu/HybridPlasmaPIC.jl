# Source limits on earlier electrostatic steps

With capacity two, rate 32, interval 1/16 and a one-pair limit the
first step must fail. An otherwise identical writer allowed two
pairs per step, emptied the stock in step one and checkpointed after
step three. Replacing the saved limit by one leaves a legal final
batch of size zero. The [earlier reader](before.txt) accepted both
that history and the corresponding photoionization example with
hazard 1,024. Both violated their first-step limits. The [device
regression](../../../test/device/support/source_history.jl) now
requires refusal with the destination unchanged.

## Replaying the clock

The rate law gives the cumulative count
`min(capacity, floor(rate * time))` at the represented clock time.
Within one run of identical clock advances, the uncapped integer
increments differ by at most one. For exact advance in scaled time
δ and integer limit k, no excess is possible when δ ≤ k. Otherwise
every full increment is at least k. The sum exceeds k times the
number of full increments exactly when one of them exceeds k.
The last, possibly capped increment has a separate check.

For the optical stock the code assigns each expired depth to the
first represented clock reaching it. A sorted list of expiration
steps exceeds a limit k precisely when two entries k indices apart
are equal. In the distributed reader those steps are grouped by
validator before counting. Only potentially restrictive policies
need the exchange. The work scales with clock runs and depth
records, so a long wait between reactions needs no per-step loop.

[The arithmetic driver](clocks.jl) also constructs the entire clock
by direct addition and compares both tests against exact rational
calculations, including optical ties and adjacent floats. Both
[6.4.1](slab74clk641.txt) and [6.6.0](slab74clk6.txt) passed 28 host
checks and 1,500 additional comparisons. These are host checks of
the reader algorithm.

The [physical CUDA controls](after.txt) passed all 14 assertions on
the RTX PRO 4000 with Julia 1.13.5 and CUDA.jl 6.6.0. The separate
[three-rank host reader](mpi.txt) passed 186 assertions per rank. This
exercises the MPI ownership and remapping logic before GPU publication.
Physical multi-GPU, multi-node and Metal qualification remain open.

## Reproduction

From the repository root run in a project with HybridPlasmaPIC,
CUDA and MPI. Use one Julia thread and one BLAS thread. Start these
processes outside MPI. The third command launches three CPU readers.

```text
julia --startup-file=no -t1 benchmark/measurements/device_source_history_2026_12_28/clocks.jl
julia --startup-file=no -t1 test/runtests.jl device/cuda_electrostatic.jl
julia --startup-file=no -t1 test/device/cuda_host_repartition.jl
```

## Transfers with no active mass

A velocity bath cannot transfer momentum or energy if no active
population has a marker of positive weight. A population with positive
weight and zero collision rate is inactive. The MPI host reader now
requires at least one eligible marker across all ranks for a nonzero
transfer. A local pencil can legitimately have none.

The [three-reader recheck](slab74repartition.txt) passed 193 assertions
per rank using CUDA.jl 6.4.1, Julia 1.13.5 and Microsoft MPI. The
[independent run](mpi_final.txt) used CUDA.jl 6.6.0. Neither test
launches a distributed GPU step. The [whole-package JET run](slab74jetcheck.txt)
included the clock change and found no package reports and 84 in
Base and dependencies. The [single-device run](finalcheck.txt) covers
the new rate limits and both routing shapes.
