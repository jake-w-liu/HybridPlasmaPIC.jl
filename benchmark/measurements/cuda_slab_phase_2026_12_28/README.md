# Source inventory on a single CUDA slab

A change of the initial maximum ID before the first birth can leave
all particle rows admissible. No product ID exists yet and the maximum
need not occur on this slab. The same problem applies to the initial
global counts. Agreement between ranks alone would accept a change
made on every rank.

## Local reproduction

We called the production local readiness check on the RTX PRO 4000
Blackwell, with device particles, fields, layout and work buffers and
scalar indexing disabled. The fixture owns the first eight cells of
a sixteen-cell grid. It has no MPI communicator or peer. With no
particles the original check accepted both edits at `e5353e08`.
The [two expected exceptions](slab118b641.txt) were missing on
[both versions](slab118b6.txt). The standalone script stopped after
that first combination. This reproduces an admission error. No
cross-device communication was involved.

The stepper now keeps an independent copy of its accepted immutable
source phase. Initialization and live operations check it before
using the phase. A completed step, repartition or verified restore
publishes both copies together. The check needs no additional
transfer, kernel or collective. The file layouts are unchanged.

## Rerun

The local change over `b7234019` passed all eight combinations of
CIC or TSC, finite pair supply or photoionization, and zero or one
initial pair. In each case we checked a valid opening, two separate
edits, reentry and preservation of particle IDs. The 40 assertions
are also included in the wider selection.

| CUDA.jl | Standalone local check | Slab and host selection | Two real ranks, one shared GPU |
| --- | --- | --- | --- |
| 6.4.1 | [40](slab119p641.txt) | [4,998](slab119v641.txt) | [20 per rank](slab119topo641.txt) |
| 6.6.0 | [40](slab119p6.txt) | [4,998](slab119v6.txt) | [20 per rank](slab119topo6.txt) |

The middle column combines physical device kernels with host tests.
The three-rank reader in that selection exercises host-side routing.
The last column requires the constructor to reject a duplicate
parent GPU and verifies that both callers retain their original
CUDA context and stream. Real multi-GPU transport, live rebalancing
and repartitioned device continuation still require separate GPUs.

## Reproduction

Use Julia 1.13.5 with one BLAS thread and the active project containing
the selected CUDA.jl, MPI.jl and developed package. Use the Julia binary
directly under Microsoft MPI.

```text
julia --startup-file=no --threads=1,0 --heap-size-hint=1G -O1 --check-bounds=yes test/runtests.jl device/cuda_slab device/cuda_host
mpiexec -n 2 julia --startup-file=no --threads=1,0 --heap-size-hint=1G -O1 --check-bounds=yes benchmark/cuda_mpi_topology.jl
```

For the standalone check, take the [physical source kernel test](../../../test/device/cuda_slab_source_kernels.jl)
from the fixed revision. Keep its imports, CUDA setup and definition
of `K`, then run from `function source_slab` through the end in the
same Julia process. The standalone logs also print the CUDA device,
Julia version and CUDA.jl package version.

The [multi-GPU campaign](../../cuda_mpi_electrostatic/run.jl)
additionally checks that all ranks reject either edit during step zero,
a positive step, a snapshot and a rebalance. Those collective tests
remain unrun on this workstation.
