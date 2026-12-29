# Slab chart, charge and migration at two precisions

The original rank-owned solver required Float64 even for an empty
population. Its CUDA charge halo, both particle workspaces, MPI Gauss
prefixes, restart reader and source phase each fixed the precision.
The Float32 path uses typed particles and mesh arrays, the same checked
binary64 coordinate chart and a four-word physical packet. A rank
supplies a matching grid and particle type at construction.

## Checks and limits

The [host checks](../../../test/device/cuda_host_slab_precision.jl) cover
grid and source admission, rounded clock history and physical packet
round trips. A six-cell grid separates the rounded binary32 quotient
from the floor of the represented coordinate divided in binary64.
The [MPI readers](../../../test/device/support/cuda_slab_restart.jl) cover
two, three and five saved shards with three actual readers. They also
exercise collective refusal when a peer uses a different precision.

The [kernel study](../../../test/device/cuda_slab_physics.jl) advances a
signed collection for two intervals on a single physical GPU. It closes
the periodic halos with the boundary values of that grid. The
[reference](../../cuda_mpi_electrostatic/reference.jl) solves the field by
direct periodic convolution. For each component the limit is
`max(1, abs(reference))` times `4096eps(Float64)` or `64eps(Float32)`.
The absolute projected Gauss limits are `1024eps(Float64)` and
`64eps(Float32)`. The checks include initial charge and fields,
both kicks, positions and signed winding for direct motion. The
[source checks](../../../test/device/cuda_slab_source_kernels.jl)
independently address Philox draws by ordinal or full-width particle ID
and compute bath work from the stored velocity endpoints.

The [local resource probe](profile.jl) fixes 512 cells and 16,384 or
131,072 markers. Each cell receives the same number of particles at the
quarter and three-quarter points. Their weights and the CIC and TSC
coefficients are dyadic. Every checked cell must equal the exact uniform
charge density after the halo merge. A separate direct packet check
requires bitwise agreement including signed zero, all ID bits and all
tag bits. Timings are medians of 31 synchronized calls after a warm-up.
They include launch and status checks, with the result download and
validation outside each timed interval. Device byte counts are array
sizes. They exclude allocator reserve, compilation and solver workspaces.

The local probes do not qualify cross-device MPI, node scaling,
whole-step performance or changed-layout device continuation.
The [qualification worker](../../cuda_mpi_electrostatic/run.jl) requires
distinct physical parents and checks each current writer schema.

## Local results on Windows

At [6627032d](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/commit/6627032d845d790aa7dc8d6e699c93a4bd900bd8)
all [16 Float32 configurations](before.txt) rejected even a zero-length
population at the Float64 grid-length check. For a populated CIC slab,
the local readiness check accepted a replacement particle set sharing
the seven original device arrays. A later commit would rebind the
replacement and leave the original owner behind. The new tests require
the original object and verify that reentry succeeds after restoring it.

The device was an NVIDIA RTX PRO 4000 Blackwell. The selection includes
the host precision test and all three local slab kernel files. MPI.jl
was 0.20.29. Each three-reader run used Julia 1.13.6 on the host.
Those processes did not launch CUDA kernels.

| CUDA.jl | Julia for local selection | Local checks | Three host readers |
| --- | --- | ---: | ---: |
| 6.6.0 | 1.13.6 | [5,685](local66.txt) | [464 per rank](readers66.txt) |
| 6.4.1 | 1.13.5 | [5,685](local641.txt) | [464 per rank](readers641.txt) |

An overlapping [host selection](host.txt) passed 3,632 checks on
Julia 1.13.6 with CUDA.jl 6.6.0. An earlier development run exposed
an unbound packet-width name in the module-level count limit. That
limit now uses the larger seven-word stride. The [oracle controls](controls.jl)
passed 736 checks on Julia 1.13.5 with CUDA.jl 6.4.1. For the 32
writer schemas they reject field-sign inversion, a missing background,
a changed velocity and a truncated ID. They compare planned cuts against
an independent count at two, four and eight partitions.

The following maxima cover 12 observations per precision for each run
of the local selection. They include the initial state and two steps for
CIC and TSC with both motion policies.

| CUDA.jl | Precision | Maximum scaled error | Maximum projected Gauss error |
| --- | --- | ---: | ---: |
| 6.6.0 | Float64 | 2.776e-17 | 3.556e-17 |
| 6.6.0 | Float32 | 3.265e-7 | 1.502e-8 |
| 6.4.1 | Float64 | 2.082e-17 | 3.773e-17 |
| 6.4.1 | Float32 | 3.265e-7 | 1.612e-8 |

## Memory and timing

For 131,072 markers the position and weight arrays used 2,097,152
bytes in Float64 and 1,048,576 bytes in Float32. The direct device
packet buffers used 8,388,608 and 5,242,880 bytes respectively. The
physical portion after separating the destinations was 7,340,032
and 4,194,304 bytes. This gives 56 and 32 bytes per physical record.
The probe verifies the device buffer and computes payload sizes
without sending those records over MPI.

The local CUDA.jl 6.6.0 results below use Julia 1.13.6. The machine
was shared during these runs. The synchronized medians varied markedly
with background load and were higher for Float32 deposition in the
larger case. These samples do not establish a speedup or an isolated
regression. A later [paired device study](atomic/README.md) measures the
change to Float32 accumulation and checks both instruction paths against
exact sums. A quiet, replicated whole-step comparison remains open.

| 131,072 markers | CIC μs | TSC μs | Direct pack μs |
| --- | ---: | ---: | ---: |
| Parent Float64 | 74.3 | 109.4 | 63.8 |
| Candidate Float64 | 802.9 | 1,041.9 | 949.5 |
| Candidate Float32 | 2,390.4 | 3,879.2 | 996.1 |

## Julia 1.13.6 with CUDA.jl 6.4.1

The initial [6.4.1 run on Julia 1.13.6](compiler641.txt) failed during
device compilation with 304 passes, 332 failures and 230 errors. The
first error occurred in the existing Float64 CIC ownership kernel. A
fresh process reproduced the invalid LLVM IR using CUDA alone, before
loading HybridPlasmaPIC. Both precisions reported dynamic calls to
`round` and LLVM pointer access. The same probe failed with
`--compiled-modules=no`. These checks used GPUCompiler 2.10.1 and
LLVM.jl 9.13.3. The evidence file abbreviates stack traces and replaces
the local checkout and package depot paths with `AUDIT` and
`JULIA_DEPOT`.

```julia
import CUDA
CUDA.allowscalar(false)
function floor_kernel!(dest, x)
    @inbounds dest[1] = floor(x[1])
    return nothing
end
for T in (Float64, Float32)
    x = CUDA.CuArray(T[1.75])
    dest = similar(x)
    CUDA.@cuda fastmath=false threads=1 blocks=1 floor_kernel!(dest, x)
    @assert only(Array(dest)) === one(T)
end
```

On Julia 1.13.5 the same primitive passed with the same manifest
and the default optimization level. On Julia 1.13.6 a separate
`-O1 --check-bounds=yes` run failed for both types. The integration
repeats below exercise the same package versions on Julia 1.13.6.

## Integration repeats

With Julia 1.13.5 the [6.4.1](r606slab641.txt) and [6.6.0](r606slab6.txt)
runs each passed 5,685 local assertions and 736 additional reference
and layout checks. The two physical runs used the same RTX PRO 4000
Blackwell outside MPI with scalar indexing disabled. Both precisions
ran on the GPU. A separate launch of
[cuda_mpi_topology.jl](../../cuda_mpi_topology.jl) with two processes
using that same device passed 80 rank-local checks per release
([6.4.1](r610topo641.txt) and [6.6.0](r610topo6.txt)). These checks
require duplicate-device rejection, intact caller context, unchanged
input and a subsequent reduction. They cannot exercise a multi-GPU step.

The [bounds-enabled 1.13.6 rerun](r608bounds.txt) reproduced the
6.4.1 compiler failure with `--compiled-modules=existing -O1 --check-bounds=yes`.
The [cached rerun](r611cached641.txt) also failed. With the default
compiler options the isolated floor kernel passed for both types on
[6.4.1](r610floor641.txt) and [6.6.0](r610floor6.txt). The subsequent
[6.4.1 application run](r611gpu641.txt) and [6.6.0 application run](r611gpu6.txt)
on Julia 1.13.6 each passed 5,685 local assertions and 736 controls.
The paired projects used the same checkout as the Julia 1.13.5 integration
runs. The slab sources match `91abc9bb`. Both runs checked the active
package directory and that MPI remained uninitialized.

An [eight-process compiler study](compiler_matrix.txt) followed on Julia
1.13.6 and CUDA.jl 6.4.1. Separate launches crossed default and existing
compiled modules, optimization levels one and two and automatic and forced
bounds checking. In every launch both floor kernels passed before the
application loaded and both ownership kernels passed afterwards. This
includes the exact combination that had failed twice. The compiler flags
alone do not reproduce that failure. The state of the compilation cache
was not held constant across runs. The mechanism remains unresolved.

## Reproduction

Run from the checkout root outside MPI, with a project containing this
checkout, CUDA and MPI. Choose the corresponding Julia executable and
set `CUDA_PROJECT` to its environment directory. Set
`OPENBLAS_NUM_THREADS=1`. The Julia 1.13.5 device run additionally
used `-O1 --check-bounds=yes`. The logs combine the local selection
and resource probe in one process with scalar indexing disabled.

```sh
julia --project="$CUDA_PROJECT" --startup-file=no --threads=1,0 --heap-size-hint=1250M --compiled-modules=existing test/runtests.jl device/cuda_host_slab_precision device/cuda_slab
julia --project="$CUDA_PROJECT" --startup-file=no --threads=1,0 --heap-size-hint=1250M --compiled-modules=existing benchmark/measurements/cuda_slab_float32_2026_12_29/profile.jl
julia --project="$CUDA_PROJECT" --startup-file=no --threads=1,0 --heap-size-hint=1250M --compiled-modules=existing benchmark/measurements/cuda_slab_float32_2026_12_29/controls.jl
```

To repeat the Julia 1.13.6 integration selection, use the same commands
below with each CUDA project. The [combined driver](slabs.jl) and
[compiler probe](compiler.jl) are formatted copies of the scratch drivers.
For the eight-way study insert each set of additional options from
`compiler_matrix.txt` before the compiler script path.

```sh
d=benchmark/measurements/cuda_slab_float32_2026_12_29
julia --project="$CUDA_PROJECT" --startup-file=no --threads=1,0 --heap-size-hint=1550M "$d/slabs.jl"
julia --project="$CUDA_PROJECT" --startup-file=no --threads=1,0 --heap-size-hint=1350M "$d/compiler.jl"
```

The original probe used the same functions from `profile.jl` with
the loop restricted to Float64 and a project pointing to the parent.
For the readers, give each invocation an empty shared directory and
use the MPI launcher for that project.

```sh
mpiexec -n 3 julia --project="$CUDA_PROJECT" --startup-file=no --threads=1,0 --heap-size-hint=1250M --compiled-modules=existing -O0 test/device/support/cuda_slab_restart.jl EMPTY_SHARED_DIRECTORY
```
