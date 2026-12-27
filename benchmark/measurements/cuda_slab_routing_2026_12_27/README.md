# Arbitrary slab motion on one NVIDIA GPU

The Windows workstation had one NVIDIA RTX PRO 4000 Blackwell with 24,467 MiB
and driver 596.36. These runs used Julia 1.13.5, one Julia thread, one
OpenBLAS thread and MPI.jl 0.20.29. The device runs used `0544cd63` with the
[new tests](../../../test/device/cuda_slab_kernels.jl) and
[qualification scripts](../../cuda_mpi_electrostatic/). The final negative
runs used `caf61763`. The MPI/CUDA electrostatic implementation was unchanged.
The tested Git blob IDs are
`1af77faf2226f85ff142c43c6becfc923bb21f03` for the device tests and
`6c7841d7678ee51122807ab46a1434e1f83b9ecb` for the final MPI worker. The
final launcher has blob ID `5594600ed37a66ecbac2ecda4ccd198b0d2196a2`.

| CUDA.jl | Device tests | Two ranks sharing a GPU |
| --- | --- | --- |
| 6.4.1, runtime 13.4 | [256/256 passed](cuda-6.4.1.txt) | [Refused, exit 1](mpi-6.4.1.txt) |
| 6.6.0, runtime 13.5 | [256/256 passed](cuda-6.6.0.txt) | [Refused, exit 1](mpi-6.6.0.txt) |

The first 88 checks cover CIC and TSC slab transport primitives and the
Gauss prefix. The next 126 compare 64 device divisions against exact rational
products and remainders, including overflow of the ordinary product,
subnormal remainders and the winding limit. The final 42 check the opening
half kick under both shapes, signed winding and current impulse, owner masks
and all eight words of direct migrant records.
The particle positions include a two-period trip to the same slab and a
crossing that skips a neighbor. These kernels use device memory with scalar
indexing disabled. Timing includes compilation.

In the [first negative run](mpi-6.4.1-before.txt), the worker rejected the
duplicate parent and MS-MPI reported that a process had skipped finalization.
The worker now calls `MPI.Finalize()` in a `finally` block. Both subsequent
negative runs retained the rejection and exited without that cleanup error.
The initial launcher printed its MPI environment on failure. After changing
the launcher to check the process status directly, the final repeats on
[6.4.1](launcher-6.4.1.txt) and [6.6.0](launcher-6.6.0.txt) each returned
exit 1 with two lines identifying the failed launch and the worker log.
The saved logs replace the host name, home directory, checkout, output path
and GPU UUID with consistent labels. Line endings and trailing spaces are
normalized.

## Reproduction

Run in each CUDA environment with this checkout developed and MPI installed.
Use a fresh output path for each negative control.

```sh
julia --startup-file=no --threads=1 --heap-size-hint=850M --project=GPU_ENV test/device/cuda_slab_kernels.jl
julia --startup-file=no --threads=1 --heap-size-hint=850M --project=GPU_ENV benchmark/cuda_mpi_electrostatic/qualify.jl shared-gpu-control 2
```

The device logs include a version header and `Sys.maxrss()` after the tests.
The second command deliberately fails here because only one physical parent
is available. It stops before the first stepper is constructed. The
[multiple-device procedure](../../../docs/CUDA_MPI_ELECTROSTATIC.md#running-the-multi-gpu-checks)
still requires real device-to-device migration through the host-staged MPI
transport, live rebalance and fresh-process continuation.
