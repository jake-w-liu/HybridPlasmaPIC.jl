# Direction at a two-rank periodic boundary

The neighbor drift initially classified both departures as left-bound
when the left and right neighbor cells coincided. The endpoint was
correct, but a source with a left departure followed by a right departure
would send both in source order. At the receiver, arrivals from its
left must precede arrivals from its right. The signed drift distinguishes
the two exits even on two cells. Stayers keep their original order.

The schema 16 qualification worker also rounded a generated neutral
pair's coordinate twice. For a period of 1/8 and a half-period flight
it expected 0.006288423947203081. Exact rational reduction and the GPU
give 0.006288423947203067, 16 ulps lower. The worker now selects the
signed half-period offset before addition. The regression checks the
exact rational value and distinguishes the original result.

## Reproduction

In a project resolving this checkout and CUDA.jl, run each command
with one BLAS thread. The first two require a physical GPU. They test
the kernels in one process outside MPI. The third checks host replay.

```sh
d=benchmark/measurements/slab_routes_2026_12_28
julia --startup-file=no --threads=1 --project test/device/cuda_slab_kernels.jl
julia --startup-file=no --threads=1 --project "$d/route.jl"
julia --startup-file=no --threads=1 --project "$d/clocks.jl"
```

On Julia 1.13.5, with scalar GPU indexing disabled, the following checks
passed on an RTX PRO 4000 Blackwell. The measurements use `5fbbaf52`
plus this routing and worker change.

| CUDA.jl | Slab suite | Independent positions, masks and packed order | Host rate and optical replay |
| --- | ---: | ---: | ---: |
| 6.4.1 | [332](p77suite641.txt) | [30,980](p77route641.txt) | [9,147](p77clock641.txt) |
| 6.6.0 | [332](p77suite6.txt) | [30,980](p77route6.txt) | [9,147](p77clock6.txt) |

The direct packing test uses CIC and TSC, 127, 128, 129 and 513 particles,
signed zero, edge points and three length scales. It checks the IDs
extracted from each packet in receiver order. The host replay includes
18 million successive Float32 additions and the Float64 clock boundary
at 2⁵³ steps. Cross-rank transport, rollback and multi-GPU scaling still
require more devices.

These logs predate the single-rounding correction to neighbor drift.
The current route test reduces the exact rational endpoint by the
period before rounding. The recorded version rounded the sum first,
which can change the cell of a negative crossing at the seam.

[Corrected neighbor crossings](seams/README.md) include the reference
comparison and the new physical runs on both CUDA versions.
