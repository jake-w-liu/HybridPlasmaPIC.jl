# Storage for exact pencil deposition

The [driver](moments.jl) exercises deposition independently of the
field solver. It computes spline factors directly, assembles all four
moments as rational numbers and converts the combined result with
6,144 bits of working precision. Float32 and Float64, CIC, TSC and PCS,
both pencil orientations, nonzero backgrounds, remote cancellation,
empty senders and midpoint swaps passed 160 assertions per rank on
[two](mp201check2.txt) and [four](mp201check4.txt) ranks. Concurrent
MPI output can split a summary across lines.

## Cost per deposit

On two local MS-MPI ranks each process warms the same deposit twice
and then measures five calls. The table shows the median of the larger
rank allocation and the median of the longer rank duration. Each is
selected separately. These are Julia allocations, excluding setup
and retained solver state. Machine load varied.

| Case | Before bytes | After bytes | Before ms | After ms |
| --- | ---: | ---: | ---: | ---: |
| 65³ sparse | 59,700,397 | 19,546,589 | 49.01 | 11.99 |
| 33³ sparse | 7,986,685 | 2,655,549 | 5.41 | 1.52 |
| 33³ full | 20,830,680 | 13,718,272 | 97.73 | 69.53 |
| 33³ cancellation | 21,013,965 | 14,066,933 | 113.96 | 72.48 |
| 33³ positive only | 2,973,798 | 2,973,782 | 5.53 | 5.47 |

The sparse cases use two pairs on rank zero and none on rank one.
The number printed after “sparse” is the unused population argument.
Full and cancelling cases each use 8,192 pairs per rank. A weight of
2⁻¹⁷⁰ forces full replay in the sparse and full cases. The row labelled
“selective” in the logs does not establish that any one node was
ambiguous and is omitted above.

Compare [before](mp201old.txt) and [after](mp201new.txt).
The baseline used `d26b547e` and the candidate used `0a625c80` with
lazy local accumulators and a change to field normalization. The
deposition source matched across those two base revisions. The driver
does not call the field transforms.

## Reproduction

Use a Julia 1.13.5 project with this checkout, MPI, PencilArrays and
PencilFFTs. Set one BLAS thread per process. Run from this directory.

```text
mpiexec -n 2 julia --startup-file=no --project --threads=1,0 --heap-size-hint=1G -O1 --check-bounds=yes moments.jl check bench
mpiexec -n 4 julia --startup-file=no --project --threads=1,0 --heap-size-hint=1G -O1 --check-bounds=yes moments.jl check
```

Check and bench were separate invocations for the saved measurements.
