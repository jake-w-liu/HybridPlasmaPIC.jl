# Public CUDA gather and deposit

The [device suite](../../../test/device/cuda_coupling.jl) uses ordinary
`FourierGrid` metadata with dense device arrays. The
[storage contract](../../../docs/PARTICLE_STORAGE_CONTRACTS.md#cuda-gather-and-deposition)
describes the admitted types, arithmetic, temporary storage and stream.
Measurements used Julia 1.13.5, one Julia thread, Windows and the
RTX PRO 4000 Blackwell with driver 596.36. The implementation was
applied to `b3bb5658`. Scalar indexing was disabled.

For each of D1–3, both precisions and all four shapes, the suite uses
0, 1, 255, 256, 257 and 513 particles. It includes the two neighbors
of a half-cell tie, negative positions, the seam and ±floatmax. The
reference reduces represented positions modulo the exact represented
period as rational numbers, rounds once to grid precision and sums
the analytic cardinal splines over periodic images. Signed marker
charges check total deposit and each component of adjoint work.
The vector and scalar gathers agree exactly on the shared component.
Late invalid data, aliasing, overflow and a changed caller stream
exercise refusal, publication and reuse.

An [initial run](ccj1test-excerpt.txt) found a boxed variable when
compiling the gather on the device. The deposit and the gather had
assigned the same local variable inside and outside a closure.
An empty host reference sum also lacked an identity. Both issues
were fixed. The [6.4.1 run](ccj2test.txt) passed 1,772 assertions
under bounds checking. The [6.6.0 run](ccj2test6.txt) included the
existing resident primitive controls and passed 3,909 assertions.

## Synchronized public operations

The [benchmark](../../cuda_coupling.jl) holds an eight-marker lattice
in every cell of a cubic box with unit spacing. It compares three
scalar gathers with one vector gather and also times the scalar PCS
scatter. Inputs are resident. Each operation includes storage and
alias checks, computation, status check, publication and device
synchronization. Each warms twice and then rotates through the three
positions over 15 timed trials. The CPU row and work checks are
outside the timed intervals.

| Precision | Markers | Three gathers, μs | Vector, μs | Deposit, μs | Host bytes, three / vector / deposit |
| --- | ---: | ---: | ---: | ---: | ---: |
| Float32 | 4,096 | 1,010.0 | 708.8 | 477.1 | 10,464 / 7,776 / 4,784 |
| Float32 | 262,144 | 5,487.2 | 4,942.7 | 1,825.9 | 10,464 / 7,776 / 4,784 |
| Float64 | 4,096 | 697.8 | 498.8 | 311.6 | 10,656 / 7,984 / 4,432 |
| Float64 | 262,144 | 5,648.5 | 4,920.9 | 1,858.0 | 10,656 / 7,840 / 4,432 |

These are [CUDA.jl 6.4.1 medians](ccj2copies.txt) under concurrent
machine load. For 262,144 Float32 markers the vector gather allocated
3,145,752 device bytes and the deposit allocated 393,240. For Float64
the corresponding values were 6,291,480 and 262,168 bytes. The vector
gather keeps the three output candidates and shares one status record.

The first [full profiler run](ccj2cost.txt) failed all twelve zero-upload
checks. Each trace contained one eight-byte upload. A subsequent empty
synchronization under that profiler showed the same eight-byte upload.
The second experiment records both the full profiler result and a
separate CUPTI capture restricted to copies. The copy-only capture
reported zero traffic for the empty control. It measured zero upload
bytes in every operation, one 24-byte status download per public call
and just the output bytes copied internally. The same traffic criteria
and the numerical controls passed all 60 checks.

Run from the checkout with the CUDA project active.

```sh
julia --startup-file=no --threads=1 --check-bounds=yes test/runtests.jl device/cuda_coupling
julia --startup-file=no --threads=1 test/runtests.jl device/cuda_coupling device/cuda_primitives
julia --startup-file=no --threads=1 benchmark/cuda_coupling.jl
```
