# Removing axial offsets one plane at a time

The serial solver at `f3350347` computed bounds for all planes before
removing the curl-free offsets. That calculation allocated a vector
and one wide plane could prevent all other planes from qualifying.
The local test checks each plane against its first sample. With a
nonzero reference and variation at most √ε times its magnitude, the
samples have the same sign and differ by less than a factor of two.
Subtraction is exact. A failed test leaves the whole plane unchanged.
The first successful test copies the field to existing scratch space.

Run [stream.jl](stream.jl) and [exactness.jl](exactness.jl) with
Julia 1.13.5, `--startup-file=no --threads=1,0 -O1 --check-bounds=yes`,
one BLAS thread and the test environment. At 7 × 11 × 3 the sensor
uses a large field in the z direction with three axial levels. The
direct Fourier series gives the curl after adding a transverse unit
impulse. In each log the first timing of a pair is the bare library
curl. The second timing includes the solver's axial correction.
The table compares those second timings, using the best of five
100-call loops on a shared workstation.

| Warmed solver curl | [All plane bounds](wk297old.txt) | [Local check](wk297stream.txt) |
| --- | ---: | ---: |
| Float32 allocated bytes per call | 1,904 | 0 |
| Float64 allocated bytes per call | 2,080 | 0 |
| Float32, impulse, μs | 12.86 | 8.04 |
| Float64, impulse, μs | 13.22 | 7.87 |

With the local check, both precisions gave exactly zero curl in the
absence of the impulse. With the impulse, maximum error was 1.22e−7
in Float32 and 4.45e−16 in Float64 or smaller. The independent sweep
covered 120 mesh, shift and sign-distribution cases plus 240 plan and
dimension-order combinations. Both methods passed all 360 and kept
the original residual checks. The [rational subtraction checks](wk297exact.txt)
passed 162 assertions, including scratch isolation and range extremes.

The [serial run](wk297serial.txt) passed 1,357 assertions, including
the additional 7 × 11 × 3 shifted stream. The [75 FFTW cases](wk297plans.txt)
passed. The [1,440 wider controls](wk297scan.txt) retained the same
949 axial and 472 transverse completions and the same 19 linear
refusals as the [preceding solver](../../acceptance/README.md).
Numerical values changed in 16 rows. The curl timings do not measure
whole-step speed or distributed performance.
