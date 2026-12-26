# Growth of exact quasineutral drag histories

The [probe](../../quasineutral_inertial_history.jl) evolves eight
markers on a four-node periodic line. Each of two ion populations has
different marker locations, velocities, charge, mass and nonuniform
weights. The Float64 solver uses TSC, electron mass 1/4, an oblique
field, adiabatic energy and `dt = 1/256`. Only the collision rates vary.
There is no conduction. Scalar rates are `(1/4, 1/2)`. Tensor rates
use these parallel coefficients and `(3/4, 1/8)` perpendicular to the
local stage field.

## Checkpoint growth at fixed grid and particle count

The [writer](writer.txt) checks positivity of internal energy,
time and step count, relative total energy change and absolute
momentum drift within 10⁻¹², and the exact Joule and signed tensor
work identities. All 60 checks passed. The largest measured relative
energy change was 1.24 × 10⁻¹⁵. The largest absolute momentum drift was
3.34 × 10⁻¹⁶. The separate resource screen requires a ratio no greater
than 1.5 between the 64-step and 16-step raw checkpoint sizes.

| Drag | 16 steps (bytes) | 32 steps (bytes) | 64 steps (bytes) | Ratio | Screen |
| --- | ---: | ---: | ---: | ---: | --- |
| None | 2,566 | 2,587 | 2,569 | 1.001 | Pass |
| Scalar | 39,846 | 74,289 | 143,429 | 3.600 | Fail |
| Tensor | 172,347 | 330,817 | 643,092 | 3.731 | Fail |

Archive sizes tracked the same growth, with 541 bytes of metadata.
In the tensor case, 16 steps after warmup took 0.331 s and allocated
97.38 MB. The next 16 took 0.368 s and 99.92 MB. The final 32 took
0.781 s and 237.45 MB. Saving a raw checkpoint allocated 6.96 MB
at step 16 and 16.92 MB at step 64. The detached synchronized state
allocated 149,094 and 495,319 bytes respectively. These are single
observations on a shared machine. Writer peak resident memory including
compilation was 765,657,088 bytes.

## Source of growth and a lossless storage experiment

The [friction calculation](../../../src/electrons/quasineutral_inertia.jl)
forms exact population velocities by dividing the current by the nodal
density. Tensor projection adds division by the stage field strength
squared. These divisors vary as the plasma evolves. The
[time advance](../../../src/models/quasineutral_inertial_hybrid.jl)
adds every RK4 Joule receipt to the previous cumulative value. Tensor
drag also sums signed electron work, ion work and the ion impulse.

| Tensor drag | Latest Joule denominator (bits) | Cumulative Joule denominator (bits) | Cumulative electron work denominator (bits) |
| ---: | ---: | ---: | ---: |
| 16 steps | 8,823 | 128,824 | 79,322 |
| 32 steps | 8,805 | 258,588 | 159,087 |
| 64 steps | 8,785 | 514,342 | 316,337 |

Scalar drag alone grew from 103,343 to 411,720 denominator bits for
cumulative Joule heating. The corresponding latest receipt used
7,137 bits at both endpoints. Friction-free records carry no
accumulated drag history.

For an isolated storage test, put the three cumulative works over
one least common denominator and the three impulse components over a
second. Convert every numerator back to its reduced fraction and
require equality for all six quantities. This retains both signed
works and their independent balance check. Julia serialization of
the 64-step tuple fell from 628,681 to 487,109 bytes, a 22.5% reduction.
The packed 16-step tuple used 122,218 bytes, so even this representation
grew by 3.99×. A single reduced Joule fraction already has a growing
denominator. Sharing divisors saves storage here and leaves the
long-history resource problem open. Production arithmetic, records
and replay checks remain unchanged.

## Reproduction

Use a new directory for `PATH` in the writer and the same directory
in a fresh Julia process for the [reader](reader.txt). The reader
compares all checkpoint fields after raw and archive restore at step 32,
advances each destination 32 steps, then compares all fields against
the uninterrupted step-64 record. All 12 comparisons passed. The
reader timings include compilation. Archive metadata uses a seed of
zero. Marker loading and evolution are deterministic.

```sh
export OPENBLAS_NUM_THREADS=1
julia --startup-file=no --threads=1 --gcthreads=1 --project=. benchmark/quasineutral_inertial_history.jl write PATH
julia --startup-file=no --threads=1 --gcthreads=1 --project=. benchmark/quasineutral_inertial_history.jl read PATH
```

The measurements used Julia 1.13.5 with default optimization on
Windows, one Julia and one BLAS thread, on an Intel Core Ultra 7 265K.
The checkout was developed in a separate environment with FFTW 1.10.0,
MPI 0.20.29 and SpectralOperators 0.1.10. The solver, friction and
checkpoint sources match `4b705d2f`. The writer warmed each mode
with two steps before measuring the three blocks. Larger populations,
other splines, conduction and extended trajectories remain unmeasured
by this probe.
