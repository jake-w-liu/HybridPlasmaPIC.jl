# A weak transverse pulse on an unequal mesh

## Device traces

Each solve uses a three-by-three mesh, empty markers and zero
background charge. A single line of E₃ at ε(T)/ε(Float64)
intersects a much smaller signed pulse. The two orientations,
three locations, two signs, six divisors and six positive steps
give 432 cases per precision and clock policy. Both CUDA
installations ran on an RTX PRO 4000 Blackwell with driver
596.36 and Julia 1.13.6, one Julia and one BLAS thread, outside MPI.
The [setup](../setup.jl) checks the active checkout and disables
scalar indexing. All device solves precede the independent
high-precision comparisons.

The [trace](trace.jl) on the earlier solver at `930d6356` gave
the same classification on [CUDA.jl 6.4.1](r622trace641.txt)
and [6.6.0](r622trace6.txt). The counts below apply separately
to fixed and prescribed time steps.

| Precision | Accepted | Failed Maxwell check | Failed storage |
| --- | ---: | ---: | ---: |
| Float32 | 277 | 113 | 42 |
| Float64 | 316 | 116 | 0 |

All 84 storage failures across the two Float32 policies occurred
with the long axis second. The stopped values were 4.29691291e-39
in the endpoint E₃ for h = 1 or 8.59382577e-39 in the midpoint E₃
for h = 2. The [independent calculation](../../../../../../implicit_dc_2026_12_28/beams/reach/paired/storage.jl)
also finds a very small magnetic component. This component did
not trigger the original storage errors.

## Proposal and independent comparison

Using the opening curls only on failure left [four missing
impulses](r625pulse6.txt). In the [larger sweep](r628survey6.txt)
196 Float64 trials per clock policy failed the independent work
comparison. Using the opening curls first in all very long boxes
then lost [two single-iteration wave cases](r637branch6.txt).
The device now screens the first estimate for feedback and
rounding before deciding which trial to submit. A failed trial
counts against the iteration budget. No failed endpoint is
used to initialize the other proposal.

The [384-bit comparisons](direct.jl) solve the represented
three-point modes and independently difference the stored
endpoints, with absolute electric and magnetic error limits of
ε/4,096 and ε/8. The field energy difference uses the exact
stored floats, with a relative limit of 32ε(Float64) above
the normal floor. The first four work terms and all currents
must be zero. Replaying the historical inverse reproduces the
original refusal counts. With either one or two allowed trials,
all 1,728 cases per installation accepted on the first trial
and returned identical states for both budgets.

| Maximum over the pulses | Float32 | Float64 |
| --- | ---: | ---: |
| Error in the electric field divided by ε | 2.232e-5 | 1.330e-12 |
| Error in the magnetic field divided by ε | 0.08312 | 4.941e-9 |
| Maxwell residual divided by ε | 2.342e-4 | 1.330e-12 |
| Magnetic divergence divided by ε | 2.078e-14 | 1.199e-14 |

The bounds above round upward. The [branch checks](branches.jl)
also preserve the original solution and iteration count for a
steep wave. With a less extreme aspect ratio, a pulse that failed
with one trial still failed with that budget and passed with two.

| Checks | CUDA.jl 6.4.1 | CUDA.jl 6.6.0 |
| --- | --- | --- |
| Device tests including projection, restart and invalid residuals | [863](r659pulse641.txt) | [863](r659pulse6.txt) |
| Three-point sweep including historical controls | [1,728 cases](r655direct641.txt) | [1,728 cases](r655direct6.txt) |
| Competing waves and trial counts | [68](r655branches641.txt) | [68](r655branches6.txt) |
| Implicit and spectral device files | [6,829](r660suite641.txt) | [6,829](r660suite6.txt) |
| Earlier writers | [16](r635write641.txt) | [16](r635write6.txt) |
| Historical restore and continuation | [240](r655archives641.txt) | [240](r655archives6.txt) |

The earlier 6.6.0 [device](r643pulse6.txt), [wave](r643branches6.txt)
and [sweep](r643direct6.txt) checks preceded the addition of the
24 invalid status controls. The broader implicit and spectral
files then passed [6,660 checks](r644suite641.txt) on
[each release](r644suite6.txt). The r646 logs cover the first
718 device checks and comparisons before the single-pair
correction. The r655 logs repeat those checks after correction.

## Restart

The [archive test](archives.jl) used the writer at `930d6356`
for schemas 3 through 6. It loads both raw and archive records,
compares the restored state and re-saved record, then takes a
new step. The new interval records schema 7 and the line curl
policy. Reloading either new file and stepping again must match
the uninterrupted run. Changing the solver tag, the schema or
the last residual must leave the destination intact on refusal.

## Isolated pulses with one conjugate pair

A separate [large isolated pulse](rounding/fields.jl) tests
the Fourier transform error outside the bounds on the arithmetic
of the represented residuals. On [6.4.1](rounding/r652original641.txt)
and [6.6.0](rounding/r652original6.txt), 101 of 180 Float64
cases per budget exceeded the direct Maxwell or divergence
limits despite passing the transform-based checks. With E₃
equal to 256 at a single node the reported Faraday residual was
zero. The 384-bit direct value was 4.419e-14, above 64ε.
For this vacuum regime the device now evaluates the derivative
of each line of three points directly as k times the difference
of its neighbors divided by √3. The estimate and a separate
endpoint check both use the represented wave number. The
latter encloses the irrational weight by rounding its binary64
tail outward. An exact rational square comparison checks the
two endpoints of that enclosure.

The [6.4.1](rounding/r659round641.txt) and [6.6.0](rounding/r659round6.txt)
runs each passed 1,114 checks. For each budget they accepted
96 cases and rejected 84. No accepted state violated the
independent bounds. In each refusal the nearest possible Float64
magnetic field with the electric field held fixed already missed
the tolerance. This is a conditional limit on representability.
For the pulse of 256 the independent residual fell to 1.266e-14
or less and the leakage on the empty line vanished.

An [initial 3D test](r657pulse641.txt) failed 11 assertions.
It treated an isolated E₃ sample on one z plane as transverse.
That input has nonzero divergence and undergoes projection at
initialization. The revised test retains that case, checks all
three curls of the projected opening and separately tests E₃
constant in z, which must survive initialization unchanged.

The independent follow-up found further failures with different
length ratios, neutral tracers and transverse magnetic seeds.
The [three-point checks](rounding/constraints/README.md) cover
the first two, and the [projection study](projection/README.md)
checks the magnetic seeds.

## Reproduction

Set `STUDY` to this directory and `FILES` to an empty directory
per CUDA version. Use `JULIA_NUM_THREADS=1` and
`OPENBLAS_NUM_THREADS=1`. Run the first two commands at the
earlier revision, with a project bound to it. Switch to the
current revision and the corresponding project for the rest.
The historical comparisons and host calculations are test code.
The original large-pulse run used the transform-based proposal
before the three-point change, with the argument `original`.

```sh
julia --startup-file=no --threads=1,0 --heap-size-hint=1550M --project="$OLD" "$STUDY/trace.jl"
julia --startup-file=no --threads=1,0 --heap-size-hint=1550M --project="$OLD" "$STUDY/archives.jl" old "$FILES"
julia --startup-file=no --threads=1,0 --heap-size-hint=1550M --project="$PROJECT" "$STUDY/archives.jl" read "$FILES"
julia --startup-file=no --threads=1,0 --heap-size-hint=1550M --project="$PROJECT" "$STUDY/direct.jl"
julia --startup-file=no --threads=1,0 --heap-size-hint=1550M --project="$PROJECT" "$STUDY/branches.jl"
julia --startup-file=no --threads=1,0 --heap-size-hint=1550M --project="$PROJECT" "$STUDY/rounding/fields.jl" revised
julia --startup-file=no --threads=1,0 --heap-size-hint=1550M --project="$PROJECT" test/runtests.jl device/cuda_implicit_em_curls
julia --startup-file=no --threads=1,0 --heap-size-hint=1550M --project="$PROJECT" test/runtests.jl device/cuda_implicit_em device/cuda_spectral_maxwell
```
