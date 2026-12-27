# Removing longitudinal Fourier seeds

## Four-cell test

For zero charge, an axis-aligned electric field (0,A,0,−A) sampled on
a unit period has no DC, Nyquist or transverse part. Its projection
must be zero. The same test applies to the magnetic divergence
constraint and to a current with equal opening and closing densities.
The [driver](projection.jl) uses A = 1.2734375 × 2²⁸ in Float32
and A = 1.296875 × 2⁵⁷ in Float64.

The [original calculation](spparent2.txt) gave a nonzero peak of 32
in all 36 component, dimension, precision and constraint combinations.
The maximum derivative was about 201.06. A public paired EMPIC
initialization also accepted that field in each precision. In an
oblique mode with a nonzero target, the original D3 Float32 calculation
returned zero for a component whose real part was 0.1061.

The [revised projection](sp2calc.txt) left zero in all 36 cases and
both public initializations. All four oblique modes matched the
rational reference rounded to the target precision. The [focused
tests](sp2test.txt) include 300 nearly longitudinal or exactly
longitudinal modes. They measure the error relative to the remaining
transverse field, including a zero bound when that field vanishes.
The [neighboring tests](sp2wide.txt) include raw and archive restore,
coupled midpoint work, field constraints and collection schedules.

## Arithmetic and scope

If only one wave number is nonzero, the longitudinal coefficient
is the source divided by the interval divisor and by that imaginary
wave number. The seed drops out. For oblique waves, the real and
imaginary parts are checked separately. When all active outputs in
one part are at most √ε times the initial maximum for that part, the
large longitudinal component is removed before projection. With p
an axis whose wave number has largest magnitude, replace a by

```text
u[d] = (k[p] a[d] − k[d] a[p]) / k[p].
```

The difference a − u is parallel to k. If t is the true transverse
part of a, then u = t − k t[p]/k[p], so ‖u‖₂ ≤ (1+√D) ‖t‖₂. A fused
multiply-add retains the residual of the rounded product in the
determinant. Small or overflowing products and cancellation with a
nonzero source in that part use the rational projection on the
original coefficients.

This applies to the ordinary serial and pencil projections. The
coupled error controller retains its existing arithmetic for exact
replay of prior interval decisions. The experiment concerns represented
Fourier coefficients. FFT roundoff before or after the modal solve
can still affect real-space residuals.

## Cost per 1,024 modes

The [cost driver](cost.jl) alternates the existing controller path and
the revised calculation for nine samples after warm-up. The two calls
use identical inputs. Times exclude Fourier transforms. The
[initial repair](sp1cost.txt) used a full rational projection whenever
a cancellation was detected. See [initial medians](sp1cost.csv),
[final observations](sp2cost.txt) and [final medians](sp2cost.csv).
The table lists median microseconds on the shared Windows workstation.

| Precision | Modes | Original | Rational repair | Final |
| --- | --- | ---: | ---: | ---: |
| Float32 | D3 longitudinal | 25.7 | 43,070.1 | 68.4 |
| Float64 | D3 longitudinal | 24.5 | 17,497.2 | 69.5 |
| Float32 | D3 mixed | 25.3 | 176.7 | 36.0 |
| Float64 | D3 mixed | 24.6 | 196.1 | 39.6 |

Original and final timings in the table are from the same run.
The full rational repair on 1,024 D3 longitudinal modes allocated
19,172,064 and 17,169,456 bytes respectively. The final comparison
recorded zero allocated bytes in all 14 cases. Exact fallback can
still allocate outside these inputs. The revised oblique calculation
costs more than the uncorrected one on these samples.

## Reproduction

Use Julia 1.13.5 with one Julia and one OpenBLAS thread. The original
solver uses `bc20c2fa`, with the standalone CUDA motion extension also
present. The revised measurements use the projection change over
`bc20c2fa` before the paired field checksum update. Tests use the
repository root and a project pointing to the matching solver.

```sh
d=benchmark/measurements/projection_2026_12_27
julia --startup-file=no -t1 -O0 --heap-size-hint=650M --project="$parent" "$d/projection.jl" --parent
julia --startup-file=no -t1 -O0 --heap-size-hint=800M --project="$revision" "$d/projection.jl"
julia --startup-file=no -t1 -O0 --heap-size-hint=800M --project="$revision" test/runtests.jl models/spectral_projection
julia --startup-file=no -t1 --heap-size-hint=900M --project="$revision" "$d/cost.jl"
julia --startup-file=no -t1 --heap-size-hint=900M --project="$revision" test/runtests.jl models/full_pic models/empic.jl models/empic_species models/implicit_em.jl models/paired_empic
```
