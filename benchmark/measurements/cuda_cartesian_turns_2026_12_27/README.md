# Periodic drift and stratified relativistic sheets on CUDA

A neutral marker at x = 3/8 with v = ±3/4 and dt = 2⁵⁴ crosses an
integer number of unit periods. The [original CUDA run](proof641.txt)
returned zero for both signs in classical and proper motion at both
precisions. A uniform field-aligned Float32 CGL stream also failed its
[density check](baseline641.txt). The [repaired run](candidate641.txt)
retained the original positions in all these cases.

## Drift rule

In each periodic CUDA electrostatic or hybrid drift the device compares the
magnitude of the rounded displacement with the period of that axis.
Shorter moves keep the original multiply and add. At and above one
period, the device reduces the displacement before adding the opening
coordinate. A fused multiply-add recovers the residual of the rounded
product where that residual is representable. The two parts are reduced
separately with signed remainder. This matters when the rounded product
looks like a whole number of periods and its residual contains a fraction
of a period. The compensated Float32 path already forms the exact product
in Float64 and uses its saved displacement as the low part.

Shift each remainder and the opening coordinate to within half a period
of zero. Subtracting the period from a magnitude in that upper half is
exact in binary arithmetic. This bounds the sum of any two centered
values by one period. Carry both addition errors through the second sum
before the usual half-open wrap. In a hybrid step apply this operation
separately at the midpoint and endpoint. The method still requires a
representable native displacement and the original range checks. It
does not establish accurate force sampling across an unresolved orbit.

A [seam control](tiny_pre.txt) exposed a second problem during testing.
For L = 2⁻¹⁰⁰⁰, the preceding Float64 value is normal but the gap to L
is subnormal. Restore a negative centered result to the periodic box
before checking its range. Both classical and proper motion then
preserve that preceding value over complete turns in either direction.

The [regression suite](../../../test/device/cuda_periodic_drift.jl)
compares with rational arithmetic on the original factors. It exercises
short moves, both signs, complete and fractional periods, a residual of
half a period in a large product, classical and proper electrostatics,
the two hybrid storage paths, raw and archive restart and rejection of an
inconsistent closing position. The [device arithmetic sweep](arithmetic.jl)
also checks 12,000 random rows in each precision, with signed velocities
and powers of two applied to the duration. On [6.4.1](final641.txt) and
[6.6.0](final6.txt) the 22,839 long displacements had maximum circular errors of 0.711
and 0.735 times the spacing at the box length for Float32 and Float64.
The 1,161 short displacements preserved the separate native operations.
This is a sample of roundoff, with no general correct-rounding claim.

No checkpoint schema or public option changed. The baseline writer
saved 24 ordinary Cartesian proper-velocity histories in raw and archive
forms. Both [6.4.1](final641.txt) and [6.6.0](final6.txt) restored
all 48 files and reproduced the original state and next step. A historical proper-velocity record containing an
incorrect long-flight endpoint can now fail the existing replay check.
The reader always validates the saved position against the current rule.

## The original fourteen misses

The [one-marker study](../cuda_cartesian_proper_2026_12_27/README.md)
keeps its original result of 178 passes and 14 failures per runtime.
Every failure was on the 8 → 16 pair. These are the original orders
from [6.4.1](../cuda_cartesian_proper_2026_12_27/relx3wave641.txt)
and [6.6.0](../cuda_cartesian_proper_2026_12_27/relx3wave6.txt).
The dashes denote quantities that passed in that row.

| Dimension and stream | Precision | Position | Velocity | Proper velocity |
| --- | --- | ---: | ---: | ---: |
| D1 parallel | Float32 | 1.6925 | – | – |
| D1 parallel | Float64 | 1.6932 | – | – |
| D3 parallel | Float32 | 1.5932 | 1.5991 | 1.5984 |
| D3 parallel | Float64 | 1.5936 | 1.5991 | 1.5984 |
| D3 transverse | Float32 | 1.6815 | 1.6940 | 1.6933 |
| D3 transverse | Float64 | 1.6817 | 1.6941 | 1.6934 |

A [6.6.0 rerun](compatibility6.txt) with the initial repair also failed
those same fourteen checks. All 144 printed measurement rows matched
the original 6.6.0 output. The long-flight branch cannot affect these
waves. Each advance travels
less than 1/128 of a length unit on a box of side eight. The independent
discrete plane calculation reproduces the misses. The original 16 → 32
and 32 → 64 pairs passed. These observations limit conclusions about
coarse resolution and loading.

## Two strata per active axis

The [separate study](stratified.jl) uses the same box, diagonal mode,
stream orientations, amplitude 1/16, c = 1, TSC, 128 Verlet intervals,
8 → 16 → 32 meshes, maximum errors and strict order interval (1.7, 2.2).
Each axis has offsets 1/4 and 3/4. Each cell has 2ᴰ particles of weight
(8/m)ᴰ/2ᴰ. Only the loading changes. In the plane reference there are
m phases for each of the 2ᴰ offsets. Deposit the tensor-product TSC
weights divided by 2ᴰ and gather with the transpose of the unscaled
weights. For the continuum comparison the original sheet equations are
sampled at every initial phase. Doubling the phase quadrature and the
RK4 step count must change the reference by less than 10⁻¹².

Both [6.4.1](final641.txt) and [6.6.0](final6.txt) passed all 114
stratified checks. The 72 orders per runtime ranged from 1.7346 to
2.0274. The largest normalized differences from the discrete calculation
were below 1.75 × 10⁻⁵ in Float32 and 1.53 × 10⁻¹³ in Float64, within
the original 6 × 10⁻⁵ and 10⁻⁹ limits. This loading study leaves the
single-marker verdict unchanged.

## Cost and compatibility

[Baseline](baseline641.txt) and [final candidate](final641.txt) used the
[existing coupled driver](../cuda_cartesian_proper_2026_12_27/coupled.jl)
on CUDA.jl 6.4.1. Times in microseconds are synchronized whole-step
medians of 21 samples after three warmups per model.

| Grid | Precision | Motion | Before | After | Change in host bytes |
| --- | --- | --- | ---: | ---: | ---: |
| 64² | Float32 | Classical | 696.9 | 694.9 | −16 |
| 64² | Float32 | Proper | 827.0 | 884.1 | −16 |
| 16³ | Float32 | Classical | 783.5 | 897.0 | +48 |
| 16³ | Float32 | Proper | 1007.2 | 1141.6 | +400 |
| 64² | Float64 | Classical | 708.7 | 759.4 | −16 |
| 64² | Float64 | Proper | 881.3 | 919.8 | −16 |
| 16³ | Float64 | Classical | 1075.5 | 917.6 | +160 |
| 16³ | Float64 | Proper | 1250.5 | 1111.2 | 0 |

All eight rows retained the same number of device bytes allocated, bin
storage, projected Gauss error and transfer trace, with one eight-byte
upload and four downloads totaling 76 or 80 bytes. Five medians rose
and three fell on the shared GPU. The range was −15% to +14%.
These runs used ordinary short drifts.
They do not isolate the cost of remainder evaluation in the long branch.

The [6.4.1](focused641.txt) and [6.6.0](focused6.txt) focused suites
passed 9,732 checks each before the final seam correction. After that
change both runtimes passed 135 targeted regression checks including
the two new seam cases, six arithmetic checks, 96 restore checks and the
114 stratified checks. [Source hashes](source-hashes.txt) identify the
six device files before and after the repair. The complete focused suite
then passed 9,734 assertions on [6.4.1](phase1dev641.txt) and
[6.6.0](phase1dev6.txt).

## Reproduction

Runs used Windows, Julia 1.13.5, one Julia and one OpenBLAS thread,
an NVIDIA RTX PRO 4000 Blackwell, scalar indexing disabled and no MPI
launcher. From the repository root with the desired CUDA project active,
run each command in a fresh process.

```text
julia --startup-file=no -t1 test/runtests.jl device/cuda_electrostatic device/cuda_periodic_drift.jl device/cuda_cartesian_cgl.jl device/cuda_hybrid device/cuda_models.jl
julia --startup-file=no -t1 benchmark/measurements/cuda_cartesian_turns_2026_12_27/arithmetic.jl
julia --startup-file=no -t1 benchmark/measurements/cuda_cartesian_turns_2026_12_27/stratified.jl
julia --startup-file=no -t1 benchmark/measurements/cuda_cartesian_proper_2026_12_27/coupled.jl cost
```

For continuation, use the same coupled driver with `write DIR` on the
baseline and `read DIR` on the candidate. Run the original
`cuda_cartesian_proper_2026_12_27/waves.jl` without arguments to include
the fourteen failing checks.
