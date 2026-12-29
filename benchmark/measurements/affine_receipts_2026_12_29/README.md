# Charge, collision directions and radical rounding

A186 used the source at `fd7fff27`. Run each linked driver in a
separate Julia 1.13.5 process from the root of the tree under
test, using the test environment and the driver's absolute path.
The audit used `--startup-file=no --threads=1,0 -O1`, a 1 GB heap
hint, one BLAS thread and already compiled modules. The published
drivers look up package tests relative to the checkout root.

## Charge under flush to zero

One Float32 marker with weight half the smallest normal and
charge equal to the reciprocal of the smallest normal contributes
exactly 1/2. Float64 gives the same control. The previous reduction
lost stored subnormal weights with flushing enabled, accepting a
non-neutral periodic collection and rejecting a neutral one.

[The probe](inventory_pre.jl) failed [16 of 22 checks](inventory_pre.txt).
The flushing path now uses a dot product with one and the existing
exact accumulator, so subnormals are read from their bits. The
ordinary reduction is unchanged. [The new run](inventory_post.txt)
passed all 22 checks, 7,167 arithmetic assertions and 295 periodic
electrostatic tests with [inventory_post.jl](inventory_post.jl).

## Two rare collision directions

The [independent comparator](oracle.jl) compares the represented
velocity with the exact midpoints on both sides, including ties,
signed zero and overflow. [The initial run](primitive.txt) passed
128,416 Float16, 7,938 Float32 and 18,864 Float64 root checks.
The subsequent [component checks](primitive.jl) failed 7 of 22.
A nearly axial azimuth had rounded its larger trigonometric factor
to one. The radius and center then cancelled incorrectly. Computing
the smaller squared factor and subtracting it from the exact radial
square retains that term.

A [second probe](scatter_pre.jl) failed [12 of 24 checks](scatter_pre.txt).
A positive transverse component could round to positive zero
before multiplication by a large speed. Testing its sign bit
preserves direction. The checks also verify a following ionization
decision for five threshold choices. These inputs use scripted
uniform draws. No frequency for the default generator is inferred.

[The repeat](scatter_post.txt) passed all component and secondary
checks, 776 collision, 134 cell drag and 827 annular wall checks
with [scatter_post.jl](scatter_post.jl). The independent
[physics driver](physics.jl) passed [2,424 checks](physics.txt)
on RF work, drag, rotating boundaries and relativistic capture.

## Narrow exponent ranges

At 90-bit precision with MPFR exponents limited to [−128,128],
(2²⁶⁰ + 1)/(2²⁶⁰ − 1) lies just above one. Neither integer
fits separately. The [probe](compact_pre.jl) failed [24 of 40
checks](compact_pre.txt). The direct conversion produced NaN or
the wrong magnitude. A radiation work calculation could raise an
exception or return twice the expected magnitude. Scaling the
complete ratio when an operand falls outside the active exponent
range passed both signs and all five rounding modes.

[The repeat](finalpass.txt) with [finalpass.jl](finalpass.jl)
passed 40 analytic, 7,177 arithmetic, 182 RF and 1,479 Yee checks.
Its [warmed batches](warm.jl) include 32,768-marker neutral MCC
with a supplied workspace. After the direction fixes, median time
per call was 1.829 ms in Float32 and 1.583 ms in Float64 with zero
allocated bytes in both precisions. These are absolute measurements.

## Rounding mode and memory of the internal BigFloat helper

An affine root has magnitude |s ± √(N/D)| / d after clearing
the rational addend's denominator. If the two terms nearly
cancel and the result is nonzero, |s²D − N| ≥ 1. Multiplication
by the conjugate therefore gives a lower bound for the residual.
The total bit width of the four integers bounds both the upper
and lower exponents. This permits most of a binary search across
MPFR's exponent range to compare widths before shifting integers.

[The original probe](bounds_pre.txt) used 65,000 bytes at exponent
limit 256 and 7,424,984 at 4,194,304 for a 90-bit evaluation of
1 + 1/√2. [The revised search](bounds_post.txt) used 63,120 and
63,680 bytes. [The driver](bounds_post.jl) includes 105 independent
checks at 24, 90 and 255 bits against 6,700-bit arithmetic.
[Four directed cases](modes_pre.txt) also disagreed on the last
rounding increment when the rational addend was zero. The pure
radical now uses the caller's active rounding mode.

[closeout.jl](closeout.jl) repeated all these cases and the
[30 mode comparisons, 7,190 package arithmetic checks and
independent physics checks](closeout.txt). These internal BigFloat
results do not extend the particle models' advertised precisions.

The [combined repeat](r353exact.txt) on the CPU source of
`b9aacc41` used the published paths and passed the independent
and package assertions again.
