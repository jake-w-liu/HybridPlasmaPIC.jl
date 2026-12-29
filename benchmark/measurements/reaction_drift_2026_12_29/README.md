# Direction of cold transport on restart

P36, M061 and M062. The [parent](drift-parent.txt) at `023ce48c` accepted a
cold population moving in the wrong direction in both a raw checkpoint
and a checksummed archive. In the following step eight edited files
produced a spurious pair and eight lost one. The next available ID
changed between 3 and 5.

[Julia 1.13.5](focused.txt) and [1.13.6](focused36.txt) each refused all
16 changes, kept the destination intact and reproduced the valid
continuations. These are same-runtime checks. They cover both signs of
the velocity, Float32 and Float64, and both prescribed cell stock
and cold Maxwellian moments. The two builds also each passed 14,592
arithmetic and remap checks and 11,904 checks on the variance and
clock. The variance sweep includes 1,280 states and 64 cases where
the rounded clock cannot identify a unique shift.

The [registered Julia 1.13.5 selection](registry.txt) passed 7,436 assertions.
This includes four directed checks that exercise both prescribed and
moment stocks through the checkpoint dispatcher. Other files in the selection exercise ionizing electrostatics,
collision selection, collisional stepping and paired electromagnetic
injection.

## Why the sign matters

In [the experiment](drift.jl), two translations of one eighth of a cell
turn the four initial weights `(1, 1, 2, 2)` into
`(79, 65, 113, 127) / 64`. Reversing both translations gives
`(65, 79, 127, 113) / 64`. These rows have the same histogram, periodic jump norms,
squared norm and squared distance from the seeds. Both can carry the
same final whole-cell shift. At the fourth draw the collision
probability is `1 - exp(-0.3w)`. The uniform variate from seed 430
falls between the probabilities at weights 65/64 and 79/64.

The clock supplies an estimated mean displacement of m + f in cells,
with integer m and 0 ≤ f < 1. Interpolate between the initial profile
shifted by m and by m + 1. Write m + L for a random integer displacement
realized by the earlier exact periodic overlaps. For integer L, the
difference between a value shifted by m + L and the line through those
two samples is bounded by L(L−1) times the initial range. This follows
immediately for L = 0 and 1. For L ≥ 2 the largest possible difference
is L times the range, and for L ≤ −1 it is (1−L) times the range.

If the true mean differs by e, then

    E[L(L−1)] = Var(L) − f(1−f) + (2f−1)e + e².

Use the [variance upper bound](../reaction_growth_2026_12_28/residence/histories/planes/mixing/variation/clock/contrast/README.md)
and the clock uncertainty in place of |e|. Add |e| times the range
for the difference in interpolation weights. Bounds from each axis
add because each average contracts the maximum norm. Allow also for
the existing rounding margin. Where the bound reaches the whole
range, the old extremum check already implies it. This necessary
condition cannot reconstruct missing intervals.

For the positive displacement the predicted first weight is 80/64,
the permitted error excluding rounding is 1/32, and the reversed
profile differs by 15/64. The independent [rational calculation](oracle.py)
also detects omitted, truncated and fully mixed translations. It
checked [23,148 combinations](oracle.txt) of interval sets, signs,
clock errors and grid sizes. It maximizes the error over all possible
initial weights in [0, 1] by summing the positive coefficients of the
difference of the shift distributions.

## Cost of the validation

The [initial profile](profile-parent.txt) showed 286,440 bytes
allocated by a rational sum and 160,608 by one extrema pass.
The revised code uses the same binary unit as the periodic jumps
and computes exact integer minima, maxima, totals and interpolation
residuals in reusable storage. It preserves the serialized schema.
In the six 1,024-cell cases the smallest allocations fell by
54.2–69.7%, beyond the [40% target](plan.md).

| Cells | Stock | Bytes before | Bytes after | Median time ratio, Julia 1.13.5 | Median time ratio, Julia 1.13.6 |
| --- | --- | ---: | ---: | ---: | ---: |
| 1,024 | Prescribed | 748,856 | 226,968 | 0.395 | 0.472 |
| 1,024 | Maxwellian | 748,560 | 267,848 | 0.473 | 0.545 |
| 32 × 32 | Prescribed | 852,184 | 321,904 | 0.633 | 0.616 |
| 32 × 32 | Maxwellian | 851,856 | 362,784 | 0.672 | 0.675 |
| 8 × 8 × 16 | Prescribed | 1,001,296 | 417,304 | 0.753 | 0.901 |
| 8 × 8 × 16 | Maxwellian | 1,000,912 | 458,128 | 0.812 | 0.933 |

[Eleven alternating pairs](paired_cost.jl) of four calls each check
the original routine against itself, twice its work and the revised
routine. Both ratios must be at most 1.5 for equal and revised work
and greater than 1.5 for doubled work. All 18 screens passed on
each release. These are costs of verifying a compressed cold
history on a shared host. The broader resource and CI gates remain open.

## Integration check

A [separate Julia 1.13.5 run](r612direction.txt) repeated the 16
corruption refusals, valid continuations and 26,496 arithmetic and
transport checks, followed by 18 paired screens. All passed.
Median elapsed time fell by 10.9% to 50.4% and minimum allocation
fell by 54.2% to 69.7% over the six revised cases. Julia ran with one
compute thread, one OpenBLAS thread, checks enabled, optimization level 1
and a 1450M heap hint. The [registered cell tests](r612cell.txt) passed
330 assertions. The preceding and revised measurements include only
validation of the stored history.

## Reproduction

Use an environment pointing to the working source and a separate
copy of the parent `023ce48ca65108cac1b4053f5bb97526648c6295`. See
[resolved dependencies](dependencies.tsv). Start each command in the
relevant package root. Set STUDY to the absolute path of this folder.
The retained logs replace the private directories with markers.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
run_julia() {
    julia --startup-file=no --threads=1,0 --compiled-modules=existing \
        --heap-size-hint=1500M --project="$TEST_ENV" -O1 --check-bounds=yes \
        "$STUDY/check.jl" "$@"
}
# In the parent source on Julia 1.13.5
run_julia "$STUDY/drift.jl" original
run_julia "$STUDY/profile.jl"
# In the revised source, once on each Julia release
run_julia "$STUDY/focused.jl" "$PARENT"
# Registered selection on Julia 1.13.5
run_julia test/runtests.jl particles/collisions particles/ionization_bounds \
    integrators/ionizing_ integrators/collisional_electrostatic models/paired_empic
python -B "$STUDY/oracle.py"
python -B "$STUDY/verify.py"
```
