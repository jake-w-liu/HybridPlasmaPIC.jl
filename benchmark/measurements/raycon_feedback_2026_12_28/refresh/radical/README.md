# Rounding the ion velocity with one integer square root

An affine velocity has the form a + b/√c with positive c. After
choosing its sign and multiplying by the denominator of a, its
magnitude has the form z ± √(n/d), with z an integer. For positive
integer D,

    floor((z + x) / D) = floor((z + floor(x)) / D).

This follows by writing the integer numerator as a multiple of D
plus a remainder from zero to D−1. Adding the fractional part of x
cannot reach the next multiple. Thus an integer square root of
floor(n/d) suffices for a positive root. For a negative root, subtract
one more unit if the root is inexact. Scaling by powers of two before
this calculation produces the lower significand. Severe cancellation
triggers a second calculation at the smallest subnormal spacing.
The final comparison with the exact half spacing decides rounding,
including ties to even, signed zero, the normal boundary and overflow.
The arbitrary-precision path retains its bitwise search.

## Checking the arithmetic

Use Julia 1.13.5 with one thread, `--startup-file=no -O1 --check-bounds=yes`
and one BLAS thread. Run [check.jl](check.jl) with the project's test
environment. The [earlier conversion](reference.jl) supplies a separate
bitwise search. The driver compares both it and a 4,096-bit computation
on 15,000 inputs. Each precision has 4,000 scaled triples and 1,000
near-cancelling sums.

Both the [development run](r333check.txt) and the [formatted
driver](r335checked.txt) passed 30,000 comparisons. A first invocation
of the formatted driver tried to resolve the relative reference path
twice. It now includes the reference from its own directory.
[The integrated tests](r335exact.txt) passed 7,452 assertions across
exact arithmetic and the annular heating readers, including 600 new
midpoint and cancellation cases. The code tested was `cb224f94`
plus the live receiver, branch and root changes.

Each table entry is the median of six runs on 4,096 inputs in
alternating order, after warmup. Time includes collection during
the loop. The Intel Core Ultra 7 265K workstation was shared.

| Format | Earlier ms | New ms | Earlier allocated bytes | New allocated bytes |
| --- | ---: | ---: | ---: | ---: |
| Float32 | 327.38 | 39.60 | 88,326,191 | 13,271,343 |
| Float64 | 348.37 | 21.81 | 178,270,215 | 13,817,503 |

## Ion replay

[breakdown.jl](breakdown.jl) takes the path containing saved files
from [the receiver run](../README.md). It repeats each operation
twice. On the second call with the same files, the ion kick replay
alone changed from [69.8 to 23.6 MB at eight cells and from 136.1 to
71.1 MB at sixteen](r333cost.txt), compared with the
[earlier calculation](../r332cost.txt). The measurements overlap
and cannot be summed. The [paired study](plan.md) separately checks
the full applications, including the writers and readers.

## Larger live histories

The control was `c12fad74`. The candidate used `cb224f94` with the
receiver paths of `65c10ac5`, the branch checks of `fbf3b4fb`
and the new rounding algorithm in `fd7fff27`. Run
[scale.jl](../../scale.jl) in [the declared order](plan.md)
with `write DIRECTORY`, one directory per writer. Use `read B1 A1`
and `read B2 A2` for the two readers and compare the earlier
control A1 from [the first run](../README.md) with B2. Run
`python -B cost.py` for the [complete tables](cost.txt).
All four writers passed 134 checks each. The [first](r335read1.txt),
[second](r335read2.txt) and [cross-run](r335cross.txt) readers
passed 120 each.

| Cells | Receiver | Raw allocation saved | Archive allocation saved | Raw time ratio | Archive time ratio | Evolution time ratio |
| ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 8 | Electron | 37.0% | 36.7% | 0.676 | 0.536 | 0.997 |
| 16 | Electron | 39.9% | 39.5% | 0.598 | 0.521 | 0.925 |
| 8 | Ion | 27.8% | 27.5% | 0.465 | 1.159 | 0.845 |
| 16 | Ion | 24.3% | 23.9% | 0.733 | 0.712 | 0.821 |

All eight pooled writer allocations met the 20% target. The
eight-cell ion archive missed the lower median time target. The
second eight-cell electron archive restore took 2.750 times its
control, the only 1.5 flag in either pair. The candidate collected
garbage in three trials and the control in one. No samples were
removed. Both pooled statistics passed all 68 screens, including
that restore at 1.345 and 1.004. Peak memory and timings describe
the shared host.
