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
