# Which neutral atoms were available to each electron?

A product spent late in a step can force an earlier electron to
ionize. Using only the final inventory let 28 impossible restores
through the two public readers. A stationary donor with unit weight,
relative speed one, cross section 2²⁰, duration 1/16 and unit volume
gives an optical depth of 65,536. No represented draw escapes.
The actual birth cools another primary from 5/8 to 3/8 at binding
energy 1/8. A unit-speed survivor cannot take its place. Reversing
the order of the primaries can change the answer.

## Matching rule

The reader privately restores the opening inventory of older
products. After assigning the first k births in order, it subtracts
exactly their debits. For a fixed unchanged electron, exposure
cannot increase with k. The prefixes that forbid a miss therefore
come first in any reachable interval. Each must advance by one
compatible birth. The rest can stay put or extend the interval by
one. Mandatory residuals still need a match regardless of exposure.
A greedy success gives a witness. On an ambiguous failure, the two
frontiers in the [ordered matcher](../README.md) retain all feasible
prefixes. The private cursor can move in either direction.

The same debits update exact residence rates. Cell-local tests bin
each opening donor once. Atoms created this step do not participate.
A speed bound uses unspent and newly spent donors. Atoms retired in
earlier steps no longer raise it. The solver, draws and file format
are unchanged. The check establishes feasibility from recorded
evidence. It cannot reconstruct earlier positions or random draws
absent from a file.

## Reproduction and outcomes

Run Julia 1.13.5 with `--startup-file=no --threads=1,0 -O1
--check-bounds=yes`, one BLAS and FFTW thread and a project pointing
at the checkout used as the working directory. Use absolute driver
paths from this directory. The original validator files match
`037db446`. The final checkout uses the two reader edits and regression
test over `b89dbc31`. Use a 1,950 MB heap hint for the final readers
and 1,600 MB for the paired timing and hot-donor test.

* Run [probe.jl](probe.jl) on the original reader with no argument
  and on the new reader with `after`. The [original](r403before.txt)
  accepted 28 of 84 impossible records. The [new reader](r405after.txt)
  refused all 84 without mutation, accepted all 60 compatible
  alternatives and reproduced 144 unedited continuations. Both
  precisions, mixed, cell-local and ballistic laws, both formats,
  repeated sites and multiple donor weights participate. The subset
  oracle and [stock-dependent extension](extra.jl) covered 1,128,251
  static and 597,761 stock-dependent graphs.
* [lifecycle.jl](lifecycle.jl) passed [936 checks](r405life.txt)
  across 12 combinations of precision, product policy and rate
  representation. One atom supplies two primaries. A changed
  residual requires skipping the earlier optional match. The test
  checks repeated refusals and the next accepted step.
  [fast_consumed.jl](fast_consumed.jl) passed [54 checks](r409hot.txt)
  on the complementary case of a fast donor spent in this very step.
* Run the earlier [prefix](../prefix.jl), [joint](../joint.jl)
  with `check`, and [retake](../../retake.jl) drivers. The final
  reader passed [159,631](r405prefix.txt) matching assertions,
  [60](r405joint.txt) repeated-site checks and [7,104 package
  assertions](r405all.txt), plus 96 cold or tabulated target,
  24 product and 68 late exhaustion checks in that last process.
* Julia 1.13.6 [passed 2,705 checks](r410latest.txt) with the same
  thread and compiler settings and a 1,500 MB heap hint on
  `test/runtests.jl integrators/ionizing_es_recombination.jl
  integrators/ionizing_electrostatic.jl models/electrostatic_coordinates.jl`.

## Measured costs

Nine warmed measurements include GC. The isolated product replay
should grow by at most 6× when the number of donors and idle
survivors in separate cells rises from 32 to 128. The original
reader failed at 37.92×. It took 147.884 ms at 128 and allocated
at least 66,347,846 bytes. The final reader took 1.218 ms and
1,609,483 bytes, with growth of 4.62×.

An [intermediate version](r403after.txt) included every old product
in its speed bound, even when exhausted in an earlier step.
[retired.jl](retired.jl) spends one fast atom on step two and
measures step three. Including that atom in the bound
[failed at 14.04×](r405old.txt). The [final version](r405fixed.txt)
grew by 4.25×. At 128, allocation fell from 44,483,261 to 736,150
bytes. The intermediate [prefix](r403prefix.txt), [joint](r403joint.txt)
and [neighbor checks](r403all.txt) alone missed this cost.

For full validation, run [paired.jl](paired.jl) in the new checkout
with the old checkout path as its argument. It loads the old
validator definitions under separate names and checks equal results
on the same saved record. Each comparison uses 11 alternating
ordered pairs. Both ratios must be at most 1.5 for same and changed
work and above 1.5 for double work. A [single validation](r409cost.txt)
at 128 fell from 140.066 to 4.893 ms. The double-work calibration
failed at 1.4234 and 1.4787. That process exited 1. Adding a second
argument `4` measures four calls per block, including every GC.
[All six screens](r409four.txt) then passed, including the 128-row
double-work control at 1.9825 and 2.0014. At 128, four full
validations fell from 516.286 to 18.369 ms and from 271,247,028
to 12,293,672 allocated bytes. The original timing failure stays
on record. No exclusive resource or distributed reaction claim
follows from the local measurements.
