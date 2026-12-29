# Which reactions did a checkpoint have to contain?

A183 used `281dabe9` with and without the reader changes. Only
eligible partners can contribute to a removal. A recorded survivor
also needs a nonzero chance to escape.

For common weights the last removal could have used its own ion
and at most the largest remaining population in any one cell.
For unequal weights the reader restores available ions in reverse
electron visitation order. Each contributes the larger of its own
weight and the electron weight. A partly consumed survivor fixes
the cell. Ballistic records retain origins and earlier durations.
Unknown cells contribute only to the upper bound. The remaining
donors also bound the exposure of each primary. The reader tests
the largest representable draw under both product laws and allows
one apparent forced hit per birth because cooled primaries lack
IDs. These are necessary conditions. A checkpoint lacks the
complete draw history.

## Verification

* [36 recombination](before2.txt) and [12 product](product-before.txt)
  records had passed the old readers and replaced their destinations.
  Raw and archive paths now reject them before publication.
* [The integrated repeat](r350check.txt) used the source through
  `89b80689` with this change. It passed those cases, 3,842 checks
  on 1,920 independently classified records and 68 late-failure
  checks. The 15,164 charged checks cover two precisions, one to
  three dimensions, four shapes, five rates and five seeds.
  In 1D the reference forms the two non-null CIC Fourier modes.
  See the [physical](contract2.txt), [enumeration](enumerate-contract.txt)
  and [product](product-contract.txt) controls.
* The [first stress test](stress1.txt) took 16.56 times as long after
  a fourfold increase. An earlier proposal revisited every partner
  for each new maximum. Now only the largest untouched electron
  between changes to the same cell needs to be checked. The repeat
  took 3.72 times as long, below the unchanged limit of six.
* The [serial repeat](sweep.txt) passed 6,668 package assertions
  alongside the earlier 32 impossible records, the charged cases
  and paired electromagnetic checks. These groups overlap.
  [Case 49](case49.txt) passed all 64 criteria and was
  [byte-identical to its matched parent](case49-matched.txt).
  The independent [expected values](cross49.txt) agreed within
  6.96 × 10⁻¹⁴. The largest standardized error was 2.055.
  A [different archived run](deltas49.txt) disagreed on 17 rows,
  including eight expected values. The [largest changes](delta-summary.txt)
  were 1.11 × 10⁻¹⁵ in measurements and 3.33 × 10⁻¹⁶ in references.
  Keep the [failed comparison](comparison49.txt) and the
  [independent check on that archive](historical49.txt).

## Resource and persistence controls

The [previous](old.txt) and [updated](new.txt) writers matched
14,939 births, 2,746 removals and 147,575,232 raw bytes across 18
runs. [Each raw file](bytecheck.txt) matched byte for byte.
[Archive payloads](archive.txt) also matched. Only timestamps
differed. A [new reader](replay.txt) continued the runs.
The [costs](metrics.txt) include unpaired setup, diagnostic, save
and load flags. Peak RSS including compilation was 1,090,301,952
and 1,153,814,528 bytes.

In the [one-call study](screens1.txt) all six changes passed the
1.5 screen. Two controls failed. The same-work unequal-pair ratio
was 1.994 and the doubled mixed-products ratio was 0.999.
The separate [four-call controls](screens4.txt) repeated the
[two previously specified views](repeat-contract.txt) and passed
six checks. Both original failures remain open.

## Reproduction

Use Julia 1.13.5 with the test project from each source root,
startup disabled, one Julia, BLAS and FFTW thread. Run scripts
by absolute path. The integrated repeat used `-O1`,
`--check-bounds=yes` and a 1,750 MB heap hint. The combined reader
uses the presence of a residence batch to dispatch its two branches.
This keeps the same calculations and removes a JET report.

1. Run [probe.jl](probe.jl) and [product.jl](product.jl) without
   arguments on the parent and [check.jl](check.jl) on the candidate.
2. Use [bench.jl](bench.jl) with `measure OLD` and the
   [model names](names.txt) before patching. Use
   [candidate.jl](../candidate.jl) with `OLD measure NEW` and
   those names for the candidate. Then run `bench.jl replay NEW`
   with the same names. Use the same source directory without
   repository metadata for both writers. Put `old` and `new`
   beside [archive.py](archive.py) to compare.
3. Run [qualify.jl](qualify.jl) with the parent root, the parent
   output directory and 1 or 4. Use [controls.py](controls.py) with
   that integer to regenerate the tables from the [one-call](qualify1.txt)
   and [four-call](qualify4.txt) observations. [metrics.py](metrics.py)
   reads both writer logs. [check49.py](check49.py) checks the CSV
   saved as `case49.txt` using NumPy and SciPy.

## Additional calibration

The [complete four-call repeat](calibration/README.md) includes mixed atoms and all other survivor models on both builds. All 36 additional controls passed.
