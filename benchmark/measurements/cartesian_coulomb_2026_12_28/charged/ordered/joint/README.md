# Joint counts for matched and cyclic Coulomb cells

With three and two markers, four self events and one triplet require
each population to occupy one cell. Their positions can give zero or
two matched contacts, or zero or three cyclic visits. Changing either
the last or the earlier count by one previously passed the validator.

For a cell with r rows, count floor(r/2) units and one triplet for
odd r above one. The self events equal units plus twice the triplets.
For each pair of populations the table records one bit per possible
visit count. Appending the last cell shifts the smaller problem's mask
by the smaller shared population for matching or the larger for reuse.
Removing the last cell proves the converse. Eight rows on either side
allow up to 14 visits. Empty cells beyond the total row count do not
matter. The host uses only population lengths and the recorded counts.

The validator adds visit sets for up to four intervals by splitting
the units and triplets between two shorter histories. With more
intervals it bounds the possible counts in any one interval and asks
whether the observed visits are a sum of that many allowed terms.
After subtracting the minimum, let the range be 0 to d. In d strictly
interior terms, two prefix sums are congruent modulo d. Their difference
can be replaced by endpoint terms of the same length and total. Thus
at most d − 1 interior terms need explicit enumeration. The resulting
filter takes bounded work regardless of elapsed steps.

## Checks

The small table is exact for the two cross species up to eight rows
each and four prior intervals. Other active populations consume the
residual self bounds. Large populations and longer histories retain
necessary conditions. In particular, at this revision a matched
two-cell case with two rows per side, five preceding intervals and
three self events still admits five visits. Seven and nine are possible.

| Independent test | Result |
| --- | --- |
| [Primary enumeration](enumerate-combined.txt) | 864,670 decisions matched, including 137,572 impossible combinations admitted earlier |
| [Additional populations and a single active channel](more-combined.txt) | 1,813,640 comparisons and 348,122 valid inventory calls |
| [Five through eight intervals](enum-long-combined.txt) | All 6,436,954 valid combinations retained among 8,194,217 targets |
| [All nonempty 15-bit masks](check-long-combined.txt) | 96,990,320 repeated-sum comparisons and 36 long histories |
| [Random valid histories](stress-combined.txt) | 100,000 cases through 4,294,967,294 intervals |
| [CUDA.jl 6.4.1](joint161641.txt) and [6.6.0](joint1616.txt) | 1,565 physical checks each outside MPI, including restore, step and writer rejection through six prior intervals |

[Warm timings](bench-combined.txt) for the 8 + 8 case with four
intervals went from 28 to 315 ns for matching and 54 to 199 ns for
reuse. The four tables require 330,848 bytes per extension. The
[three-population test](worst-combined.txt) at 56 visits took about
4 μs with the minimum required group counts applied before searching.
The measured warmed calls allocated zero bytes.

## Reproduction

Use Julia 1.13.5 with one BLAS thread and
`--startup-file=no --threads=1,0 -O1 --check-bounds=yes`. Copy the
scripts into a scratch folder, save the content of
`144434c8:ext/device_es_cross_reuse.jl` there as before.jl, and run
each from the updated package root. Pass `after` to enumerate-combined.jl.
The device driver is public.jl. The two additional portable checks use
reuse_counts.jl and parity_oracle.jl in the charged study.
