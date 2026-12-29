# Cost of the full residence correction

The [earlier comparison](../README.md) holds the exact residence
test fixed and changes how it chooses candidate windows. Here the
two versions span the entire correction. They used the ionization
code from `a3d1bd8a` and `bfb53385`, respectively. The private
source trees contained other changes to implicit or radiating EM
that these electrostatic problems do not use.

## Complete comparison

The [earlier run](r532before.txt) and [updated run](r532after.txt)
each measured the same 18 models. All saved states, diagnostics
and the next states compared equal. The earlier raw files and run
archives reproduced the next steps on the updated code. The
14,939 creations, 2,746 removals and aggregate 147,575,232 bytes
of checkpoint storage agreed.

The [summary](metrics.txt) and [per-model costs](metrics.csv)
retain every measurement. The largest ratio of median step times
was 1.318. The largest ratio of sums of five step times was 1.491.
The peak process RSS was 1,614,102,528 and 1,561,567,232 bytes.
Six individual timings exceeded the 1.5 screen. These were setup
for finite mass and elastic gas, saves for no source, finite mass
and atoms in cells, and load for a tabulated cross section. The
largest was a setup ratio of 5.896. No allocation ratio exceeded
1.021.

## Alternating repeats

The [plan](plan.md) covers every model with a timing miss. The two
processes alternated order for 13 pairs after two warmups per
model. The [earlier](r536before.txt) and [updated](r536after.txt)
processes passed 225 state, diagnostic and next-step assertions
each. Across five operations and their sum, both time ratios were
at most 1.253 and both allocation ratios below 1.014. The largest
total time ratio was 1.052 or less. Peak RSS was 1,216,835,584 and
1,213,566,976 bytes. See the [full report](paired.txt) and
[unrounded table](paired.csv). The first outliers did not recur
in these medians. The workstation was shared.

Use the [one-thread procedure](../README.md#reproduction) with
Julia 1.13.5, the two versions above and the names in metrics.csv
in order. Create separate INPUT and OUTPUT directories first.
Use [candidate.jl](../../../probability/candidate.jl) to measure
and check the updated version against INPUT. Run [paired.jl](paired.jl)
from each root with the side, INPUT and a common fresh directory.
Run [compare.py](compare.py) and [paired.py](paired.py) separately
with Python to regenerate the two tables and reports.
