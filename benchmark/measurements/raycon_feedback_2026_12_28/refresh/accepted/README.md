# Repeating both 128-step histories

The [plan](plan.md) compares `c12fad74` with the reader changes
of `cb224f94` and reuse in `65c10ac5`, applied to `5f2353e4`.
Run [the history driver](../../../../raycon_history.jl) from
each source root with a new output directory for every invocation.
Use `write` and `read` for electrons and `ion-write` and `ion-read`
for ions. Each reader takes B3 A3 A2 B2 B1 A1 and the A1 directory
from the [older baseline](../../README.md), in that order.
Run `python -B long_cost.py` for [all 34 rows](long.txt).

All six electron writers passed 39 checks each, and the ion writers
passed 49 each. The [electron](r331eread.txt) and [ion](r331iread.txt)
readers passed 30 each. The checked histories and endpoints agreed
across both trees and the earlier files. In a three-population case
the [old writer](r331orig.txt) passed 109 checks and the [new
reader](r331mixed.txt) passed 154. A [shortened trace](r331supplied.txt)
was refused.

33 of 34 cost rows passed both 1.5 screens. The electron archive
took 131.05 ms before and 266.28 ms after, with ratios of 2.032
and 1.818. Median allocation fell from 8.08 to 6.60 MB. Neither
file size changed. This timing flag remains in the record.
Evolution took 1.110 and 1.228 times the baseline for electrons
and ions. This run establishes no full-step speedup.
