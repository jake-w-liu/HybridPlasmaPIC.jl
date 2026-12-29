# Cost of a radiation receipt during repeated partial absorption

The receiver validates the most recent interval by recomputing its
absorption and release. The public ledger, detached observer and
electromagnetic diagnostics now use those verified increments. Previously
each observation subtracted two accumulated rational momenta to recover
the same impulse. The complete replay and exact split between stored,
released and escaped energy remain in force.

At 4,096 cooled steps the median ledger query fell from 4.603 to
1.715 ms, with allocated bytes falling from 11,730,423 to 4,833,079.
The corresponding diagnostics fell from 5.746 to 2.807 ms and from
11,927,491 to 5,030,147 bytes. Each observation saved 455 allocations.
There was one additional allocation for isolated validation and for
stepping. At this point step time rose from 1.881 to 2.107 ms. Other
timings moved in both directions on the shared machine. These samples
establish a reduction in the cost of observing long cooled histories.
They do not establish faster integration.

The exact history still grows. The largest momentum denominator had
1,010,562 bits after 4,096 partial absorptions. The two inventories
occupied 1,011,120 bytes. The sealed control remained at 992 bytes
from step 32 through step 512. The intermittent source reached
255,336 bytes after 1,024 transfers over 2,048 intervals. The
`reduced` measurement estimates storing the opening and the last
increment. No change to the stored representation is included here.

[measure.jl](measure.jl) runs a separate exact inventory calculation
at every step. It checks both public ledger APIs, diagnostics, both
restart formats and a further step at nine observation points. The
[candidate](r563after.txt) also reloads the [original](r563before.txt)
records and compares every saved value, diagnostic and subsequent state.
Four points had different file lengths, at most eight bytes apart.
The restored values agreed throughout. The [registered tests](r563registered.txt)
passed 4,296 assertions.

Use Julia 1.13.5 from the root of each checkout in its test environment
with `--startup-file=no --threads=1,0 --compiled-modules=existing -O1 --check-bounds=yes`. The heap hints were 2,300 MB for the original and 2,400 MB for the candidate.
Use an absolute path to the script, followed by `baseline` at bdb23c5b
and `candidate` with this change. Pass the same absolute scratch directory
last. The baseline contains the same receiver on top of 4115f7bc.
Step times use the latest 21 intervals. The other operations use
21 warmed calls each. The [summary](summary.txt) reports medians from
both processes. Rebuild it with [verify.py](verify.py). Run the
registered selection with `test/runtests.jl models/radiating_empic models/empic_schedule_planning particles/radiation_reaction`.
