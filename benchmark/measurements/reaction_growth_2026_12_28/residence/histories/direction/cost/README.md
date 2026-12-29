# Earlier reaction checks and the cost of matching primaries

A scalar cross section could leave the caller of a closure boxing
both indices for each row. Moving the ordered walk into a function
specialized on the matching closure removes this cost. The rows,
predicate, order and failure condition stay the same.

## Measurements

[pairs.jl](pairs.jl) validates a record with 65,536 reactions.
Each precision uses constant area or a table, including a knot,
stationary or moving targets and zero or positive binding.
[heat.jl](heat.jl) exercises a Maxwellian with fast drift, decay
or mixed supply at 8 and 2,048 particles. The small case measures
20 validations per sample. The fast case also confirms that the
earlier validator admits an impossible heat change.

The drivers install the earlier entry points under private names,
warm the old and new calls, compare their values and alternate
which runs first in eleven pairs. All cases include an unchanged
control and a deliberately doubled validation. The unchanged and
revised times must pass 1.5 for both the ratio of medians and the
median of ratios. Both ratios must exceed 1.5 for the doubled
control. The final column below uses the minimum allocated bytes.

| Comparison | Screens | Largest median ratio | Largest paired ratio | Largest allocation ratio |
|---|---:|---:|---:|---:|
| [Cold checks together](r535cost.txt) | 72 | 1.2412 | 1.2600 | 1.0280 |
| [Exhaust energy](r535heat.txt) | 36 | 1.1312 | 1.1213 | 1.0800 |
| [Matching change alone](r540greedy.txt) | 72 | 1.0638 | 1.0566 | 1.0015 |

Ratios in the table are rounded up. For positive binding and a
stationary scalar target, the matching change alone reduced host
allocation from 3,839,325 to 1,758,605 bytes in Float32 and from
5,404,688 to 3,323,968 in Float64. The corresponding median time
ratios were 0.8945 and 0.9811. See the [complete results](summary.txt).
The timings include garbage collection and shared-host variation.

## Reproduction and neighboring tests

Use Julia 1.13.5 from the checkout root and one Julia, BLAS and FFTW
thread with `--startup-file=no --threads=1,0 --compiled-modules=existing
-O1 --check-bounds=yes`. Set `REACTION_PRIOR` to a checkout with
the ionization sources at `135d27f9`. Run `pairs.jl check` and
`heat.jl` by absolute path. For the matching change alone, repeat
`pairs.jl check` with the source at `7de9bc19`. Use
[summarize.py](summarize.py) to recompute all screens.

The [Julia 1.13.5](r535tests.txt) and [1.13.6](r537tests.txt)
selections from the [incident study](../../beam/README.md)
each passed 7,312 assertions. [JET](r535jet.txt) reported no local
errors and 86 external reports. The [full Case 49 run](r535full.txt)
passed 64 checks and reproduced the [previous table](../../../case49/49_reaction_statistics.csv)
exactly. The [independent comparison](crosscheck.txt) checked all
64 expected values and 16 standardized deviations. Use the
[Case 49 procedure](../../../README.md#reproduction).

The [transport batch](../../../../transport/batch.jl) alone
passed 55,832 assertions across [two](r537r2.txt), [four](r537r4.txt)
and [eight](r537r8.txt) local Microsoft MPI ranks. These check
migration of populations after growth. The separate 147 checks per
rank in the earlier migration driver are excluded from this count.
