# Repeated survivor validation costs and complete restart checks

The [plan](plan.md) keeps six source models, all 11 alternating pairs,
both time statistics and the 1.5 cutoff. Each model has three comparisons.
One repeats the original validation on both sides, one doubles the second
call count, and the last compares old and revised validators. The doubled
control must exceed the cutoff on both time statistics. All others must
stay at or below it. Times include garbage collection.

| Reader and data | Calls | Passed | Largest revised ratio of medians | Largest revised median paired ratio |
| --- | ---: | ---: | ---: | ---: |
| [Earlier reader](r551early.txt) | 1 | 18/18 | 1.157 | 1.175 |
| [Stationary-axis budgets](r551current.txt) | 1 | 16/18 | 1.811 | 1.894 |
| [Stationary-axis budgets](r551four.txt) | 4 | 18/18 | 1.056 | 1.113 |
| [Cold mixing](r566current.txt) | 1 | 14/18 | 1.703 | 2.101 |
| [Cold mixing](r566four.txt) | 4 | 18/18 | 1.057 | 1.041 |

In the first integrated single-call run the revised atoms time and the
doubled mixed-atoms control missed. In the next run the unchanged and
revised unequal-pair times missed, as did the unchanged and doubled
atoms controls. These controls compare the same old code with itself,
or with exactly twice as much old work. The full [reduction](summary.txt)
lists how often each side paid for collection. The largest ratio of
minimum allocated bytes in a revised comparison was 1.01116. Neither
the four-call results nor the failures in the controls erase the
individual timing misses. The performance gate stays open.

The [stationary-axis](r554full.txt) and [cold mixing](r565full.txt)
builds also advanced 65,536 markers per species in all 18 source models,
including the source-free case. Both matched the original serialized
state, diagnostics, subsequent step and continuations through both
readers, with 14,939 creations, 2,746 retirements and 147,575,232 raw
file bytes. MS-MPI migration and batch tests passed 57,890 assertions
at [two](r554r2.txt), [four](r554r4.txt) and [eight](r554r8.txt) ranks
on the stationary-axis build. These were shared-host correctness runs.

## Reproduction

Use Julia 1.13.5 with one Julia, FFTW and BLAS thread. The
[original inputs](../../../probability/survivors/README.md) and old
validators are from 281dabe9. The earlier comparison uses 1b13163c,
then the reaction code through c4ccdbaa, then the
[cold mixing change](../planes/mixing/README.md) at 1b9345de.
Run by absolute path from each source root with the test environment,
`--startup-file=no --threads=1,0 -O1 --heap-size-hint=1000M`.
Use [qualify.jl](../../../probability/survivors/qualify.jl) on the
earlier reader. The later drivers are [single.jl](single.jl) and
[current.jl](../../../probability/survivors/calibration/current.jl).
Pass the original source root, original input directory and 1 or 4.

The [full study](../README.md) supplies the 18 original records.
Run [candidate.jl](../../../probability/candidate.jl) with the original
directory, `measure`, an empty output directory and the 18 model names
in [verify.py](verify.py). Repeat the [migration checks](../../../transport/README.md)
at each rank count with the package's CPU pencil environment. The
Python checker uses only the saved records.
