# CPU particle migration after reaction restart

Julia 1.13.5 and MPI.jl 0.20.29 completed 12 launches on one
20-core Windows host. The two revisions are A `e3eb3195` and B
`037db446`. The migration code and the original handoff test are
identical at these commits. This comparison tests whether the new
restart validation changes what reaches migration. Its timings
measure repeatability on a shared host.

All 52 rank processes passed the original 147 assertions and 3,988
additional checks each, or 215,020 assertions in all. Across all
calls, each ID, tag, weight, coordinate and velocity reached the
expected rank. Global sent and received counts matched without
loss. Raw and archived restores gave identical transfer counts.
The comparison covers migration after serial reactions. Distributed
source advancement, inter-node traffic and accelerator transfers
remain separate gates.

## Reproduction

Use the [plan](plan.md), [four-rank follow-up](repeat.md) and
[batch wrapper](batch.jl). Copy the batch wrapper to the same relative
path in both checkouts. From each checkout use a Julia environment
pointing at that source, with MPI, PencilArrays and PencilFFTs. Set
`OPENBLAS_NUM_THREADS=1` and `HPIC_TEST_PROCESSES=1`. For example,
in PowerShell run the following with the path to the Julia binary
and the project path already set.

```powershell
$d = 'benchmark/measurements/reaction_growth_2026_12_28/transport'
$ref = '../benchmark/measurements/ionization_history_2026_12_27/migration'
mpiexec -n 2 $julia --startup-file=no --threads=1,0 --heap-size-hint=1G -O1 --check-bounds=yes --project=$project "$d/suite.jl" $output r402a2 $ref "../$d/batch"
```

The [launcher](suite.jl) accepts an explicit output folder in place
of the scratch project folder used in the original run. Concatenate
the rank logs in ascending rank order, normalize the checkout path
and append the launcher exit code as in [r402a2.txt](r402a2.txt).
The initial tags are r402a2, r402b2, r402b4, r402a4, r402a8 and r402b8.
The four-rank repeats add suffixes x, y and z. Run
`python -B reduce.py` to verify every rank log and regenerate
[results.txt](results.txt). Run 0 is the original pair and 0xyz
pools four pairs.

## Reading the results

Calls 1–4 move the products of ionization and recombination. Calls
5–8 move supplied pairs using shared IDs. Calls 9–12 repeat supply
with species-local IDs. Each group goes through the two signs in
order, first after a raw restore and then after an archive restore.
The logical payload is 52 bytes per transferred marker. It excludes
framing, headers and control messages.

Three individual comparisons crossed the 1.5 time threshold. There
were no allocation flags. All warm blocks are present in the logs
and all later blocks enter the [reduction](reduce.py).

| Four-rank trial | Call | Ratio of medians | Median of ratios |
| --- | ---: | ---: | ---: |
| Original | 5 | 1.530317 | 1.476143 |
| Repeat y | 1 | 1.408564 | 1.568963 |
| Repeat z | 1 | 1.567410 | 1.635547 |

Call 5 moved 45 markers (2,340 bytes) after the raw restore. Pooled
time medians were 51.32 and 54.00 microseconds. Its two ratios were
1.052244 and 1.078939. Neither pooled time statistic exceeded 1.179
across the 12 calls on four ranks. The individual flags remain in
the record. These samples do not establish a performance change
or qualify exclusive scaling.
