# Coupled electromagnetic cost at a common endpoint error

All eight profiles met an additional RMS endpoint screen of 0.01 at
time 1/2. For each profile we froze the largest step cap meeting this
screen in the [earlier sweeps](../coupled_2026_12_27/sweeps.tsv)
before timing it. The [original tests](line/frozen.tsv) still have
four step-order misses. The three ordinary planar fits exceed 2.25
and ordinary line NGP falls below 1.75. This study leaves the
[Case 50 decisions](../coupled_2026_12_27/metrics.tsv) unchanged.

| Profile | Cap | RMS error | Writer s | Reader s | Writer MB | Reader MB |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| [line_ngp](line/line_ngp/summary.tsv) | 1/16 | 0.006188 | 0.272 | 0.115 | 181.4 | 100.5 |
| [event_line_ngp](line/event_line_ngp/summary.tsv) | 1/32 | 0.003618 | 0.221 | 0.104 | 157.4 | 85.1 |
| [plane_cic](planes/plane_cic/summary.tsv) | 1/64 | 0.003543 | 14.177 | 16.427 | 3054.2 | 2106.7 |
| [icn_plane_cic](planes/icn_plane_cic/summary.tsv) | 1/32 | 0.006556 | 7.087 | 7.184 | 1941.0 | 1183.2 |
| [plane_tsc](planes/plane_tsc/summary.tsv) | 1/64 | 0.002722 | 19.863 | 19.128 | 3055.3 | 2110.1 |
| [icn_plane_tsc](planes/icn_plane_tsc/summary.tsv) | 1/32 | 0.005006 | 7.817 | 7.122 | 1942.0 | 1185.2 |
| [plane_pcs](planes/plane_pcs/summary.tsv) | 1/32 | 0.009523 | 6.423 | 5.693 | 1566.3 | 1066.8 |
| [icn_plane_pcs](planes/icn_plane_pcs/summary.tsv) | 1/32 | 0.004089 | 6.648 | 6.285 | 1944.3 | 1193.7 |

Times and cumulative allocated megabytes are medians of three
warm totals after a first sample. Each writer builds, initializes,
advances, diagnoses, computes continuity or effectivity, saves raw
and archive files, then advances by 1/64 and records the continuation.
Each fresh reader builds twice, loads both formats and advances each.
Raw and archive order alternates. The linked tables include separate
operations and peak resident bytes for each process. [Line](line/decisions.tsv)
and [plane](planes/decisions.tsv) decisions include wall times,
compilation and independent checks outside the timed operations.

On CIC and TSC the second Maxwell correction met the screen with
16 accepted intervals instead of 32. It reduced the median writer
allocations by about 36% and reader allocations by about 44%.
On PCS both policies used 16 intervals. The second correction cost
more and reduced the endpoint error from 0.009523 to 0.004089.
The line event policy used 22 flights compared with 25. Other jobs
shared the workstation. These measurements describe the small cases
shown and cannot establish production throughput.

## Independent checks and reproduction

All 128 comparisons agreed on the raw array bytes and the recursively
checked saved values, including history and signed zeros. Julia's
serialized state encoding differed in 94 comparisons. The Case 50
checker deserializes the records before comparing their contents.
The largest change on refining the separate RK4 reference from
2,048 to 4,096 steps was 4.11 × 10⁻⁹ or less.

For A accepted intervals without retries and N mobile markers divided
between two populations, the continuous profiles use 2A trials,
N(4A+1) force evaluations and N(18A+4) deposits. For nearest grid
point the three counts are A, 2AN and N(5A+G)+2J with G jump
groups and J individual crossings. The [independent calculation](expected.py)
reconstructed exact clocks, vacuum gain and endpoint norms on 40 grids.
All four receipts per profile [matched the predicted counts](r834counters.txt).

Use Python 3.12 with assertions enabled and Julia 1.13.6 with FFTW,
one compute thread and one BLAS thread. From the repository root,
set `$d` to this directory, `$project` to a resolved environment
with the package developed at `$source`, and `$out` to a fresh path.

```powershell
python -B "$d/study.py" --source $source --project $project --out $out
python -B "$d/expected.py" (Get-Location).Path $out
```

The archived runs separated the two line profiles from the six planar
ones with `--profiles`. [Inputs](inputs.json) records their common
hashes, the line invocation and the pre-format worker hash. All worker
commands are in the corresponding text logs. The study used the
coupled work, clock and effectivity changes through `8c878042`.
Of 416 source files, 410 match that revision exactly after line-ending
normalization. The NGP persistent file differs in formatting. The
schedule planner, CUDA hybrid constructor and implicit Yee diagnostics
match `93dd9e17`, and two MPI checkpoint files match `1efd3b74`.
The runs used neither schedule planning nor MPI or GPU solvers.
