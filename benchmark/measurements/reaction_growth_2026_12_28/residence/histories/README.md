# Reaction histories at 65,536 markers per species

The [original run](r505before.txt) and [candidate](r505after.txt)
compare two versions of the residence budget check. The first
sorts a vector of mandatory windows to select two candidates.
The second, shipped in `bfb53385`, keeps only the two narrowest
as it visits the windows. These full-model samples include paths
that need no window selection. Both use 1,024 cells. Across eighteen
models, 14,939 creations, 2,746 removals and 147,575,232 raw file
bytes were unchanged. Every state, diagnostic and subsequent step
matched. The candidate continued both the original files and
[its own checkpoints and archives](r505replay.txt).

The [first comparison](metrics.txt) retained all [model rows](metrics.csv).
Across models the largest ratio of five-step median times was
1.279. Single samples of setup, diagnostics, save or load exceeded
1.5 in four models. Setup in the source-free control reached 14.77.
The [repeat plan](plan.md) includes every flagged model, both
orderings and all operations. It leaves the original results intact.

## Thirteen alternating pairs

[Earlier measurements](r512before.txt) and [candidate measurements](r512after.txt)
each include two warm-ups and 13 timed trials per model. Each trial
loads the same original checkpoint and tests its saved state,
diagnostics and subsequent step. Both processes passed 180 checks.
The totals below sum setup, restore, diagnostics, save and one step
within each trial. Times include garbage collection.

| Model | Earlier median ms | Candidate median ms | Ratio of medians | Median paired ratio |
| --- | ---: | ---: | ---: | ---: |
| No source | 75.75 | 75.65 | 0.999 | 1.018 |
| Gas | 104.88 | 103.86 | 0.990 | 1.000 |
| Atoms in cells | 735.50 | 670.66 | 0.912 | 0.958 |
| Atoms on paths | 2450.00 | 2360.98 | 0.964 | 0.980 |

The largest time ratios across [all operations](paired.csv) were
1.311 and 1.135 respectively, both during gas setup. Both allocation
ratios peaked below 1.014. Peak process RSS rose from 1,278,717,952
to 1,347,846,144 bytes. The original time outliers did not persist in
this repeat. Concurrent work on the shared host limits inference about
speed. These checks leave the broader G9 budget open.

## Reproduction

Use Julia 1.13.5 and one Julia and BLAS thread in each checkout.
Use `--startup-file=no --threads=1,0 --compiled-modules=existing
-O1 --check-bounds=yes`. The private source roots used `9b4491ca`
and `52f07344` plus the respective reaction changes. Use the
reaction code at `bfb53385` and apply [this difference](selection.diff)
to the earlier copy only. The compared model list
is in the first column of metrics.csv.

1. From the first checkout run [the benchmark](../../../../ionizing_electrostatic.jl)
   with arguments `measure INPUT MODELS...`.
2. In the second checkout use [candidate.jl](../../probability/candidate.jl)
   with `INPUT measure OUTPUT MODELS...`. Run the benchmark there with
   `replay OUTPUT MODELS...`.
3. Launch [paired.jl](paired.jl) concurrently from the two checkouts.
   Use `before INPUT COMMON` and `after INPUT COMMON` respectively.
   Give both processes the same fresh COMMON directory. The measured
   sections alternate using completion files outside the timer.
4. Run `python -B compare.py` to verify the original tables and
   regenerate paired.csv and [the text report](paired.txt).
