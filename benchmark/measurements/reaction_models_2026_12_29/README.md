# Cold transport at model scale

These P36, M061 and M062 measurements accompany the
[direction check](../reaction_drift_2026_12_29/README.md). The parent
was 023ce48ca65108cac1b4053f5bb97526648c6295. The candidate used exactly
that archive with the change to the cold reservoir and its registered
tests. All 27 source digests match `930d6356` after line-ending normalization.
The earlier comparison used 281dabe989cddc13ee90426fc584d24b95621a7f.
See [the gate assessment](qualification.md), [reproduction steps](reproduce.md),
[protocol](models_plan.md), [exits](exits.txt) and [reduction](compare.py).
Each measurement used one process on a shared Windows x86-64 host.
The Case 49 comparison varied the number of Julia threads.

## Restarts and scientific controls

The [original](initial.txt) and [revised](candidate.txt) electrostatic
runs started 65,536 particles of each sign in 1,024 cells for each of
the 18 published models. Both recorded 14,939 births and 2,746 retired electron markers
in the last measured steps. The raw files occupied 147,575,232 bytes.
All saved leaves, including signed zeros, agreed across revisions.
Each revised run read the earlier raw checkpoint and archive and
repeated the next step. A [separate process](fresh.txt) repeated both
checks on the revised files.

The exact [state, diagnostic and next-step digests](fixtures.tsv)
also agree across revisions on all 54 artifacts and on 30 further
artifacts for two nonuniform cold profiles. All 18 artifacts available
from the six [earlier recombination models](survivors-old.txt) matched
as well. Archive headers carry run metadata and were checked by
restoration. The binary comparisons cover the raw states and reports.

The [compatibility run](compatibility.txt) on Julia 1.13.6 refused the
1.13.5 random-generator state in all 36 electrostatic files and left
the destinations unchanged. This is the documented version guard.
For the prescribed electromagnetic line, plane and box there is no
such generator state. Both the [parent](replay-em-parent.txt) and
the revised code on 1.13.6 restored both forms of every earlier file
and repeated the diagnostics and next steps exactly.

The revised [paired-source study](fresh.txt) passed 3,788 checks.
The temporal orders were 2.001 and 2.000 for rate 2 with one and two
substeps, and 0.973 and 0.974 for rate 3. The mesh exponent was
1.995 ± 0.010 and the particle-noise exponent 0.483 ± 0.038. All
18 charged mixed-threshold controls and all 170 checks of nonzero
paired supply with exact current cancellation also passed. These
prescribed sources do not model electron-impact electromagnetic
ionization.

## Resource observations

The [serial measurements](models.tsv) use the median elapsed time
and minimum allocated bytes of five warm consecutive steps. Other
operations use one warm observation. Ratios divide the candidate
measurement by the parent measurement. For steps, the range across
models was 0.729–1.151 with median 0.968. The largest allocation ratio
was 1.000032. The largest recorded per-model resident high-water marks
were 1,388,670,976 and 1,466,597,376 bytes, including compilation and
preceding cases. One-shot setup exceeded 1.5 for gas, moving warm
cells and mixed atoms. Diagnostics exceeded it for warm cells and
atoms on paths, and reload for elastic scattering. The [original
benchmark](../../ionizing_electrostatic.jl) sets no time threshold.

The [reverse-order repeat](repeated.tsv) starts with the revised
source. Each process checks both readers against the 18 original
models before running seven warm repetitions per model. All 252
measurements reproduced the diagnostics and the next complete state.
The first step after a reload includes preparing new work arrays,
which changes the workload relative to consecutive warm steps.

| Operation | Median ratio over models | Largest ratio of minimum allocated bytes |
| --- | ---: | ---: |
| Setup | 1.018 | 1.00002 |
| Diagnostics | 0.994 | 1.00026 |
| Raw save | 0.930 | 1.01153 |
| Raw restore | 0.922 | 1.00010 |
| Step after restore | 1.026 | 1.00001 |

The peak resident sizes were 1,527,619,584 bytes in the
[parent process](repeat-prior.txt) and 1,488,236,544 in the
[candidate](repeat-after.txt). Six timing medians exceeded 1.5.
Of the initial six, only the diagnostic of atoms on paths crossed
that threshold again. That diagnostic depends on particle history.
The new drift bound applies to closed cold cell validation.

| Model and operation | Parent median ms | Candidate median ms | Ratio |
| --- | ---: | ---: | ---: |
| Atoms setup | 12.056 | 60.044 | 4.980 |
| Atoms on paths setup | 9.992 | 150.651 | 15.077 |
| Atoms on paths diagnostics | 68.383 | 207.518 | 3.035 |
| Moving cells restore | 74.587 | 123.121 | 1.651 |
| Moving cells next step | 39.482 | 81.432 | 2.062 |
| Warm cells next step | 73.560 | 122.610 | 1.667 |

The [follow-up](followup.tsv) repeated 13 trials on the eight models
with at least one flagged operation. It measures setup, restore,
diagnostics and the first step after restore without an intervening
save. All 208 trials across [parent](followup-prior.txt) and
[candidate](followup-after.txt) matched the earlier states,
diagnostics and next steps. All 11 previously flagged comparisons
now fell between 0.619 and 1.313. In particular, the diagnostic for
atoms on paths took 65.80 and 66.06 ms, a ratio of 1.004. Among all 32
comparisons the largest ratio of minimum allocated bytes was 1.00353.

One additional timing crossed 1.5. Diagnostics for moving warm cells
took 91.72 and 152.57 ms, a ratio of 1.663. The corresponding median
collection times were zero and 57.51 ms, with five and seven samples
incurring collections out of 13 respectively. Subtracting collection
within each sample gives medians of 91.35 and 87.82 ms. The decision
uses the full times. This operation handles warm gas and does not
call the new cold-history check. Changes in workload and collection
make attribution uncertain. The broader resource gate remains open.

## Nonuniform cold transport

The 18 published cases include driven or warm transported gas. The
[additional test](quiet.jl) isolates the newly checked history. It
moves a nonuniform closed profile by exactly 1/8 cell per step without
births. Both prescribed stock and cold Maxwellian moments advance
for 48 steps. At steps 3, 6, 12, 24 and 48 the [parent](quiet-parent.txt)
passed 60 checks and the [candidate](quiet-after.txt) passed 150.
The extra checks compare both earlier formats, diagnostics and next
steps. Across all ten snapshots the raw size, wrapped size and
checkpoint summary size were identical. At the final step the
checkpoint summary occupied 7,143,984 bytes for the prescribed gas
and 7,809,448 bytes for the moments, up from 7,080,648 and 7,661,992
at step 3. The reported live heap and resident peak include unrelated
work, compilation, garbage collection and, on the candidate, the extra
restorations. They cannot establish a bound for indefinite evolution.

The [operation ratios](quiet.tsv) include 47 consecutive warm steps
and five observations per diagnostic and file operation. The largest
ratio of median times was 1.095. Three single timings exceeded 1.5
for cold moments. The raw saves at steps 24 and 48 took 1.766 and
2.076 times the respective parent times. Advancing step 40 took
8.646 times as long. All three candidate calls spent 199–215 ms
in collection, with no collection charged to the corresponding
parent calls. The measurements include these pauses.

### Adjacent comparisons for the cold timings

The internal checkpoint record borrows live particle and field arrays
until serialization. The [initial timing driver](saves-early-source.txt)
retained that record while stepping the owner. It then replayed step
40 from an input with particle coordinates and fields already advanced.
[Four comparisons failed](saves.txt). Discard this run for inference
about timing.

In an [isolated probe](held.txt) the arrays that changed were exactly
the species, electric field and density. The borrowed input failed to
repeat step 40. The deep copy and both public file readers all repeated
it. The initial flag in that log also referred to the live arrays and
was printed after advancing. The [revised probe](held-fixed.txt)
freezes both observations before the step and passed all 10 checks.
The first harness also triggered a world-age warning when looking up
the renamed validator. The revised one resolves the name after the
installation expression completes and treats deprecations as errors.

The [revised timing run](saves-fixed.txt) compares the full raw save
against the earlier chain under separate method names. At step 3 the
clock bound is active for both kinds of stock. The two later saves
exercise the original timing outliers at steps 24 and 48. For step 40
the stepping code is identical, so the same-work and doubled-work
controls test it on identical step 39 inputs. Each restore matches
the frozen earlier state before timing starts. The trial uses the
same 11-pair protocol and thresholds as the survivor comparison.

The corrected run passed all 41 state checks and all 14 timing
screens. The largest revised ratio of medians for saving was 1.1002,
the largest median paired ratio was 0.9982 and the largest ratio of
minimum allocated bytes was 0.9964. Identical step 40 work gave
ratios of 1.0084 and 1.0166, and doubling it gave 1.7608 and 1.8934.
The individual measurements across processes remain in the record.
The host briefly ran short of free memory during this run.

## Independent writers and inference

The [writer test](writers.jl) changes the transport opening of a live
source to the reverse history and applies the correct final shift to
that altered history. On [Julia 1.13.5](writers.txt) and
[Julia 1.13.6](writers36.txt), all 16 attempted replacements on each
release left the previous files byte-for-byte intact, released the
source lock and allowed recovery of the original next steps. This
covers both file types and velocity signs for both stocks in Float32
and Float64. All 96 writer assertions and 48 checks of concrete return
inference and motion bounds passed on each release. The inference
checks exercise D1–3, both precisions and clocks with and without a
unique admissible nearest shift. The registered selection of neighboring
particle, electrostatic and paired-source tests passed 7,436 assertions
on both [1.13.5](../reaction_drift_2026_12_29/registry.txt)
and [1.13.6](registry36.txt).

## Independent reaction statistics on one and four threads

The [single-thread](case49-1.txt) and [four-thread](case49-4.txt)
runs passed all 64 original Case 49 checks and produced byte-identical
CSV files. Both [single](case49-1.tsv) and [four-thread](case49-4.tsv)
tables match the [original](../reaction_growth_2026_12_28/case49/49_reaction_statistics.csv)
after normalizing CRLF to LF. Independent Python reconstructions
on [one](score-single.txt) and [four](score-threaded.txt) found maximum
absolute differences of 6.96e-14 in the expected values and 3.09e-13
in the 16 Bernoulli scores. All three measured avalanche balances
were exact. The largest measured statistical error was 2.055
standard errors with 4.5 allowed.

The timed calls including compilation took 121.577 and 61.171 seconds,
respectively. They allocated 21.078 and 21.077 GB and spent 13.51
and 8.88 seconds in collection. The nine independent sections ran in
a threaded loop with separate seeds. This comparison measures that
validation workload. It supplies no estimate of parallel speedup for
one serial ionization step.

## Recombination validation

The [single-call](survivor1.txt) and [four-call](survivor4.txt)
comparisons passed all 18 timing screens each on this binary. For
each of six models, the earlier validation runs against itself, twice
the earlier work, and the revised validation. In 11 adjacent pairs the
order reverses every time. Both the ratio of median times and median
of the paired ratios must exceed 1.5 for doubled work and stay at or
below 1.5 otherwise. All collections count.

| Calls | Largest revised ratio of medians | Largest median paired ratio | Largest allocation ratio |
| ---: | ---: | ---: | ---: |
| 1 | 1.0364 | 1.0813 | 1.01116 |
| 4 | 1.1025 | 1.2244 | 1.01116 |

The [historical misses](../reaction_growth_2026_12_28/residence/histories/controls/README.md)
remain in the record. The two revisions use the earlier inputs from
281dabe9 and the same runtime. The revised validator
reconstructed each earlier checkpoint and preserved its particle IDs.

## Charged tests with evolving fields

The [charged repeat](charged.txt) on Julia 1.13.5 at optimization
level 2 matched [all seven CSV digests](charged-files.tsv) from the
[existing study](../charged_ionization_2026_12_28/README.md).
Its [independent check](charged-score.txt) reproduced the 108 wave
decisions across 512 samples. The electric mode time and mesh powers
were 1.05189 ± 0.05835 and 1.95817 ± 0.00150. The corresponding
noise powers for the field and birth fraction were 0.42828 ± 0.04373
and 0.47602 ± 0.05216. The largest held-out mean error was 0.0053231
against 0.010 allowed.

The same check verified 320 nonlinear slot observations and 8,192
first-passage samples with maximum endpoint error 2.50e-16. The
independent [threshold](threshold-reference.txt) and
[first-passage](passage-reference.txt) references and the
[post-run scores](passage-score.txt) use the original contracts.
The [earlier two differing digests](../charged_ionization_2026_12_28/reductions/README.md)
at optimization level 1 still qualify comparisons made with that flag.
