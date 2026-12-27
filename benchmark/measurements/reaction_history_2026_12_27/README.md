# Reaction history and restart checks

The [ionizing electrostatic owner](../../../docs/IONIZING_ELECTROSTATIC.md#restart)
accepts variable positive intervals and commits births after removals.
During a step each surviving electron may ionize once. The newborns
follow the selected primaries in storage order and retain their weights.

## Failure controls

The [prior records](checks.txt) show these cases loaded and advanced.

* A seed electron produced one pair on each of two steps and none on
  the third. Changing the completed count to two assigned both births
  to the first interval. A separate file put two unequal-recombination
  births of the same weight in a step with only one such primary.
* Two seeds of weights 1 and 2 produced two pairs in the first step.
  Changing both populations' birth weights to 0.5 and 2.5 preserved
  charge and the total debit but left no possible primaries. Reversing
  the weights to 2 and 1 preserved the available counts but violated
  the primary order. Both variants advanced with and without an
  explicit recombination history.
* Two resolved intervals of at least `2floatmin(Float64)` cannot end
  at `3floatmin(Float64)`. The solver still accepts the represented
  sum of `2^-60` and 1, which rounds to 1.
* In a neutral four-cell box the last step created no pairs. Setting
  one longitudinal electric value to 200 changed an electron's next
  longitudinal velocity from 0 to −25 at interval 1/8. The ionizing
  checkpoint now checks a private deposition and Poisson solve. The
  stand-alone electrostatic API keeps its earlier restore semantics.
* Two recombinations produced ballistic atoms of equal weight with
  transverse velocities +1 and −1. Reversing both the removal events
  and the corresponding origins retained the charges and receipts but
  changed the next newborn ion's transverse velocity from −1 to +1.
  The check now follows electron slots in each step. It preserves their
  relative order through compaction, even for unsorted seed IDs and
  surviving residuals.

The [source tests](../../../test/integrators/ionizing_electrostatic.jl)
and [recombination tests](../../../test/integrators/ionizing_es_recombination.jl)
exercise rejected restores and preservation of earlier destination files
on rejected writes. With no recombination, a greedy scan partitions earlier
weights into the shortest possible sequence of batches. For a given
opening population, the earliest matching primary leaves every later
primary available. Taking the largest possible batch only adds primaries
to the next interval. The [independent check](verify.jl) instead enumerates
all subsets of primaries for one to three seeds, two possible weights, zero
to five earlier births and zero to three preceding intervals. All 3,528
comparisons agreed, including 894 realizable and 2,634 impossible records.

For unequal recombination the recorded event steps determine the order.
Each removal updates the available weight counts. A mixed batch also
scans the surviving rows in order. That scan can visit all earlier IDs
for each mixed batch. The production benchmark's reionizing populations
have a single weight, so its cost does not measure that worst case.

## Clock records and alternate transforms

Two follow-up probes changed the opening time of a scheduled Maxwellian
feed to the smallest positive subnormal and shifted both exact time sums
of a cold cell reservoir together. Delayed feed and a constant drain
left their respective receipts unchanged. Four altered files loaded and
advanced before the clock checks. The same four were refused afterward
and each unaltered control advanced. The [logs](checks.txt) record the
offsets in units of the smallest subnormal. For a resolved interval the
smallest spacing is two such units. Even an offset of two units at a
public time of 1/4 can be impossible for a sum of just two steps.

To check two intervals, take the largest float no greater than the exact
sum minus `2floatmin(T)`. If there was a split into valid intervals
`a ≥ b`, the selected value is at least `a`. Their difference is an
integer multiple of the spacing at `b`, so the smaller positive remainder
must also be representable. A separate probe used Xoshiro seed 911
and 32,768 pairs per precision, drawing uniformly from the integer
encodings of `2floatmin(T)` through `floatmax(T)`. All 65,535 finite
sums were accepted. Earlier intervals beyond that pair have only an
aggregate clock bound.

The [alternate-plan check](verify.jl) used a 64 × 9 periodic PCS grid,
64 markers per species and intervals 1/128, 1/64 and 1/32. The prior
build wrote a raw checkpoint and an archive with FFTW SIMD disabled.
Both precisions produced 63 pairs, including 33 on the last step.
The default plan's private field differed from the stored field by
3.7253 × 10⁻⁹ in Float32 and 6.9389 × 10⁻¹⁸ in Float64. Both formats
restored all stored values exactly and agreed after another 1/256
with the default plan.

## Charged single-mode control

[The four-node test](charged.jl) starts a unit-weight electron and ion
at 0 and 1/2 in a periodic unit box. The charges are −1 and +1 and
the masses are 1 and 4. With velocities +1 and −1, both start at
zeros of the field produced by the charge mode `−4cos(2πx)`. After
an interval of 1/8 the two seeds are at 1/8 and 3/8. CIC deposition
halves the charge amplitude. The new pair adds zero net charge, so
the field is `−sin(2πx)/π`. Linear interpolation at the birth point
gives `−1/(2π)`. The electron and ion half-step velocities must be
`−1/(32π)` and `1/(128π)`. The next kick reverses both signs and
changes the original ion's velocity to `−1 − 1/(64π)`.

Swapping the field on nodes three and four preserves its mean, energy
and the newborn velocities. In the earlier build the swap left the
original ion's velocity at −1 on the next step. Run `charged.jl prior`
and `charged.jl current` to compare both precisions under the respective
builds. The unaltered raw and archive tests use an absolute limit of
`64eps(T)` for the field and velocities. The [largest errors](checks.txt)
in the next kick were 5.81 × 10⁻⁸ for Float32 and 2.23 × 10⁻¹⁶ for
Float64, rounded up. Both precisions rejected the swap on the final
build.

## Reproduction

The [pre-edit contract](contract.txt) and [file hashes](sources.txt)
identify the measured sources. Both runs used Windows 11 build 26300,
an Intel Core Ultra 7 265K, Julia 1.13.5, FFTW.jl 1.10.0 and
SpectralOperators.jl 0.1.10, with one Julia thread and one FFTW thread.
The earlier source was copied from the working tree at `70d64be6`.
Concurrent edits elsewhere included CUDA and pencil code. The serial
benchmark loads neither extension. The runs used the same package
versions in separate environments pointing to the respective sources.
The 18 cases in [paired.tsv](paired.tsv) give the argument order.

Use a separate empty directory with `prior` and `current` subdirectories.
Start a new Julia process with `--startup-file=no --threads=1` for each
operation. In each environment run
[the benchmark](../../ionizing_electrostatic.jl) with `measure`, the
corresponding subdirectory and the 18 case names. Repeat with `replay`.
Run `verify.jl prior <directory>` and `verify.jl current <directory>`
in the respective environments for the alternate FFT plan and cross-build
comparison.

The [replay records](replay.txt) cover each build's raw checkpoints and
archives, the cross-build comparison and the separate field timings.
The 18 saved states, 18 diagnostics and 18 next steps matched across
builds. [Case 49](../../../validation/49_reaction_statistics/README.md)
passed all [64 tests](reactions.tsv) on the earlier and later code.
The two result CSVs had the same SHA-256 digest
`86e1aa85ae0b84130216be798e44627dc57a57089e199f0a1fcefaef8ca097d0`.
That reference uses negligible electric forces. It tests the reaction
laws separately from the charged-grid continuation.

For tests add `-O0 --check-bounds=yes` and run `test/runtests.jl` with
`particles/ionization_bounds particles/collisions integrators/ionizing models/paired_empic`.
The [serial checks](checks.txt) passed 4,844 before, 4,876 with field
and birth validation and 4,910 with all clock and donor checks. The last
build loaded all 18 earlier raw checkpoints and archives into fresh
models and repeated every diagnostic and next step exactly.
The `mpi/transport` run passed 125 checks using MPI.jl 0.20.29 on four
local CPU ranks. It migrated shared and per-species IDs from serially
generated pairs. This tests migration of those rows. Reaction execution
itself remained serial.

## Resource comparison

[Prior](prior.txt) and [candidate](current.txt) used 65,536 markers per
species on 1,024 cells, interval 1/256 and Xoshiro seeds 1 through 4.
This first pair measured the birth and field checks in `8b304727`.
The following repeat includes the clock and donor changes in
`4a98ba42` and `91b32901`.
For each case the [paired table](paired.tsv) uses the median time and
minimum allocated bytes from five warm steps, one warm setup, diagnostic,
raw save and raw restore, and cumulative peak resident bytes including
compilation and previous cases.

The candidate to prior step ratios ranged from 0.901 to 1.170 with a
median of 1.016. Minimum step allocations differed by less than 0.01%.
Raw file sizes were unchanged. The process peaks were 1,681,158,144
and 1,820,565,504 bytes. The 1.5× screening threshold flagged two setups,
two diagnostics, eight saves and five restores. Median ratios across the
18 cases were 1.060, 1.022, 1.339 and 1.148 respectively. The largest
save ratio was 3.946 for cell stocks and the largest restore ratio was
7.223 for streams. The machine ran other jobs during both measurements.
In nine additional evaluations per checkpoint the median cost of the
private field check was 1.082 to 4.370 ms. Its minimum allocation was
12,624 bytes for each model.

## Reverse-order repeat

[The repeat](repeat.jl) takes the same `replay` arguments as the benchmark.
Use the original checkpoint directory for both environments, with the
current build first. After checking the two restart formats on all 18
models, it measures a new model, a raw save, a restore into that model,
diagnostics and the first step after restart. This last step includes
preparing fresh work arrays. The primary comparison above measures
consecutive warm steps.

One sample per model warms the complete operation. Seven more samples
per model contribute to the [summary](repeat-summary.tsv), using each
median time and lowest allocated bytes. The [current](repeat-current.tsv)
and [prior](repeat-prior.tsv) samples retain individual times and
cumulative resident peaks. Every sample must match the earlier
diagnostics and the complete next state.

All 252 measured samples passed those value checks. Across the 18
models the median ratios of current to earlier times were 0.943 for
setup, 0.962 for diagnostics, 0.883 for save, 1.021 for restore and
0.905 for the next step. The peak rose from 1,949,347,840 to
2,510,934,016 bytes. File sizes were identical and no minimum allocation
increased by more than 7.6%.

Two restore medians exceeded 1.5×. The combined column below uses the
median of the per-sample sums of save and restore time. In the local
atom model the two operations changed in opposite directions.

| Model | Restore ms, prior → current | Ratio | Combined ms, prior → current |
|---|---:|---:|---:|
| Moving gas | 11.43 → 17.54 | 1.534 | 30.20 → 35.62 |
| Cell-local atoms | 184.05 → 351.99 | 1.912 | 624.03 → 581.52 |

[The isolated restore probe](loads.jl) takes the same `replay`
arguments restricted to `gas atoms_in_cells`. Both builds restore the
earlier raw files into freshly constructed models. After a warm-up,
31 samples record individual restore times, time in garbage collection,
allocation and peak resident size. The last sample repeats the diagnostic
and next-state checks.

| Model | Restore ms, prior → current | Ratio | GC ms, prior → current | Restore less GC ms, prior → current |
|---|---:|---:|---:|---:|
| Moving gas | 15.58 → 14.54 | 0.933 | 4.04 → 1.64 | 12.05 → 13.07 |
| Cell-local atoms | 292.27 → 313.69 | 1.073 | 69.34 → 78.41 | 223.94 → 228.44 |

The [prior](loads-prior.tsv) and [current](loads-current.tsv) columns
give medians. The last column takes the median after subtracting GC
time within each sample. Neither 1.5× flag recurred in this experiment.
The probe changed the operation mix and both runs shared a busy host.
The results leave uncertainty about performance under sustained
checkpointing and about peak memory across different job mixes.
