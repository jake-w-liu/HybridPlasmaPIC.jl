# Ionization restart controls

Julia 1.13.5 ran on one CPU thread with bounds checks at `4485f25f`
plus the three history changes. The four [ionization test groups](a66int.txt)
passed 3,082 assertions. They include changed aggregate impact momenta,
premature removals, reversed event order and inconsistent early exhaust.
Each failure must preserve the destination.

The [forward enumeration](ordering.jl) allocates every feasible batch
of removals and births over one to four prior steps with one or two seed
electrons, zero to three births and up to three removals. For each case
it fixes the latest batch size and tries the possible earlier schedules.
It agreed with the backward test in [32,299 admissible and 36,085
inadmissible cases](a66ord.txt).

A separate writer using the sources at `1291924a` produced ten histories.
Each combines one of five reaction models with two or nine intervals.
A [reader](a66hist.txt) recovered the stored state and agreed on the
following, longer interval from both raw files and archives. The
40 comparisons include particle, field and source records.

From the project root, use an environment pointing at the older revision
for the save command and the updated package for the other two. Use the
same existing, empty scratch directory for the save and read pair.
Use a fresh process for each command. The writer used an earlier copy
of the script with the destination directory fixed.

```text
julia --startup-file=no -t1 -O0 --check-bounds=yes benchmark/measurements/ionization_history_2026_12_27/ordering.jl
julia --startup-file=no -t1 -O0 --check-bounds=yes benchmark/measurements/ionization_history_2026_12_27/replay.jl save SCRATCH
julia --startup-file=no -t1 -O0 --check-bounds=yes benchmark/measurements/ionization_history_2026_12_27/replay.jl read SCRATCH
```

## Ionization history, exact replay and migration

The parent is `1291924a`. The first comparison uses `683c2dfb`.
The second uses the reaction source at `69c9c69b`, built on
`c0f0c9f0` with the threshold and earlier-recoil repairs.
The shared Windows workstation ran Julia 1.13.5 on an Intel Core
Ultra 7 265K with one Julia thread and one BLAS thread.

[Parent](histpairpriorcase.txt), [first](histpaircurrentcase.txt)
and [second](hist72case.txt) runs passed all 64 case 49 checks.
The [metrics](reactions.tsv) are identical across builds. Restoring
commas gives SHA-256
`86e1aa85ae0b84130216be798e44627dc57a57089e199f0a1fcefaef8ca097d0`.
All 18 raw and archive cases repeated the next physical state.
The [first](histpaircurrentverify.txt) and [second](hist72verify.txt)
comparisons matched every serialized value, diagnostic and following
step of the parent. Each tested 3,528 possible primary histories, of
which 894 were valid. Raw and archived NO_SIMD to default-plan restores
retained saved bits and the next step at both precisions.

### Timings

The [first](paired.tsv) and [second](fixed.tsv) comparisons
measure a warm setup, five time steps, diagnostics, raw save and raw
restore. The tables include running peak memory and checkpoint size.
The step statistic is median time and minimum allocated bytes.
Across the 18 cases the median ratios of candidate to parent step time
were 0.927 and 0.870. The largest were 1.055 and 1.259. Step bytes
changed by less than 0.02% and checkpoint lengths were identical.
Shared machine load prevents a speed claim.

The 1.5× screen flagged one setup, three diagnostics, two saves
and one restore in the first comparison. It flagged three saves and
one restore in the second. The seven-sample [first](repeat.tsv) and
[second](fixed-repeat.tsv) repeats still flagged one and two saves
respectively, plus two restores each. The [next plan](contract.txt)
kept all cases and the same review threshold. The [31-sample first](isolated.tsv)
and [second](fixed-isolated.tsv) trials used identical inputs
and a separate warmup.

| Case | Median ms for save and load together, parent | First | Second | Individual ratios above 1.5 |
| --- | ---: | ---: | ---: | --- |
| atoms | 666.09 | 658.37 | 649.18 | save 1.91 and 1.88 |
| mixed_atoms | 630.35 | 637.89 | 683.66 | first load 2.19 |
| atoms_in_cells | 631.50 | 618.34 | 650.47 | second load 1.89 |

These totals take the median of the paired durations. They retain
the individual flags. Garbage collection moved between operations.
For `atoms` it ran in 9 parent saves and 21 parent restores.
It ran in every candidate save and no candidate restore. The large
allocation cost of recombination replay warranted further work.

### Migration after serial reaction steps

[Two, four and eight MPI ranks](migration.txt) each passed 147
checks per rank with MPI.jl 0.20.29 and Microsoft MPI. Serial reactions
created pairs, then removed seed electrons and newborn ions. The second
step after either restart matched an uninterrupted trajectory. Paired
EMPIC also repeated growth in shared and per-species namespaces. Each
population started on one rank and crossed the real MPI transport.
Each rank compared all received IDs, tags, weights, coordinates and
velocities with a sorted reference. These are serial-source exports.
The reaction step itself ran locally.

### Reproduction

Use separate environments resolving the relevant checkouts. Follow the
[earlier study](../reaction_history_2026_12_27/README.md) with its
`verify.jl` and `repeat.jl`. Use each directory in a fresh pair
named `prior` and `current` under a common root. Supply the following
names in order to `benchmark/ionizing_electrostatic.jl` for both
`measure` and `replay`. Give `isolated.jl` the same replay command with
the parent directory as input. The logs named `histpairprior`,
`histpaircurrent` and `hist72` correspond to the three builds above.
`isolatedfixed.txt` is the second candidate.

```text
none gas unequal_pairs mixed_atoms atoms_in_cells atoms_on_paths moving_cells moving_warm_cells equal_pairs finite_mass warm_gas streams table warm_cells cells elastic elastic_gas atoms
```

Run `migration.jl` as a test file through the MPI test harness with
2, 4 and 8 processes on one node. The harness supplies the shared
test helpers and MPI initialization.
