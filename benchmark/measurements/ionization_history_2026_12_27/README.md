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
