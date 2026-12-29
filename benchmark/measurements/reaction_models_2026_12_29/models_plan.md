# Resource checks at model scale

The published serial benchmark times five warm steps and one warm setup,
diagnosis, save and load. It has no pass condition on time. Compare
all 18 models, use its median step time and minimum step allocation
and report every one-shot ratio above 1.5. Compare all saved leaves,
including the reports and next steps. Verify raw and wrapped restarts on
the earlier files and then in a fresh process on the replacement files.

Six parent-to-candidate one-shot times exceeded 1.5. To test persistence,
reverse the revision order and run the existing
`reaction_history_2026_12_27/repeat.jl` on the same 18 earlier files in
each process. Preserve all seven warm samples and include GC pauses.
Compare medians of elapsed times and minima of allocations for each
model and operation. Publish any ratio above 1.5. The step in this test
follows a reload. It is a different measurement from a continuous step.
The original observations stay in the record even if none repeat.

These 18 models lack a nonuniform, closed, cold, steadily transported
stock. Run 48 complete steps with that profile for both prescribed
stock and cold Maxwellian moments, with no births. At steps 3, 6, 12,
24 and 48, also count bytes for the checkpoint state, raw file, archive,
save, load, total live heap after collection and process peak. Keep
individual observations as well as ratios across both revisions.
Check both file types, continuation states, and restored diagnostics
exactly. No exclusions, no timing thresholds chosen from these samples.

Keep the earlier survivor protocol of same, doubled and changed work,
11 adjacent pairs, alternating order, full GC payments and both timing
statistics. Use both the single call and four-call batch. Doubled work
must exceed 1.5 on both ratios. All other screens must stay at or
below that value. Report all misses and retain all earlier results.

Run the existing 64 scientific checks of Case 49 with one and four
Julia threads in a single process, one BLAS and one FFTW thread.
Re-score both tables with the existing Python checker. Compare every
row with the established table. Time includes compilation. No speedup
or parallel evolution requirement follows from this harness.


The 48-step test yielded three individual bath timing ratios above 1.5.
Repeat the two full raw saves at steps 24 and 48 and add the two active
fractional clock checks at step 3 for both kinds of stock. As in the
existing survivor protocol, install the earlier save and validation
chain under distinct names within the revised Julia process. Require
unchanged output states before and after timing. For the outlying
step 40 the stepping code does not call either revised function.
Use identical stepping on both sides as a same-work and doubled-work
control, with every step starting at the same saved step 39 state.
Retain all 11 pairs and both statistics with the same 1.5 cutoffs.

In the 18-model reverse-order repeat one original flag persisted and
five new medians exceeded 1.5. To expose collection costs, repeat the
earlier and revised builds in the initial order on the union of the
11 flagged model-operation pairs. Use one warm sample followed by
13 trials of setup, raw load, diagnosis and the first step after load.
Leave out the intervening save. Require the same states and reports
and retain allocations, all pauses and individual results. Report
ratios of median times and minimum allocation for the 11 named pairs
and list any other observations above 1.5. The three workloads are
different operation mixes. Preserve all earlier classifications.
