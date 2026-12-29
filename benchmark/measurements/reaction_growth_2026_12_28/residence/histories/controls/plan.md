# Single-call survivor controls on the integrated reader

Repeat the original single-call study with the original six
inputs from 281dabe9 and the same earlier validators. Run the
one-call test on 1b13163c, then on the reader after the separate
cell transport budgets. Keep the added feedback, assignment and
whole-record equality checks on the current reader. Use the
existing 11 pairs per comparison, alternating launch order.
Measure one validation against itself, against two validations
and against one revised validation. Include garbage collection,
time and allocated bytes. Neither median time statistic may
exceed 1.5 for identical or changed validation and both must
exceed 1.5 for doubled work. Report each result, including
controls that fail. Repeat the four-call study on the integrated
reader as a separate comparison. Prior timing misses stay visible.

This is a partial cost test. Independently check migration, all
18 solvers, unchanged restart, and long-time resource growth.
