# Follow-up to the 18-case comparison

Keep all earlier time and memory ratios. The screen at 1.5 is unchanged.
Run 31 additional timed setups and diagnoses for each case after one
warmup. Also repeat raw loads for cells, warm_cells and elastic in these
processes. Use the same parent inputs, order, heap hint, one thread and
-O2. Run the current solver with the type restriction at b4be6f98,
then the parent at 1291924a. Retain median times, minimum allocations,
GC and high water marks. Compare the saved state, diagnostics and
following state with the baseline for all 18 cases independent of timing.
