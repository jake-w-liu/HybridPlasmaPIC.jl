# Follow-up to the complete eighteen-model comparison

The initial runs sampled setup, diagnostics, save and restore once.
Every model with any time ratio above 1.5 in those samples is
included here. Those models are none, finite_mass, elastic_gas,
atoms_in_cells and table. Keep the first results regardless of the repeat.

Use two fresh Julia processes with identical flags and workload
inputs, separate test environments and separate output directories.
Each process first completes two warm cycles per model. Alternate
which process goes first for 13 pairs, waiting outside the measured
interval. Include GC. Measure setup, load of the earlier file,
diagnostics, save and one subsequent step on each of the two
revisions. Check all saved values, diagnostics and advanced values
against the original files on every cycle. Check for a run failure
before reading any cost results.

Report all times and allocated bytes for both revisions. Flag a
time or allocation if either the ratio of medians or median of the
paired ratios exceeds 1.5. Also report that comparison on the sum
of the five measured operations. Record the maximum process RSS.
The previous tighter limits on individual kernels continue to apply.

Use the original reaction solver before the residence addition and the full residence correction at bfb53385.
