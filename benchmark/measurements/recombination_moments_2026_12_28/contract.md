# Recombination measurement plan

Before changing the sums, freeze the six production-size recombination
setups in `benchmark/ionizing_electrostatic.jl` on the P36 implementation
at `26fcd4cc`. The [first measurements](../ionization_history_2026_12_27/README.md)
show 185.6 MB per raw save for `atoms` and 191.3 MB per load. A sampled
allocation profile on the same input identifies seed charge, product
momentum and kinetic moments in history replay.

Require identical physical state, receipts, RNG and next steps for
new and old raw and archived states. Compare exact rational sums
independently for both precisions, including disparate masses, weights,
subnormals, cancellation, empty batches and boundary lengths. Check that
nonfinite values and inconsistent histories still reject. No tolerance
changes. Keep the small-batch path when the batch cannot amortize scratch.

Use one Julia and one BLAS thread. Record setup and diagnostics, five
warmed steps, file size, raw save and load and the running process peak
for all six cases. In separate runs replay each frozen raw and archived
state. Repeat raw save and restore 31 times after a warmup from the same
1291924a inputs. Record elapsed time, GC, bytes and peak. Inspect all
elapsed ratios above 1.5 and any increase in step bytes or peak. The
target is at least a 25% reduction in minimum save and restore bytes
for `atoms`, without a whole-step or peak memory regression.
