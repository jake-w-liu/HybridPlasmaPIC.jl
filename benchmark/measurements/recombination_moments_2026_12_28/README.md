# Exact moments of recombining pairs

For electron and ion velocities u and v, each pair of debit w contributes
w mₑ u + w mᵢ v to neutral momentum. Its neutral kinetic energy is
w |mₑ u + mᵢ v|² / (2(mₑ + mᵢ)). Accumulating the weighted dot products
u·u, u·v and v·v before applying masses avoids a rational division per
pair. The existing exact binary accumulators retain cancellation and
the exact fallback for extreme products. For fewer than 16 events the
solver keeps the direct rational calculation. Replay also accumulates
the initial signed marker weights in one exact sum.

[The plan](contract.md) targets a 25% reduction in save and restore
bytes for `atoms`. This comparison isolates the two summation changes
on the solver at `26fcd4cc`. Other new checkpoint checks have separate
costs. Julia 1.13.5 ran with one Julia thread and one BLAS thread on
a shared Intel Core Ultra 7 265K. The [tests](mom81check.txt) include
an independent per-event calculation for both precisions, very
different masses, subnormal and near-overflow inputs, cancelling
momenta, malformed records, and reversed order.

## Complete runs

The [paired runs](paired.tsv) measured setup, five warm whole steps,
diagnostics, raw save and load, file size and peak resident memory.
Step time is the median and allocation is the minimum. The last two
columns are minimum bytes over [31 further samples](repeat.tsv)
using identical checkpoint inputs. MB denotes 10⁶ bytes. Each pair
shows parent then candidate.

| Case | Step ms | Step MB | Save MB | Load MB |
| --- | ---: | ---: | ---: | ---: |
| equal_pairs | 23.94 → 16.27 | 11.44 → 5.17 | 51.44 → 6.88 | 61.44 → 16.89 |
| unequal_pairs | 25.38 → 17.08 | 14.97 → 5.23 | 144.39 → 22.46 | 162.21 → 40.29 |
| atoms | 23.94 → 16.80 | 15.09 → 5.35 | 185.60 → 63.68 | 191.27 → 69.35 |
| mixed_atoms | 54.33 → 46.57 | 19.19 → 11.02 | 185.49 → 77.70 | 187.68 → 80.94 |
| atoms_in_cells | 52.69 → 51.21 | 22.47 → 14.30 | 186.20 → 79.56 | 188.42 → 81.78 |
| atoms_on_paths | 80.64 → 67.83 | 27.64 → 19.48 | 376.48 → 271.02 | 381.77 → 275.26 |

On `atoms` save and load allocations fell by 65.7% and 63.7%.
Median save and load times fell from 258.71 and 418.27 ms to 123.75
and 110.57 ms. File lengths stayed equal. The largest process peak
during the whole workloads fell from 1,671,786,496 to 1,481,981,952
bytes. In the 31-sample restart processes the peaks were 2,102,132,736
and 2,024,247,296 bytes.

The first run exceeded the 1.5× time screen at setup for `atoms` and
at diagnosis for `equal_pairs`, `atoms` and `mixed_atoms`. We kept those
samples and [repeated both operations](services.tsv) 31 times per case.
The largest ratios fell to 1.114 and 1.132. Timing varies on this
machine. The raw measurements preserve compilation and GC effects.

The two processes compared saved states, diagnostics and following
steps without numerical tolerances. Each build replayed its own raw
and archived checkpoints and the candidate also [replayed the parent](m81cross.txt).
All six cases passed. The histories include both deletion and new births
for the three product reuse policies.

## Reproduction

From each checkout run [the benchmark](../../ionizing_electrostatic.jl)
with `measure`, an empty output directory named `before` or `after`,
then the six case names in table order. Give `replay` the same
arguments in fresh processes. Put both directories under a common
parent and run [services.jl](services.jl) with the `replay` arguments
for `before`. [repeat.jl](repeat.jl) takes the same arguments with
the corresponding [1291924a inputs](../ionization_history_2026_12_27/README.md#reproduction).
Both scripts require the benchmark sources in the same relative locations
for each revision. The runs used `--startup-file=no --threads=1 -O2
--heap-size-hint=2700M`. File names beginning with `m81before` and
`m81after` identify the parent and candidate logs.

## Compiler analysis

[Tests 5/8 at `1aab6da7`](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/52204853432/job/161436788542)
reported a possible call to `_add_product!` with a rational
accumulator. Branching on the accumulator itself narrows the type
at that call. The summation and exact fallback are unchanged. The
[local JET run](jet83run.txt) on Julia 1.13.5 with JET 0.13.7 had zero
package reports and 84 external reports against the original cap of
86. All [558 recombination tests](jet83recomb.txt) passed.
