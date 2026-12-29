# Thermal target velocity near a cancelling drift

For a vector of normal draws z, choose the negative of the rounded
product 1.5 z as the drift. Repeating the rounded multiplication gives
a stationary target. Forming the sum as a rational number before the
final rounding leaves a nonzero velocity for 3,912 Float32 and 3,925
Float64 vectors among 4,096 seeds per type. These are constructed cases.
They do not estimate the frequency in a physical bath.

The [old sampler](r417old.txt) lost all 7,837 residuals. With seed 1 a
primary at rest missed a certain collision while a primary moving with
the target ionized. Both failures affected global and cell baths in
both precisions. They changed the draw count and next ID. The [new
sampler](r417new.txt) matches all velocity, event and RNG controls.
Near cancellation it uses a fused operation and records a new policy
only when the batch contains a changed sample.

* [History checks](recovery.jl) passed 172 assertions. Earlier
  receipts replay the original arithmetic. Subsequent steps use the
  improved calculation.
* [Schema checks](schematest.txt) passed 330 assertions on hits,
  misses, restore, zero and positive steps across 19–24, 35–40,
  53–60 and nested 4–5. [Exhausted IDs](r425edge.txt) passed 56
  including repeated failure and a damaged archive.
* The [final eight suites](r425all.txt) passed 6,663 checks. The
  [collision and migration suites](r420more.txt) passed 944 with
  overlapping collision tests. Earlier runs [before](r417cases.txt)
  and [after](neighbor2.txt) the ten direct collision checks and
  [independent exhaustion controls](extras.txt) are retained. The
  earlier formatting miss concerned a guard line, subsequently reflowed.

## Ordinary inputs

The [plan](resource-plan.md) compares [control](control.txt) and
[candidate](candidate.txt) at 65,536 markers per sign and 1,024 cells.
After warmup, the median of five step times changed by factors 1.000
for warm gas, 1.083 for warm cells, 0.848 for moving warm cells and
1.074 for elastic gas. Diagnostics, setup and each IO operation have
one sample per case. The [28 comparisons](metrics.tsv) use minimum
step allocation. The [maximum ratios](verified.txt) were 1.345 for
time and 1.012 for allocation. Peak RSS with compilation rose from
1,319,944,192 to 1,377,939,456 bytes. The [fresh reader](repeat.txt)
continued raw and archive files from both builds. All state, diagnostic
and next-step leaves agreed across builds. This shared-host comparison
leaves earlier transport and long-history flags open.

## Reproduction

Use Julia 1.13.5 with one Julia, BLAS and FFTW thread, startup disabled,
-O1 and bounds checks in the package test environment. Run from the
package root by absolute path. The local control used `b9ddb6db`
and the candidate `58ac6c6d` with the change. Resource and schema
checks used `950be543` with and without the patch.

1. Run [maxwell.jl](maxwell.jl) with `OUT old` on the control.
   Run [recovery.jl](recovery.jl) with `OUT new` on the candidate.
   Keep [startup.jl](startup.jl) beside both.
2. Run [schema.jl](schema.jl) without arguments and
   [exhaustion.jl](exhaustion.jl) with `OUT` on the candidate.
3. Run [budget.jl](budget.jl) with `control OUT`, then
   `candidate OUT` and `repeat OUT` in separate processes with
   a 1,500 MB heap hint. The saved driver accepts the output directory
   as an argument. [verify.py](verify.py) checks the results against
   the raw logs, including file lengths and GC times.
