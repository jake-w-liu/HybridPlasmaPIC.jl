# Ray replay and exact nearest-node selection

The [cost breakdown](costs.txt) attributes 66.65 MB of an
eight-cell raw write to ray replay, including 58.39 MB in
the trace. The endpoint ion kick used 23.50 MB. These operations
are required to reject a corrupted record.

The Solovev flux routine has four possible derivative orders
with different return types. Dispatch on the validated order
lets the magnetic geometry obtain all third derivatives without
boxing intermediate values. For a warm ion release only the
larger of the two CIC weights matters on each axis. With ordinary
rounding and gradual underflow, compare the two distances, using
the exact subtraction residuals when the rounded distances tie.
Equal exact distances choose the lower coordinate, even at a
periodic seam. The rational calculation still supplies full
weights and the fallback for other rounding modes. No record
validation was removed.

## Measurements

The [planned four runs](plan.txt) used separate processes on
the shared Windows Core Ultra 7 265K in order [A1](A1.txt),
[B1](B1.txt), [B2](B2.txt), [A2](A2.txt). A uses `801f77c6`
with the pressure and lineage changes published by `7a1be2ef`.
B adds only the geometry and grouping changes. Each pair
alternates raw and archive ordering. Times include garbage
collection. The [first pair](summary1.txt), [second pair](summary2.txt)
and [pooled output](summary.txt) include allocation, cycle
counts, ranges, file sizes and both ratio measures.

| Profile | Samples per arm and format | Raw ms, A → B | Archive ms, A → B | Raw MB, A → B | Archive MB, A → B |
| --- | ---: | ---: | ---: | ---: | ---: |
| Eight cells, ion | 12 | 202.89 → 105.90 | 212.64 → 105.99 | 127.02 → 72.61 | 128.84 → 74.43 |
| Eight cells, both receivers | 12 | 218.96 → 121.45 | 221.58 → 136.94 | 140.05 → 85.79 | 142.08 → 87.82 |
| Two cells, midpoint | 12 | 120.84 → 32.54 | 127.56 → 34.43 | 78.89 → 30.73 | 79.15 → 30.98 |
| Sixteen cells, ion | 8 | 458.56 → 244.71 | 480.48 → 263.40 | 237.04 → 142.37 | 242.04 → 147.37 |

Timings and allocations are medians of the warmed samples. All four writers
passed 460 assertions in total. File sizes matched. Peak process
memory including compilation increased from 1.141–1.143 GB to
1.253–1.260 GB. The separate [affinity runs](../../affinity/README.md)
and [longer comparison](../plan.md) have their own controls.

## Verification

The [independent rational checks](fresh.txt) passed 96,050
assertions. Rounded distances alone gave 41 wrong choices in
Float32 and six in Float64. The same run passed 280 fresh
continuation and rejection assertions including simultaneous
edits to public and committed histories. The [production run](production.txt)
passed 2,672 package tests, 847 SI and coupled checks and three
whole-trace checks against the old writer. The [parent run](r372regression.txt)
used `9440be98` with the change and passed 4,139 tests including
the annular hybrid, material walls, restart and both receivers.
A [separate scientific run](r372science.txt) passed 1,620 checks.
The first package invocation misspelled the wall test path and exited
before running tests. The corrected selection is below.

## Reproduction

Copy these Julia drivers together to a writable scratch directory.
They write checkpoints and traces beside the scripts. Run from the
package root with a pinned project for each source. Use Julia
1.13.5, `--startup-file=no --compiled-modules=existing --threads=1
--gcthreads=1 --check-bounds=yes -O1 --heap-size-hint=1G` and
one BLAS, MKL and OpenMP thread. The timing driver reads the
Windows thread cycle counter. Run each command in its own process.

1. In A run [breakdown.jl](breakdown.jl) with `8 2 16`, then
   [profile2.jl](profile2.jl). The [profile](profile2.txt) uses
   antenna focusing, omitted in a first exploratory call that
   raised a method error.
2. Run [paired.jl](paired.jl) with the single labels A1, B1, B2
   and A2 in order, changing source as above. Save the logs with
   those names and a txt extension. Run `python -B summary.py 1 2`
   beside them. Pass just 1 or 2 for an individual pair.
3. In B run [fresh.jl](fresh.jl), then [production.jl](production.jl)
   with `raycon models/toroidal_annulus_ion_rf models/toroidal_annulus_walls`.
   To reproduce the parent suite use `test/runtests.jl raycon
   models/toroidal_annulus_hybrid models/toroidal_annulus_ion_rf
   models/toroidal_annulus_walls electrons/annulus_rf_heating`.
