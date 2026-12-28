# Distributed charge normalization and stencil products

The [two-rank profiles](../README.md) identified exact arithmetic in
both the source transform and the stencil products. A unit FFT scale
requires only one correctly rounded subtraction. With gradual underflow
both operands are multiples of the minimum subnormal, so even the
smallest nonzero difference survives. Canonicalize an exact zero and
keep the range check. The exact rational route still handles other
scales and arithmetic modes. In the separate exact deposition loop a
private GMP integer now holds each successive shape factor when a
native C long cannot hold it. It never aliases an output component.

Run [rounding.jl](rounding.jl) from the source checkout in a project
including MPI, PencilArrays, PencilFFTs and HybridPlasmaPIC. Both
precisions were checked against rational differences of random
finite bit patterns, subnormal neighbors and ties around powers of
two at scales 1, 1.25 and 3. The [369,201 decisions](delta134round.txt)
include 21 required refusals. [All 870 serial tests](delta131mom.txt)
in coupling/moments passed. New short-axis CIC tests reconstruct the
four exact components using the represented weights. On four ranks,
mpi/pencil_empic passed 1,285 checks including cancellation, lost range
and overflow. The implicit MPI tests passed [1,235](mpi2.txt),
[2,267](mpi4.txt) and [4,331](mpi8.txt) checks across ranks.

## Matched timing

Repeat the [same two-job experiment](../README.md) on the 9³
charged wave. A is the preceding midpoint buffer implementation
(78665f11 with the three 368f388f extension files). B is 368f388f
with this change. The unrelated Raycon and oblique shock changes
between those sources do not enter the benchmark. To rebuild the
[comparisons](comparison.txt) from this folder run
`python ../compare.py . delta132`.

| Ranks | Median time per step A → B (ms) | Median allocated bytes A → B | Median paired time ratio | Median paired allocation ratio |
| ---: | ---: | ---: | ---: | ---: |
| 2 | 81.19 → 54.98 | 35,237,076 → 25,664,063 | 0.671 | 0.728 |
| 4 | 54.93 → 44.21 | 26,309,164 → 20,523,810 | 0.773 | 0.780 |
| 8 | 54.33 → 49.73 | 21,791,934 → 17,885,892 | 0.875 | 0.821 |

The two changes were measured together. All 18 pairs allocated
fewer bytes. The median paired reduction was 17.9–27.2%. All
printed physical results and refinement orders agreed exactly.
Single-pair time ratios reached 1.106 on four ranks and 1.021 on
eight. Process high-water marks fell in all 18 pairs. Four ranks
gave the best median on this small shared workstation run, with
1.24 times the two-rank throughput. Larger problems, weak scaling
and multi-node costs remain open.
