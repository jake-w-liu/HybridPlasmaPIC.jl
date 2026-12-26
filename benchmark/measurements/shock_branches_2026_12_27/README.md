# Coplanar Rankine–Hugoniot branch checks

Run `julia --startup-file=no --threads=1 benchmark/measurements/shock_branches_2026_12_27/check.jl`
from the repository root with Git history through `f46c43f3` available.
The [recorded comparison](results.txt) used the identical pre-change
source from that revision and Julia 1.13.5. The driver loads the two
definitions into separate modules.

The direct 256-bit energy flux calculation checks 126 compressions per
precision, including roots on both sides of the Alfvén point. The
largest relative discrepancy was under 1.4 machine epsilons. The random
oblique sweep found 20,825 branches per precision with maximum normalized
flux residual below 5.7 epsilons. All four Case 25 jump states, compressions
and residuals matched their earlier bit patterns. These are mathematical
solutions of the jump conditions. Evolutionary stability requires
separate analysis.

| State | Earlier µs per solve | Revised µs per solve |
| --- | ---: | ---: |
| Near parallel | 4.284 | 0.148 |
| Parallel | 4.355 | 0.041 |
| Perpendicular, Mach 6 | 3.486 | 3.851 |

Times are medians of five batches of 2,000 single-state solves. Warm
allocations were zero throughout. The earlier near-parallel solve missed
the two close branches. The perpendicular case pays for the additional
residual check after its scan.
