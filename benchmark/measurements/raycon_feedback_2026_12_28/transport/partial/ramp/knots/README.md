# Stepping at Raycon power knots and exhaustion

The leading pressure-driven velocity change depends on
∫₀ʰ (h−t) g(t) dt for gain g. Holding the delivered energy fixed
leaves this time moment free to change. With unit interval and
total dose 1/2, normalize the response by the steady value 1/4.
A constant burst of height two in the first quarter has normalized
impulse 7/4. A rising linear pulse confined to the final sixteenth
has impulse 1/24.

The [test](impulse.jl) differentiates the opening pressure map using
a physical-space derivative matrix, applies the geometry and gathers
at the original cold markers. It subtracts the dark run. The comparison
uses all three velocity components. The [plan](plan.md) keeps the
original 1% vector-error limit. With the event limit, the eight
live cases without material splitting had errors below 0.000009 of
the steady signal. Exact accounting passed after each step.

| Pulse | Target | One step | Two steps at the event | Time for one / two (ms) | Allocation for one / two (MB) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Exhaustion at 1/4 | 1.750000 | 1.000000 | 1.750000 | 26.81 / 44.34 | 16.26 / 26.45 |
| Late linear rise | 0.041667 | 0.333333 | 0.041667 | 19.21 / 39.91 | 16.34 / 25.93 |
| Triangular, peak at 1/4 | 1.166667 | 1.222222 | 1.166675 | 21.14 / 48.44 | 16.34 / 35.27 |

[Full rows](results.txt) include planning and advancement for every
accepted interval. The costs are single observations on a shared host.
Extra calls sample the opening profiles again. Both work and
trajectory can therefore change with the number of steps.

For the split wall solver a ramp over one step still uses its
mean power. Subdivision at the endpoints alone cannot resolve the
two kicks. Eight steps on each smooth piece gave a largest relative
error of 0.005208. This is evidence for these pulses and this grid.
A different plasma may require further refinement.

## Verification

[The first run](r451impulse.txt) passed 895 assertions and the
[feedback suite](r448tests.txt) passed 465. [JET](r449jet.txt)
identified a possible dispatch on an absent ion history. The
planner now branches on that history directly after validation.
The [repeated study](r456impulse.txt) passed all 895 checks and
[2,048 clock decisions](r456clocks.txt) matched an independent
rational search. The [combined tests](../../dose/splits/range/r454test.txt)
and [static checks](../../../../../reaction_growth_2026_12_28/thermal/donors/partners/r453jet.txt)
include this final dispatch.

Run [clocks.jl](clocks.jl) and [impulse.jl](impulse.jl) by absolute
path in separate Julia 1.13.5 processes with one Julia and BLAS thread,
`--startup-file=no --compiled-modules=existing --threads=1,0 -O1 --check-bounds=yes`,
and a project resolving to this checkout. The source tested was
`6c0c55aa` with the event limiter. Run [reduce.py](reduce.py)
on the second impulse log to reproduce the table.
