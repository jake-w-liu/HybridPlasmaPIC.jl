# Repeat the receiver study on one logical processor

The [unrestricted runs](../both/cost.txt) include a second pair
in which setup and electron reading took more than twice the
control times. Both [long histories](../both/long_cost.txt) passed
all 34 screens. Preserve those results. Repeat the [larger-grid
design](../radical/plan.md) and the [128-interval runs](../accepted/plan.md)
with Julia processes bound to logical processor 4, zero based, on
the 20-thread Windows workstation. Other processes retain their
settings. This does not reserve the core.

Use `c12fad74` and `0572a5b8`. Preserve A1 B1 B2 A2 order for
larger grids, then A1 B1 B2 A2 A3 B3 for both long histories.
Check archived controls, fresh readers and exact continuation.
Keep at least 20% lower allocation and lower median time as
targets for all eight larger writers, and both 1.5 screens on
all costs. Include GC, keep every sample and report individual
as well as pooled flags. Do not pool across scheduler policies.

Load [affinity.jl](affinity.jl) with Julia's `-L` switch before
each run. A failed affinity request fails the process. Keep
Julia 1.13.5, bounds checking, one application thread and one
BLAS thread, optimization level one and a 2,500 MB heap hint.
