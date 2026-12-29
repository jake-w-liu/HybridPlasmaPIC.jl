# Fractional travel limits the loss of contrast

[The restart experiment](contrast.jl) advances a line with populations
1, 1, 2, 2 twice by one eighth of a cell and then by a whole cell.
Before the last remap the first population must be 79/64. Both the
untouched plateau and a flat row at 3/2 preserve its mass, cannot
increase the variation and can supply a consistent last shift. Neither
can result from the preceding fractional travel.

[The previous reader](r593original.txt) accepted 16 changes. Flattening
the row added a birth in eight cases and preserving the initial contrast
removed one in eight. The probes use two seeds, two precisions, cold
stocks and cold Maxwellians, and both restart formats.
[The updated reader](r593fixed.txt) rejected all changes, preserved the
destination and reproduced every valid fourth step including the RNG.

## Bounds on the loss

For initial mass X and exact transported mass Y write B = ‖X‖² − ‖Y‖².
A periodic fractional translation by f cells dissipates f(1−f) times
the squared norm of the incoming adjacent differences in that direction.
Each later sweep can only reduce such a norm. Summing over directions
therefore gives

    Σ Vᵢ ‖ΔᵢY‖² ≤ B ≤ Σ Vᵢ ‖ΔᵢX‖².

Here V is the sum of f(1−f) over all steps on that axis. It equals the
variance of the integer random shift in the [clock argument](../README.md).
If the nearest integer lies at least r cells from the mean, the variance
is at least r(1−r) for 0 ≤ r ≤ 1/2. This follows by averaging
(K−m)(K−m−1) ≥ 0 with m the floor of the mean. For k intervals of
fixed drift sign and travel at most s, concavity bounds V above by
k a(1−a) with a = min(1/2, s/k). The reader expands the travel range
for accumulated clock uncertainty and allows for rounding in the mass
and jump norms. These are necessary conditions. They do not recover
the missing sequence of intervals.

[Independent checks](motion.jl) compare the total variance from known
intervals and the exact periodic sums with the bounds and integer
arithmetic. [All 1,280 additional states](r593math.txt) passed,
including 64 ambiguous shifts. There were 11,904 new assertions plus
14,592 earlier arithmetic and remap checks. The [registered tests](r593tests.txt)
passed 7,420 assertions.

## Reproduction

Run Julia 1.13.5 with one BLAS thread from the instantiated project.
Use `original` on 6ff814af for the first run. The initial probe used a
private 2c799854 checkout with the same transport changes as 6ff814af.

```sh
d=benchmark/measurements/reaction_growth_2026_12_28/residence/histories/planes/mixing/variation/clock/contrast
julia --startup-file=no --threads=1,0 -O1 --check-bounds=yes --project=. "$d/contrast.jl" fixed
julia --startup-file=no --threads=1,0 -O1 --check-bounds=yes --project=. "$d/motion.jl"
julia --startup-file=no --threads=1,0 -O1 --check-bounds=yes --project=. test/runtests.jl particles/collisions particles/ionization_bounds integrators/ionizing_ integrators/collisional_electrostatic models/paired_empic
```
