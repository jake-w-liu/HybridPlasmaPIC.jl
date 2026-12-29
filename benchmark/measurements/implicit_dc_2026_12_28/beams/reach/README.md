# Which binary32 endpoints can the equations represent?

A stalled Newton solve cannot by itself determine whether a nearby physical
answer is representable. These diagnostics bound the field and kinetic
changes independently. Both compare against the [three-node midpoint
solution](../../finite/velocity/response/correction/fixed/opposite/axial.jl)
evaluated with 256-bit precision at the stored opening. Exact rational
arithmetic treats that numerical reference as a fixed comparison value.
The bounds do not certify the continuous solution or the accuracy of
time integration.

## Fields across all binades

In one dimension the axial Ampère row has no curl. For represented opening
field x, step h, field scale S and nonlinear tolerance τ, both the raw and
projected binary32 endpoints must satisfy

    |E + h J − x| ≤ B,       B = S τ.

Write h as an odd integer times 2^q. For |x| > B, let g = 2^p be the
smallest power of two for which x is farther than B from all multiples
of g. Successive lattices are nested, so binary search suffices. If E
is a multiple of g and J a multiple of 2^(p−q), the pair cannot work.
Consequently either

    |E| < 2^23 g     or     |J| < 2^(23−q) g.

The alternative follows directly from the 24-bit binary32 significand.
[frontier.jl](frontier.jl) takes predecessors of both limits, including
subnormal and overflow cases. Call the bounds A and C. For either sign
s, put j = s J and e = −s E. Since |e − h j + s x| ≤ B,

    j ≤ max(C, (A + B + s x) / h).

This bound refers to every pair of finite binary32 values. It uses no
assumption about the current deposition, the velocity iterate or the
observed binades. For each sign the search starts at the greatest
representable j within this bound and tests decreasing j. The first
one with a feasible e gives both extrema. The upper limit h j − s x + B
for e cannot increase at any smaller j. A witness is an actual pair
checked against the exact inequality. The procedure falls back to
outer bounds if the short search fails. When |x| ≤ B it skips this row.

The benchmark steps have h = 3 × 2^q. Near the upper bound, the spacing
of h j is 3g/2, and e has spacing 2g. Four current values sample all
residues modulo 2g on the g/2 lattice. The script separately requires
witnesses for all reported extrema. These witnesses satisfy individual
scalar rows. A single physical trajectory need not achieve them jointly.

For any specified reference field the largest distance of a component
outside its interval gives a lower bound on the endpoint infinity norm
error. A zero bound gives no guarantee of convergence.

## Kinetic work on the axial branch

Within two absolute Float32 epsilons of each reference velocity,
[kinetic.jl](kinetic.jl) minimizes the discrepancy from the reference
kinetic change over **all** combinations of represented axial endpoints
of the six mobile markers. The transverse velocities remain zero.
This box is the earlier reference accuracy comparison. It is separate
from the nonlinear stopping tolerance of 128 epsilons.

For these inputs every weighted mass M is an integer, and velocities
are multiples of 2^−24. If a and b are the old and new velocities in
these units, the marker's contribution to ΔK is M (b² − a²) 2^−49.
The stated ranges are checked before forming the exact Int128 sums.
The search sorts the possible sums for the first and last three markers
separately and walks the two lists from opposite ends to bracket the
reference. No choice of solver, field or projection can reduce the
error below this minimum while staying in the velocity box. Any actual
coupled solution must satisfy additional restrictions, so an apparently
good kinetic choice need not be attainable. These are magnitude bounds.
They do not establish that a particular sign reversal is inevitable.

## Reproduction

Use the [parent setup](../README.md) and run [campaign.jl](campaign.jl)
from the package root with an absolute path to a fresh output directory.
The script includes the [randomized and exhaustive checks](checks.jl).
It writes history.csv for the second interval of 480 binary32 histories,
wide.csv for the wider continuation cases and openings.csv for one
instance of each distinct opening. The latter uses the first index of
the two different continuations. Rows list the case index, outcome,
relative field and kinetic lower bounds, count of candidate velocity
vectors and reference kinetic change. Accepted steps also report the
measured kinetic change and particle work, maximum velocity error in
epsilons, relative field error, counts of reversed and missed impulses,
relative kinetic error, whether all velocities are unchanged, and
normalized native velocity defect in epsilons.

## Two consecutive intervals

For a fixed first velocity endpoint the first axial current J₁ is
independent of the raw field. Starting from zero, every admissible
physical first field E₁ lies within τ of X = −h₁ J₁. This includes the
effect of field projection. On the axial branch its second electric
scale cannot exceed max(1, ‖X‖∞ + τ). The triangle inequality therefore
requires, component by component,

    |E₂ + h₂ J₂ − X| ≤ τ + τ max(1, ‖X‖∞ + τ).

[continuation.jl](continuation.jl) applies the same all-binade argument
to this expanded interval. The opening velocities here are obtained by
rounding each high-precision marker endpoint to its nearest binary32 value.
The second reference evolves the unrounded opening with a separate real
Fourier matrix and a direct periodic triangular profile. It verifies
Gauss's law, mean current, signed work and agreement with the original
opening calculation. No alternative state is published by the solver.

For every opening that exceeds two epsilons of component error, the
script produces one row per continuation in continuations.csv. Columns
give index, opening candidate checks, both linear residuals divided by
their bounds, represented kinetic and particle work, both reference
kinetic changes, and the field discrepancy floors using respectively
the selected first field and every allowed first field.

## Measurements on c56fec97

Run [summary.jl](summary.jl) with the same output directory. The run used
Julia 1.13.5 under Windows, one compute thread, no interactive thread,
one FFTW and BLAS thread, checked bounds and optimization level one.
The [row and kinetic tests](r400campaign.txt) passed 13,463 and
96 checks respectively. A second process regenerated all four
CSV files byte for byte. The [summary](r400review.txt) reduces the
[openings](openings.csv), [continuations](wide.csv), [earlier
histories](history.csv) and [two-interval proposals](continuations.csv).
The time and allocation totals in the campaign log include oracle
arithmetic and compilation. They do not measure solver throughput.

| Input | Accepted | Refusals with a positive field error floor | Accepted kinetic error floors above 50% |
| --- | ---: | ---: | ---: |
| Distinct openings | 2,676 / 2,700 | 0 | 1,428 |
| Wider continuations | 4,476 / 5,352 | 261 | 1,564 |
| Three-step study, second interval in Float32 | 426 / 480 | 24 | 138 |

The 24 refusals require at least 39.52% relative field error against
the stated second reference. The 261 wider refusals have lower bounds
from 39.51% to 84.88%. An improved linear solve alone cannot recover
nearby fields for those stored openings. The remaining refusals are
unclassified by this calculation. All 4,476 accepted continuations
meet the two-epsilon velocity criterion. Of those, 66 have reversed
kinetic changes and 2,004 have zero changes. The best possible kinetic
error over the velocity box still exceeds 50% in 47 of the 66 reversals
and 1,054 of the 2,004 zeros. In 174 opening cases the minimum error
exceeds the magnitude of the reference change, including twelve with
an error exceeding twice that magnitude.

Among accepted openings, 128 have velocity error above two epsilons.
119 of these leave every velocity unchanged and 65 report particle work
of opposite sign to the reference. The componentwise-nearest velocity
proposal for each of the 128 met the original raw and projected rows,
physical checks and linear reductions at the initial iterate. The largest
linear residual ratios were 0.050981 for a standard probe and 0.050187
for a velocity retry. All proposed particle-work signs agree with the
reference. Three proposed kinetic changes reverse sign.

Across the 256 continuations starting from those proposed velocities,
nine have a second field error floor above 39.53% even allowing every
first field satisfying its row. Seven of these were previously successful.
Rows 3317, 3341, 3365, 4405, 4429 and 4453 have lower bounds above
69.75%. Row 4421 has a lower bound above 39.53%. The other two
rows, 4397 and 4445, already failed. This obstruction applies to the
specified nearest first velocities. It leaves open a different choice
of represented first velocities or a change of precision.
