# Physical coordinates and Case 50 convergence

On three nodes at unit period, 2⁵³ + 2 is an integer number of turns.
Dividing by the rounded cell spacing before wrapping put its CIC charge
on node 2 instead of node 0. The opposite position used node 1. At
either sign of the largest finite Float64 the quotient overflowed.
The reference now wraps the physical coordinate before dividing.
On multiple axes it evaluates each weight once, expanding the tensor
product in reverse block order to keep earlier factors available.

A [rational image sum](kernel.jl) tested 1,008 cases over seven
axis sizes, three periods, three splines and sixteen positions.
Of these, 306 had nonfinite or inaccurate weights at `1feb9596`.
After the change the largest error was 1.28 × 10⁻¹⁵. A
[separate comparison](compare.jl) across 1,008 dyadic matrices found
bitwise equality for all 639,360 weights. All 80 trajectory endpoints
matched exactly through 4,096 steps. The [bounds-checked run](r362test.txt)
passed 113 assertions including six fresh-process continuations.

| Profile | Weight time | Integration cycles | Integration time |
| --- | ---: | ---: | ---: |
| plane_cic | -29.9%, -43.4% | -5.0%, -7.6% | -1.0%, -7.2% |
| plane_tsc | -57.3%, -60.8% | -20.2%, -23.0% | -20.0%, -22.9% |
| plane_pcs | -63.8%, -64.0% | -20.2%, -21.5% | -28.6%, -21.4% |
| box_pcs | -69.8%, -76.3% | -34.2%, -32.5% | -31.2%, -32.7% |
| line_cic | +11.1%, +7.6% | +2.1%, -4.0% | -1.5%, -4.3% |
| line_tsc | +5.5%, +10.9% | +0.3%, -1.7% | +14.5%, -2.0% |
| line_pcs | +8.9%, +0.3% | +3.5%, +1.9% | -5.6%, +2.4% |
| line_ngp | +0.9%, +7.3% | -5.0%, -3.4% | +0.5%, -3.5% |

Entries give the median paired percentage change against the original
for the [independent run](timed_tensor.txt) and [repeat](r362timed.txt).
Each timed all six permutations of the original, direct wrap and
tensor implementations twice. Full multidimensional integrations
used 512 steps. The separate [1,024-step comparisons](compare_tensor.txt)
include a 5.3% increase on plane CIC. Line costs varied. See the
[first](kernel_tensor.txt) and [second](r362kernel.txt) kernel series
and the [second comparison](r362compare.txt) for details.

## Reproduction

Use Julia 1.13.5 with startup disabled, one application, BLAS and
FFTW thread, optimization level one and a 1,700 MB heap hint.
Set `HPIC_ORDER_OUTPUT` to an empty working directory. From the
original root at `1feb9596` run [production.jl](production.jl) with
`plane_cic plane_tsc plane_pcs line_ngp event_line_ngp`. Set
`HPIC_REFERENCE_BASE` to that revision's absolute path to
`validation/50_coupled_error_control/reference.jl`. From the updated
root use the CPU test project. Run [budget.jl](budget.jl),
[kernel.jl](kernel.jl), [test.jl](test.jl), [compare.jl](compare.jl)
and [timed.jl](timed.jl) in separate processes. The last uses
Windows thread cycle counts. The [shared driver](base.jl) constructs
the direct-wrap control by changing only the position calculation.
The repeat used bounds checks. An initial reduced checkout omitted
the metrics and flights tables. Restoring them allowed the comparison
to run using the original samples.

The [25 production runs](production.txt) cover four failed fits and
the separately named recovery policy. [Reprocessing](r361budget.txt)
the snapshots with the corrected reference reproduced [all five
decisions](decisions.tsv), [plane budgets](plane_budget.tsv) and
[event budgets](ngp_budget.tsv) byte for byte.

## Transverse waves with the measured current

At a nonzero effective wave number, n denotes k divided by its norm
and P the transverse projector. The normalized DFT amplitudes
w± = (PE ± n × B) / 2 have z = ± i |k| h. Write J0 and Jbar for the
currents actually consumed by the Euler and Heun field updates.
The exact discrete transverse recurrence is

    wE = (1 + z) w0 − h P J0 / 2
    wH = R w0 + q
    R = 1 + z + z² / 2
    q = −h (P Jbar + z P J0 / 2) / 2

The second term inside q is the magnetic response to the first
electric-field update. The script tests both lines against every saved
branch. Each branch's own projection can change the longitudinal current.
The transverse identities use only the measured, projected currents.

On each accepted time grid let F(S) be the final result of that recurrence
with multiplier S and the same sequence of q. Write U = exp(z) and
V = R / |R|. The measured transverse error splits into F(R) − F(V),
F(V) − F(U) and F(U) − wref, up to measured floating-point residuals.
These three terms separate amplification, phase, and the remaining
forcing error at a fixed current history. Changing the Maxwell solver
in a coupled simulation would also change that history.

Parseval's identity gives the transverse squared error as two thirds
of the summed squared amplitudes over both signs and all moving modes.
The case norm also includes particles, longitudinal and null fields.
For a component d of the error e, its signed fraction is the real
inner product of d with e divided by the full squared norm of e.
Fractions sum to one when the other state components are included.
This is one specified decomposition of the measured errors. The
components need not be orthogonal or individually positive.

## Nearest-node flights

The independent time solution evolves lifted x, vx, vy, the DC
longitudinal field, Ey and Bz. On a chart of fixed incoming owners it
forms the range part of Ex from the physical-space sine kernel for the
inverse derivative. Ey uses the corresponding derivative and removes the
alternating current. The Lorentz products are convolved as Taylor
coefficients. The reference uses a degree 24 series on intervals up
to 1/64. The check uses degree 18 and half that upper bound. Each
truncated position polynomial is checked for monotonicity or for
insufficient travel to reach a face. Unresolved pieces are halved.
A bisection finds the first outward hit. Refinement and agreement with
the dense RK4 reference are measured numerical checks. There is no
interval bound on the neglected Taylor terms.

A separate smooth integration uses the recorded production switch
times and owners. It leaves positions unpinned because the continuous
orbit need not hit a face at the prescribed time. Its difference
from the independent trajectory measures sensitivity to event times.
The production difference from this smooth integration is the effect
of the smooth step discretization at those prescribed transitions.
The direct Heun replay is also tested against the published endpoint,
all proposed horizons, face positions and norms. Tiny flights can be
controlled by the public clock. The replay evaluates that term using
the exact rational values of the stored numbers.

For the proposed maximum h, accepted flight f, horizon H, remaining
time bound r = min(h, T − t), and total duration T, sum

    f h² = f f² + f (H² − f²) + f (r² − H²) + f (h² − r²)

over flights and divide by T h². The terms measure the normalized cubic
weight, loss at cuts, loss during regrowth, and final-time clipping.
Setting W equal to the sum of cubed flight lengths divided by T yields
the identity p(error) = p(W) + p(error / W) on the same five proposals.

## Gate sensitivity

The five slope weights are (2, 1, 0, −1, −2) divided by 10. If all
relative changes in endpoint norm are at most eta < 1, the slope can
shift by at most 0.3 log2((1 + eta) / (1 − eta)). The extremal sign
pattern attains that bound. The column eta is thus a lower bound on
the largest relative change needed in any of the five errors to reach
the allowed interval. Target_coarse instead holds the other four errors
fixed. Neither calculation changes the original decision.

## Findings on the original controls

The 25 runs made no rejected trials. In all 744 accepted plane
intervals, the two charge arrays differed by a maximum component
difference of at least 0.0002413. The largest residual for either
branch of the driven transverse recurrence was 1.94 × 10⁻¹⁶. The
largest residual of its endpoint decomposition was 2.38 × 10⁻¹⁵ RMS.

| Shape | Order | Minimum relative movement | Coarsest initial shell after gain | Coarsest final shell | Signed gain share |
| --- | ---: | ---: | ---: | ---: | ---: |
| Plane CIC | 2.360323 | 12.68% | 2.06 × 10⁻¹⁵ | 0.15866 | 92.10% |
| Plane TSC | 2.327996 | 8.99% | 1.91 × 10⁻¹⁵ | 0.10394 | 90.05% |
| Plane PCS | 2.277763 | 3.21% | 1.89 × 10⁻¹⁵ | 0.06730 | 86.40% |
| Line NGP | 1.670162 | 9.20% | — | — | — |

At the largest retained wave number and step, the gain is 41.83524.
The initial transverse wave on that shell is negligible even after
amplification. The measured current excites the shell during the run.
At fixed forcing, replacing the multiplier by its exact exponential
in the postprocessing gives slopes 2.01053, 2.01175 and 2.01268.
These are internal accounting controls. No replacement occurs in
the particle evolution or in the decision table.

On the line, the event-driven Taylor reference differs from RK4 by
1.60 × 10⁻¹⁴ RMS or less. Refinement changes the independent endpoint
by 4.72 × 10⁻¹⁶ and the event times by at most 3.56 × 10⁻¹⁵. The
Heun replay reproduces the flights, trajectories and clock defects.
The input clock dominates 21 of 326 original accepted flights.
The observed order 1.670162 splits into 1.623230 from the cubic
weight and 0.046932 from the remaining error coefficient. The smooth
integration error on the same recorded event times gives 1.670114.
At 1/16 the cubic weight is 29.02% of its uniform value. The shortfall
consists of 20.49 percentage points from the cuts themselves, 43.80
points from resuming with a limited horizon and 6.69 from closing the
interval. The separately named recovery policy gives 1.891308.

The original policy fixes both the transfer polynomial and the proposal
after a cut. No arithmetic or implementation discrepancy large enough
to resolve an original order miss was found. Any change to the polynomial
or schedule would require a distinct policy. The analysis covers the
four step studies and one control. It does not rerun all tolerance,
effectivity and restart studies in the full 120-metric campaign.
