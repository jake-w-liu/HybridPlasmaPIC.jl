# Scratch follow-up on level-dependent magnetic kicks

Declared before running a candidate. This is an investigation separate
from the translation patch. The published kick policy and its historical
replay stay untouched. The frozen test inputs, resource guard, original
timing and accuracy tolerances remain in force. The default multirate test
specifically asks for 3.9 < e(dt)/e(dt/2) < 4.1 on a constant field, which
would be undefined for exact preservation.

## Hypothesis and scope

On two dyadic levels, write the homogeneous magnetic Hodge as M0 + M1.
The kick for level i is c² Cᵀ Mi b. A constant field k has Cᵀ(M0+M1)k = 0
while each contribution can be nonzero. The hypothesis is that the
incomplete cancellation drives the stationary-field error. No change to
the total force, Gauss law, fields, particle update or order of splitting
is allowed in this experiment.

For each subdivided parent P, let MP be the sum of the eight child forms.
K has three columns of constant Cartesian fields in integrated face units.
Compute U = MP K, G = KᵀU and R = U G⁻¹ Uᵀ. On this homogeneous mesh,
G must equal the parent volume times I exactly. Transfer R from M1 to M0
before the symmetric kick schedule. This decomposition is independent of
the input fields. R and MP − R are positive semidefinite by orthogonal
projection in the MP seminorm. Both modified forms are bounded above by
the original total magnetic Hodge. The ordinary single-rate bound must
also admit the chosen macro step. No stability guarantee follows from
these local bounds for an arbitrary product of split flows.

## Gates

1. Run each case from the analytic cochains, with an unmodified split,
   the proposed split and the single-rate uniform fine control. An
   unprojected scratch step must agree with the original public map
   exactly. The candidate must give the original summed kick on every
   tested cochain, including a nonconstant one. Verify the electric and
   magnetic Gauss increments exactly before storage rounding. Check the
   signed energy ledger including splitting and storage work. No repair
   of the starting fields, silent step reduction or post-step projection.
2. Repeat the translation packet's two-cell periodic slab at h=1/n for
   n = 2, 4, 8, 16, 32 and 64. Odd x slabs split. Start at E = 0 and
   B = (0,0,1), dt = h/32, final time 1/32. Require exact stationarity
   and zero work, and compare the n=4 tile against the entire unit box.
   Repeat n=4 at dt = h/(64,128,256) to keep the original fixed-mesh
   ratios. A separately measured nonconstant fixed-mesh temporal ratio
   must remain between 3.9 and 4.1 for the candidate.
3. Transmission screen. Periodic box (1,2h,2h), n × 2 × 2 roots, refine
   every root with x ≥ 1/2. Use n = 4, 8, 16, dt = h/32, T = 1/16.
   For direction s=±1, set x₀ = 1/2 − s/32 and choose
   Ey = cos(2π(x − x₀ − st)), Bz = s Ey, other components zero.
   The crest crosses x=1/2 halfway through the run. Use analytic edge
   integrals for E and face integrals for B, including the sinc average.
   Compare both directions against the analytic solution and against
   the uniform fine mesh (2n,4,4) with two half-sized steps. No amplitude
   fitting or phase alignment.
4. Record the relative norm of the error in the full fields, squared
   using the original electric and magnetic Hodge forms. Also record
   the maximum intensive electric and magnetic component errors, the
   spurious transverse components, and the counterpropagating error.
   For the latter use the weighted RMS of (δEy − s δBz)/2 at the
   x-interval centres on the line y=z=0. Average the two endpoint
   electric errors and use the face-average magnetic error. Require both
   the field and counterpropagating errors to decrease for every pair.
   Use a supplemental spatial screen of successive full-field ratios
   greater than 3.5, matching the original cavity error ratio. Keep
   original package gates separately, including their exact tolerances.
5. At n=4 halve dt twice at fixed T and compare successive endpoint
   differences in the full Hodge norm for the time-order check. Report
   time, bytes and high-water memory by run. Treat any failed gate or
   incomplete comparison as open. A homogeneous two-level scratch
   experiment cannot qualify unknown media, deeper levels, production
   checkpoints, devices or full P24.

Only Julia 1.13.5 with one Julia thread and one BLAS thread. Use the
assigned fresh scratch environment with --startup-file=no. Respect the
12 GiB free physical memory floor for larger jobs or 9.5 GiB with the
800M heap hint. Retain unsuccessful attempts.
