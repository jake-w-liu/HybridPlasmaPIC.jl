# Local multispecies Coulomb method

[Local Coulomb collisions](LOCAL_COULOMB.md) covers the public call, units and
workspace. This reference describes the pairing, rate, arithmetic and
qualification contracts of the CPU operator.

## Pairing and rate derivation

The periodic cell-local operator pairs positive-weight markers. In a cross
channel it shuffles each population, cycles the smaller list and covers every
entry of the larger list. If a smaller-list marker is used `D_j` times, each
visit uses the density coefficient `max(Na,Nb)/D_j`. The probability of
selecting that marker for a given larger-list particle is
`D_j/max(Na,Nb)`, so the reuse weighting cancels at first order. It also
cancels across the smaller-list marker's own visits. This covers
nonintegral count ratios and weight–velocity correlations. Finite-step
accuracy still requires refinement.

For a pair, the rate uses `max(wi,wj)`. Each velocity update is accepted
with probability `w_other/max(wi,wj)`, giving the intended weighted
partner density in expectation. The center-of-mass transform uses the
physical masses. Within each self channel the available partner count
is `N-1`. Even lists use disjoint pairs. Odd lists use one half-strength
three-edge cycle and disjoint pairs for the remainder. Empty and
singleton self cells have no collision. Zero-weight entries are absent
from these counts.

The self-channel normalization defines an empirical generator that
excludes self interaction. The reference comparison with a homogeneous
equal-weight cell uses `(N-1)*w/V`, where a total-density prescription
would instead use `N*w/V`. The half-strength triplet gives the same
expected graph coefficient `1/(N-1)` for each possible unordered
pair before multiplication by the partner count.
[Takizuka and Abe (1977)](https://doi.org/10.1016/0021-9991(77)90099-7).
[Higginson, Holod and Link (2020)](https://www.osti.gov/servlets/purl/1623345).

## Physical rate and range

Let `μ = ma*mb/(ma+mb)`, `V = prod(dx)` and `s = max(norm(g), u_floor)`.
The canonical variance is

```text
K = (qa*qb)^2 * logLambda / (8*pi*epsilon0^2*mu^2)
variance = K * dt * weight_to_number * wmax * count / (V * reuse * triplet * s^3)
```

For a self pair, `count=N-1` and `reuse=1`. For a cross pair these
are the larger population's count and the selected smaller-list
marker's actual integer reuse. The factor `triplet` is two for
an odd self triplet edge and one elsewhere.

The local rate owner retains original masses, widths, weights and integer
counts through binary scaling. The model uses isotropic angles for
variance greater than one. Near the transition the Float32 local lane can
reevaluate the original factors in Float64 and certify a side of one
using the guard `(64 + 4D)*eps(Float64)`.
An unresolved decision compares an exact rational of the other factors
with enclosing rational bounds on mathematical π. Machin's formula and
alternating arctangent remainders refine those bounds. The comparison
does not depend on caller MPFR precision.
[Rate implementation](../src/particles/coulomb_local.jl).

For an unlike pair with mass fraction `f=mb/(ma+mb)`, an independent
small-step reference away from the regularization floor is

```text
E[Δva]/dt = -2*f*K*weight_to_number*wb*g/(V*|g|^3)
Cov(Δva)/dt = 2*f^2*K*weight_to_number*wb/(V*|g|) * (I - g*g'/|g|^2)
```

Sum these contributions over the eligible partners for the generator
reference. Spatial, timestep and weight/population refinement address
different sources of finite-step error.

## Numerical range and pairing

The sampled-angle owner is shared by the local physical-rate and
homogeneous prescribed-rate methods. It evaluates tiny deflections
through the relative velocity increment. For a Gaussian tangent
`δ=tan(θ/2)`, the cosine decrement is
`cos(θ)-1=-2δ²/(1+δ²)`. Binary scaling and reciprocal-tangent arithmetic
retain finite updates when an intermediate variance or tangent leaves
the native range. The finite Gaussian sample is checked independently
of its scaled tangent. Exact null rotations preserve the original
velocity bits and the canonical RNG draw order.

Widened and compensated arithmetic handle admitted cases. The exact
completion uses original stored operands for the complete physical
velocity updates, including accepted proposals whose intermediate
relative increment cannot fit the working precision. The local pair
requires its opening relative velocity and speed to be finite. If an
accepted rounded velocity is nonfinite, the operation fails before
publishing any population.
[Angle and velocity implementation](../src/particles/coulomb_scattering.jl).

## Population weight normalization

The separate whole-population prescribed-rate call normalizes macro
weights by their maximum and computes the mean across the original
population, including its zero-weight entries. The compensated hardware
sum uses at least Float64 and divides by the integer count. The BigFloat
sum uses local guard precision and preserves the caller's precision and
rounding settings. An original positive weight that becomes zero in
the normalized format rejects before pairing. The cell-local method
instead counts positive weights in each physical cell.
[Prescribed-rate implementation](../src/particles/collisions.jl).

## Verification scope

Permanent checks cover [pairing and local cells](../test/test_local_coulomb.jl),
[physical rates](../test/test_local_coulomb_rates.jl),
[statistics](../test/test_local_coulomb_statistics.jl),
[finite draws](../test/test_coulomb_finite_draw.jl),
[null rotations](../test/test_coulomb_null_rotation.jl),
[tiny angles](../test/test_coulomb_angle_range.jl),
[population means](../test/test_coulomb_weight_mean.jl) and
[workspace resources](../test/test_local_coulomb_resources.jl).
Compare stable ordinary outputs and RNG state separately from corrected
range cases. Keep exceptional allocation and whole-call latency distinct
from ordinary reused-workspace allocation.

The standalone operator passed the recorded package and compiler gates
at `1b7b8b7`. The [audit tracker](DEEP_DEBUG_TRACKER.md) links the
revision-scoped acceptance evidence. Full source-composition, device
or cluster performance is established by the relevant family guide.
The pre-consolidation records are retained in Git at `85fa93ec`.
