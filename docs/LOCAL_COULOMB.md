# Local Coulomb collisions

`collide_coulomb!(species, grid, dt; ...)` advances one nonrelativistic
Coulomb collision substep on a periodic `FourierGrid`. `species` is an ordered
tuple or vector of independent CPU `ParticleSet`s with the grid's dimension and
Float32/64 precision. Self and cross-species pairs are formed within each cell.

The separate method `collide_coulomb!(ps, gcoeff, dt)` is the older
prescribed-rate operator: it pairs a whole single population (0-D velocity
relaxation) with a caller-supplied rate coefficient `gcoeff`.

## Set the units explicitly

Required keywords:

- `coulomb_log`: a nonnegative scalar or a symmetric species-by-species matrix.
  Zero entries disable a channel; neutral species have no active channels.
- `epsilon0`: permittivity in the same units as the masses, charges, lengths and
  time.
- `weight_to_number`: converts each stored macro-weight to a real-particle count.

Optional keywords are `u_floor = 1e-3` (relative-speed floor, in particle
velocity units; rescale it when changing unit systems), `angle_law`
([angle laws](#angle-laws)), `rng` and `workspace`.

For the package's normalized hybrid units, splat `coulomb_normalization(units)`,
built from the same `PlasmaUnits` as the fields and particles. It supplies
`epsilon0` and `weight_to_number` only; it does not choose the Coulomb logarithm
or `u_floor`. Set weights with `set_density_weight!` using density normalized
by `units.n0`. In one or two dimensions the omitted directions have unit
normalized extent, so the physical cell volume is `prod(grid.dx)*d_i^3`.

The runnable [two-species example](../examples/local_coulomb.jl) makes this call:

```julia
workspace = CoulombCollisionWorkspace(species, grid)
collide_coulomb!(species, grid, 0.01;
    coulomb_log = 10,
    coulomb_normalization(units)...,
    workspace, rng)
```

Allocate the workspace once and reuse it. It resizes when particle counts
change; the species count and grid cell count must match the constructor. Use a
separate workspace and RNG for each concurrent call.

## Physical and numerical contract

- Equal macro-weights conserve pair momentum and energy to roundoff. Unequal
  weights use Higginson–Holod–Link rejection, which conserves them only in
  expectation; assess that across seeds or ensembles.
- The default Takizuka–Abe small-angle law switches to isotropic scattering when
  the sampled variance exceeds one. The other [angle law](#angle-laws) needs no
  switch.
- Conservation does not imply finite-step accuracy. Check relaxation under
  timestep, cell and population refinement.
- The operator does not choose the Coulomb logarithm, validate a weak-coupling
  model for a given application, or include relativistic collision physics.
- Particle inputs must be finite. An accepted update that cannot be represented
  as a finite velocity raises `ArgumentError`.

## Method

### Pairing

Only positive-weight particles pair. In a cross channel each population is
shuffled within the cell, the smaller list is cycled, and every entry of the
larger list is visited. A smaller-list particle used `D_j` times uses density
coefficient `max(Na,Nb)/D_j` on each visit, so reuse cancels at first order,
including for nonintegral count ratios.

A self channel has `N-1` partners per particle. Even lists use disjoint pairs;
odd lists use one half-strength three-edge cycle plus disjoint pairs. Empty and
single-particle cells do not collide.

For a pair, the rate uses `max(wi,wj)` and each side accepts its update with
probability `w_other/max(wi,wj)`. The centre-of-mass transform uses the physical
masses. References: [Takizuka and Abe (1977)](https://doi.org/10.1016/0021-9991(77)90099-7),
[Higginson, Holod and Link (2020)](https://www.osti.gov/servlets/purl/1623345).

### Unequal-weight decisions

The CPU cell-local and prescribed-rate operators compare against the ratio
of the **original stored weights**. A single uniform draw cannot resolve
arbitrarily small ratios. For example, a Float32 Philox draw is zero once
per 2²⁴ possible values. With weights 1 and 2⁻³² the old comparison
accepted that entire interval, giving 256 times the intended probability
of kicking the heavier marker.

For unequal weights the sampler still draws two uniforms in particle order.
The heavy marker's draw identifies an interval. If the exact ratio lies
inside it, the light marker's draw subdivides that interval. The light
marker always accepts. In the example, only the first 1/256 of the zero
interval accepts the heavy recoil. If both draws leave the comparison
unresolved, the sampler takes more digits until the decision is unique.
It compares integer significands with separate binary exponents, so a
positive ratio can survive even when floating division gives zero.

Equal weights consume no acceptance draws. Corrections to ambiguous
decisions can change a seeded trajectory across software versions.
The [accounted ES](COLLISIONAL_ELECTROSTATIC.md) and [full-time EMPIC](COLLISIONAL_EMPIC.md)
readers replay old witnesses with the recorded sampler before advancing
with the corrected one.

### Rate

With `mu = ma*mb/(ma+mb)`, `V = prod(dx)` and `s = max(norm(g), u_floor)`:

```text
K        = (qa*qb)^2 * logLambda / (8*pi*epsilon0^2*mu^2)
variance = K * dt * weight_to_number * wmax * count / (V * reuse * triplet * s^3)
```

For a self pair `count = N-1` and `reuse = 1`. For a cross pair `count` is the
larger population's count and `reuse` is the chosen smaller-list particle's
actual reuse count. `triplet` is 2 on an odd self-triplet edge and 1 otherwise.

For an unlike pair with `f = mb/(ma+mb)`, the small-step reference (away from
the speed floor), summed over eligible partners, is

```text
E[Δva]/dt   = -2*f*K*weight_to_number*wb*g/(V*|g|^3)
Cov(Δva)/dt =  2*f^2*K*weight_to_number*wb/(V*|g|) * (I - g*g'/|g|^2)
```

The rate keeps the original masses, widths, weights and integer counts through
binary scaling, so intermediate products do not overflow or underflow. Near
variance one, a Float32 call first re-evaluates in Float64 and accepts the side
of one only outside the guard `(64 + 4D)*eps(Float64)`. Otherwise an exact
rational comparison against Machin-formula bounds on π decides; it does not
depend on the caller's BigFloat precision.

### Angle laws

A pair turns its relative velocity by an angle θ that depends on the variance `s`
of the last section. In the limit of many small deflections, the direction
diffuses on a sphere, and the mean of the Legendre polynomial `P_l(cos θ)` is
`exp(-l(l+1)s)`. The keyword `angle_law` chooses how θ is drawn:

| `angle_law` | Draw | Mean of `cos θ` |
| --- | --- | --- |
| `:takizuka_abe` (default) | `tan(θ/2)` is normal with variance `s`; for `s > 1` every direction is equally likely | `1 - 2s + 6s² - …`, while diffusion gives `1 - 2s + 2s² - …` |
| `:exact_mean` | `cos²(θ/2) = U^t` with `t = tanh(s)` and `U` uniform between 0 and 1 | `exp(-2s)` for every `s` |

In the separate prescribed-rate method `collide_coulomb!(ps, gcoeff, dt)`,
the default law compares the product of the rate, duration, pair maximum
weight and population size with the cube of the represented speed times
the total weight. The odd triangle halves the rate. [Exact decisions
near one](../benchmark/measurements/coulomb_threshold_2026_12_27/README.md) use the original weights.
A corrected decision can change the first angle and subsequent random
draws. The grid-local channel has its own rate calculation.

The second law follows from the wish to have a density that is a power of
`1 + cos θ`. Its means are products,

```text
E[P_l(cos θ)] = (1 - t)/(1 + t) * (1 - 2t)/(1 + 2t) * … * (1 - l*t)/(1 + l*t).
```

For `l = 1` this is `exp(-2s)`. For larger `l` it agrees with `exp(-l(l+1)s)`
through the second order in `s`. When `s` grows, `t` approaches one, the draw
becomes uniform in `cos θ`, and no switch is needed.

What this gains depends on the question:

- **Slowing down at a given relative speed.** The mean velocity after a collision
  of any length is exact. Two half steps then equal one full step in the mean.
- **Relaxation of temperatures.** In a separate test program, 131072 He²⁺ particles at
  temperature 1.2 exchange heat with eight times as many protons at 0.3. At time 8,
  steps of 1.6, 0.8, 0.4 and 0.2 gave errors of the helium temperature of 0.032,
  0.022, 0.015 and 0.011 with `:exact_mean`, and of 0.051, 0.036, 0.025 and 0.017
  with `:takizuka_abe`. The uncertainty is below 0.001.
- **Order.** With both laws, these errors shrink only about like the square root of
  the step. Two properties of binary collisions work against a higher order,
  whatever the law. Each particle meets one random partner in a step instead of the
  whole distribution. And the rate grows like the inverse cube of the relative
  speed, so some pairs are too slow for any step. Refine the step to judge a result.

Both laws use the same rate, the same pairs and one random number for θ, but the
default draws a normal number and the other a uniform one. A run with another law
therefore continues with other random numbers. The checkpoints of the collisional
models record the law, and a model with another law refuses them. The CUDA and
Metal kernels have the default law only. The [CUDA physical policy](CUDA_ELECTROSTATIC.md#physical-rates-from-the-closing-cell)
supports the self channels and at most one active cross pair on a periodic
line. It rejects a narrow band around the unit-variance switch.

### Numerical range

The sampled-angle code in `src/particles/coulomb_scattering.jl` is shared by the
cell-local and prescribed-rate methods. With `δ = tan(θ/2)`, it uses
`cos(θ) - 1 = -2δ²/(1+δ²)` to keep tiny deflections. The law `:exact_mean`
computes `δ² = expm1(-tanh(s) log(U))`. An exactly null rotation
leaves the velocity bits unchanged and consumes the usual draws. Widened,
compensated or exact arithmetic completes updates that ordinary precision would
lose; the exact path can allocate.

### Population weight normalization

The prescribed-rate method (`src/particles/collisions.jl`) normalizes weights by
their maximum and takes the mean over the whole population, zero weights
included. Hardware floats accumulate in compensated Float64 or wider; BigFloat
uses local guard bits. A positive weight that rounds to zero after
normalization is rejected before pairing. The cell-local method counts positive
weights per cell instead.

## State, failures and coupled evolution

Validation runs before sampling. Velocities are staged and published for every
population only after all channels succeed. A validation or sampling failure
leaves particles unchanged, though the RNG and workspace may have advanced.
Positions, weights, ids, tags, charges and masses never change. The call returns
the same `species` collection.

A stand-alone call's RNG is not part of any particle checkpoint. Save the evolved
RNG with the ordered particle state for exact continuation, and recreate the
workspace on restart.

For coupled runs, the family guides define phase, normalization and checkpoint
policy:

- [Serial electrostatic PIC](COLLISIONAL_ELECTROSTATIC.md)
- [Serial electromagnetic PIC](COLLISIONAL_EMPIC.md)
- [Serial hybrid PIC](COLLISIONAL_HYBRID.md)
- [Native-pencil electrostatic PIC](DISTRIBUTED_COLLISIONAL_ELECTROSTATIC.md)
- [Native-pencil electromagnetic PIC](DISTRIBUTED_COLLISIONAL_EMPIC.md)
- [Native-pencil hybrid PIC](DISTRIBUTED_COLLISIONAL_HYBRID.md)

## Tests

Source: `src/particles/coulomb_local.jl`, `src/particles/coulomb_scattering.jl`,
`src/particles/collisions.jl`.

- `test/particles/coulomb_local.jl` compares every pair of a cell with the
  physical variance, for equal and unequal species, odd counts and unequal
  weights. It also covers factors far outside the range, the exact place where
  the law changes, the approach to one temperature, the drift and diffusion of
  the Landau operator, refused input and allocations.
- `test/particles/coulomb_scattering.jl` does the same for one homogeneous
  population, and compares the mean of `P_1` and `P_2` over 40,000 pairs with the
  products above. Both files repeat both angle laws.
- `test/particles/collisions.jl` covers relaxation, neutral scattering and
  impact ionization.

## Serial resource campaign

The drivers of this campaign run in the [benchmark workflow](CI.md#benchmarks).
The [timing driver](../benchmark/collisions.jl) compares reuse against default
allocation in Float32 and Float64. Each pair starts with identical particles
and independent `Xoshiro(12)` generators. The complete public call includes
validation, binning, pairing, scattering and velocity publication. Setup is
outside the timer.

| Local profile | Grid | Occupied cells | Markers per occupied cell by species |
| --- | --- | ---: | --- |
| Single | 1024 | 1,024 | 8 of equal weight |
| Mixed | 32² | 1,024 | 8, 4, 1, 2 with the fourth species neutral |
| Balanced | 16³ | 4,096 | 13, 5 |
| Clustered | 16³ | 512 | 97, 31 |
| Extreme | 16³ | 1 | 65,537, 3 |
| Production size | 32³ | 32,768 | 25, 7 for 1,048,576 total markers |

The mixed case alternates weights 1 and 2⁻³². Other multispecies cases use
1 and 1/8. The homogeneous Coulomb, BGK and neutral MCC controls use 101,
1,001 and 10,001 markers.

After one warmup the driver alternates first position over five timed pairs
and measures allocated bytes on the seventh call. It checks finite velocities,
exact agreement, RNG state and the next draw. Logs give minimum ns per marker,
raw times, medians, the median paired ratio and the ratio of medians
(reuse divided by default). Preserve zero allocations for ordinary reusable
calls and the existing test budgets. Investigate nonzero scratch bytes before
accepting a workload.

The [peak driver](../benchmark/collision_peak_memory.jl) measures the memory of whole processes. It
compares `143f2892` with the candidate on one runner per precision. Both
checkouts use the same manifest. Each of the 18 profile and storage pairs
runs seven fresh processes per revision in alternating order, at the largest
homogeneous size and for every local case. Processes run one at a time.

Each record holds the package-load peak and, after the Linux high-water mark
is reset, the peaks after setup, warmup and the same six subsequent calls.
`process` is the overall peak and `growth` is the increase over the loaded
package. A metric fails when every candidate value exceeds every baseline
value. With equal distributions that happens once in 3,432 comparisons.
A second live production workload must fail the same comparison, and both
revisions must reach identical velocities and RNG draws. A flat peak can
hide transient allocations.

At `74657157` all 18 pairs of [Float32](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/51250597190/job/158308779790) and all 18 of
[Float64](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/51250597190/job/158308779333) passed, with equal states and with every
control detected. Medians against `143f2892`:

| Type | Process peak | Growth over the loaded package |
| --- | ---: | ---: |
| Float32 | 12.0 to 23.2 MB lower | from 11.3 MB lower to 2.2 MB higher |
| Float64 | 10.5 to 25.8 MB lower | from 12.9 MB lower to 0.004 MB higher |

Earlier revisions failed this gate, mostly on the memory of loading the package. That fell
when the [package solvers](../src/utils/krylov_solvers.jl) replaced Krylov.jl. The image of the
package itself still grew, from 45.7 to 48.0 MB. The [load probe](../benchmark/package_load_memory.jl)
measures only this part, in seven processes per revision.

These measurements establish a baseline for optimization. Require unchanged
seeded results, no allocation or peak memory regression and both time ratios
at most 1.5 against the same policy on the parent revision under controlled
conditions. A hosted comparison of two storage policies alone cannot settle
that revision comparison or qualify coupled production stepping.

[Julia 1.13.5 on `143f2892`](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/49435303756/job/152170583414)
passed 472 assertions. All 30 reusable calls allocated zero bytes in the
warmed allocation sample. The 18 pairs of fresh processes included these
1,048,576-marker observations.

| Type | Median time, reuse / default | Peak RSS in bytes, reuse / default |
| --- | --- | --- |
| Float32 | 159.45 / 169.87 ms | 578,961,408 / 631,799,808 |
| Float64 | 184.33 / 201.24 ms | 627,085,312 / 688,988,160 |

The [revision comparison](../benchmark/collision_comparison.jl) applies both
policies to the baseline and candidate in one process. It resets velocities
and RNGs outside each batch, then compares particle fields, RNG states,
allocation counts and bytes. Each of 60 cases uses 30 alternating pairs
after five warmed batches of at least 50 ms of thread CPU time. Both wall
time ratios must lie in [2/3, 1.5] for identical work, exceed 1.5 for four
doubled-work controls and stay at or below 1.5 for the candidate.

The candidate avoids a second scan of validated species when allocating
workspace. Each cell computes the native scattering coefficient once per
reuse count. A cyclic index traverses the shorter permutation in the original
pair order. Exact variance decisions still use the original physical factors.

[Julia 1.13.5 on `fb08c732`](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/49437589580/job/152178472796)
passed 472 assertions and all 124 timing comparisons against `143f2892`.
The 30 reusable profiles again allocated zero bytes. The ranges below
include both time ratios and both precisions.

| Comparison | Cases | Observed ratio range |
| --- | ---: | ---: |
| Identical work | 60 | 0.8825–1.0214 |
| Doubled work | 4 | 1.9847–2.0117 |
| Candidate | 60 | 0.9278–1.0067 |
| Candidate, extreme occupancy | 4 | 0.9675–0.9863 |
| Candidate, production size | 4 | 0.9384–0.9829 |

After collision storage validation changed, [the run at `11844a67`](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/49456338467/job/152242196653)
passed 514 assertions, 64 timing controls and 60 candidate comparisons.
Candidate time ratios spanned 0.940–1.022 against `143f2892`.

The code at `bdba382c` passed them again with [30 reusable profiles without
allocations](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/51255512865/job/158324860583)
and [all 124 comparisons](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/51255512865/job/158324860979)
with `143f2892`. Identical work gave ratios from 0.985 to 1.100, doubled work
from 1.998 to 2.018, and the candidate from 0.936 to 1.078.

## Isotropization against theory

[`coulomb_isotropization.jl`](../benchmark/coulomb_isotropization.jl) starts one species with the
temperatures 4 and 1 or 1 and 4 across and along an axis. The mean change of the temperature in
one step of any length is an integral over the relative velocity of a pair. For short steps the
integral approaches the rate of the NRL Plasma Formulary: it differs by 2.7% and 3.5% at the
scaled step C = 0.1 and by less than 0.006% at 0.0001, almost in proportion to the step.

[All gates passed](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/51263362860/job/158350489127)
at `3fcb5c1b`. In 20 cases with C from 0.03 to 3 and with weights 1 and 1 or 1 and 1/8, the
measured mean lay within 2.2 standard errors of the integral. These errors were at most 1.6% of
the mean. The same rule refused a rate that is 20% too high in all 12 cases with C up to 0.3,
by at least 14 standard errors.

## Package gates

Record of P02 for the [gates of every package](OPENCODE_IMPLEMENTATION_HANDOFF.md#acceptance-contract-for-every-package).

| Gate | Result | Evidence |
| --- | --- | --- |
| G1 model | pass | The sections above for Coulomb collisions; the docstrings of `collide_bgk!`, `collide_neutral_mcc!` and `ionize_mcc!` for the others. |
| G2 architecture | pass | One angle law in `coulomb_scattering.jl` serves both Coulomb methods. The collisional electrostatic, EMPIC and hybrid models call the public method, and the ionizing model calls the shared neutral and ionization kernels. |
| G3 discriminators | pass | Baseline `143f2892`. [Seeded faults](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/51264598046/job/158354553513) change one operation at a time in the three source files. The tests noticed 48 of 60. The others change only rounding, exact ties, shortcuts to the same result or unreachable values. |
| G4 independent result | pass | Replay of the published laws from recorded random numbers, the drift and diffusion of the Landau operator for unequal masses and weights, and the isotropization above. |
| G5 failure | pass | The tests named "Refused" check that every refusal leaves the particles unchanged. |
| G6 persistence | not applicable | The operators keep no state. Particles and random numbers belong to the caller, and the workspace is scratch. |
| G7 compiler and CI | pass | [Full CI](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/51263021976) at `d1ca1689`. |
| G8 backends | not applicable | This package is serial. Ranks and devices belong to [P03](OPENCODE_IMPLEMENTATION_HANDOFF.md#p03). |
| G9 resources and review | pass | The campaign above, with its limits fixed beforehand. The final review traced the formulas, callers and refused inputs of all three files and removed one check that no input could reach. |
| G10 documentation | pass | This guide, [package status](OPENCODE_PACKAGE_STATUS.md) and [support matrix](OPENCODE_SUPPORT_MATRIX.md). |
