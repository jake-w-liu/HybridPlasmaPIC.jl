# Synchronous implicit electromagnetic collections

`ImplicitEMPICStepper` is an implicit-midpoint Vlasov–Maxwell PIC integrator.
Each step solves the particle velocities and both Maxwell fields together with
a Newton–Krylov iteration. It is separate from the explicit EMPIC steppers,
whose behaviour (including even grids) is unchanged.

See [distributed implicit EM](DISTRIBUTED_IMPLICIT_EM.md) for the 3D
physical-pencil implementation of these equations. The
[CUDA spectral solver](CUDA_IMPLICIT_EM.md) uses a velocity iteration
with Fourier elimination on odd grids in one to three dimensions.
It accepts fixed or [prescribed intervals](CUDA_IMPLICIT_EM.md#prescribing-the-interval)
in both Float32 and Float64.
The [CUDA D1 solver](CUDA_IMPLICIT_YEE_EM.md) uses a staggered Yee grid.
Each solver has its own checkpoint format.

## Supported boundary and API

```julia
state = ImplicitEMPICStepper(g, CIC(), species; c = light_speed)
# Fill state.fields.E/B and the synchronous (integer-time) particle values.
init!(state, species)
step!(state, species, dt)
diag = implicit_em_diagnostics(state, species)
save_checkpoint("state.chk", state, species)
load_checkpoint!(state, species, "state.chk")
archive_run("state.run", state, species; rng_seed = provenance_seed)
load_archive!(state, species, "state.run")
```

Scope:

- Periodic CPU `FourierGrid`, Float32/64, D = 1–3, all three velocity and field
  components. Pass `CIC()`, `TSC()` or `PCS()` as the second argument.
  Both endpoint charges, the midpoint current and both field gathers use
  the same tensor product. If an axis has three cells, distinct cubic
  spline weights can contribute to the same periodic node. The
  [three-cell tests](../test/models/implicit_em_shapes.jl) independently
  sum those periodic images and check the centred Lorentz equation.
- Every grid length must be odd (this avoids non-DC charge modes in the null
  space of the derivative).
- `species` is an ordinary `Vector` of Vector-backed `ParticleSet`s. Charges
  may have either sign, masses are positive and weights nonnegative. Supply
  one Boolean per population with `mobile` to mark charge-only populations.
  They require zero velocities and keep their positions from initialization
  or restore. The default makes all populations mobile. Total represented
  physical charge across all populations must be exactly zero. Empty
  collections give the vacuum limit.
- Nonrelativistic motion, no speed clipping. No collisions, sources, walls,
  subcycling, orbit averaging, MPI or GPU path.
- Normalization `ε₀ = 1`, field energy `(E² + c²B²)/2`; `c` (default 5) must
  be finite and positive at grid precision.

The stepper binds population identity, order and `q/m` at construction, and
counts, weights, IDs and tags at `init!` or restore. Replacing or reordering
populations needs a new stepper. A [different population object](../benchmark/measurements/implicit_clouds_2026_12_29/owners/README.md)
sharing the same arrays is also refused. Any external edit must leave a consistent
synchronous state. Diagnostics, restart and steps check the source bindings,
the last interval's continuity and the field constraints. Without a mobile
marker carrying both nonzero weight and nonzero charge, the two densities
must agree and both currents and their work must vanish. These tests cannot
detect every edit to a transverse current in a charged plasma.

The endpoint charge includes [recovery of signed contributions](EMPIC_SPECIES_IMPLEMENTATION.md#cancellation-between-populations)
at nodes with severe cancellation. A [cold plasma test](../benchmark/measurements/signed_charge_2026_12_27/README.md)
checks that a zero-weight tracer stays stationary through restart,
including when a different marker ordering changes a separately
rounded population density. The same [moving distributions](../benchmark/measurements/midpoint_current_2026_12_27/README.md)
now give zero current in the residual evaluation. The [signed midpoint
check](EMPIC_SPECIES_IMPLEMENTATION.md#signed-midpoint-current) operates
on mobile species before the continuity correction.

An advancing step requires a positive `dt` that increases the clock.
A zero-duration call validates the boundary without advancing. A later
step may use a different `dt` without any phase conversion. Particles, E
and B live at integer times. The stored `J` and `Jraw` are interval-midpoint
data.

## Retaining phase across periodic turns

Use `reduce_turns=true` when a long flight can lose the initial position
or part of the displacement to rounding. For example, a neutral pair
moving at the same velocity in zero fields has zero net current. After
65,536 complete periods its positions should be unchanged.

```julia
using HybridPlasmaPIC
g = FourierGrid((5,), (5.0f0,))
species = [ParticleSet{1,Float32}(1; q, m = 1) for q in (-1, 1)]
for p in species
    p.x[1][1] = 77 / 256
    p.v[1][1] = 5
    p.weight[1] = 1
end
st = ImplicitEMPICStepper(g, CIC(), species; reduce_turns = true)
init!(st, species)
step!(st, species, 65536)
@assert species[1].x[1][1] == 77 / 256
```

The default `reduce_turns=false` first forms the native floating-point
lift, checks its range and wraps the result. In the example the lift
rounds to 327680.3125, leaving an offset of 80/256. This policy keeps
the arithmetic of earlier checkpoints.

With reduction enabled, let v be the stored mean of the opening and
trial velocities. In each periodic coordinate of length L, the two
positions are

```text
xmid = round(mod(x₀ + h v / 2, L))
x₁   = round(mod(x₀ + h v,     L))
```

Each remainder is rounded once to grid precision. A result equal to L
maps to zero. The endpoint uses the original coordinate, so midpoint
rounding cannot change it. This rule applies to short flights too.
It can represent both images even if the unwrapped product overflows.
The other finite-range, nonlinear and constraint gates still apply.

Strictly interior fused multiply-add results need no further work.
Otherwise the solver reduces the signed half-flight in integer multiples
of a power of two. It adds that remainder twice, retaining the exact
intermediate position. Wide exponent differences can require rational
arithmetic. The [checks and measurements](../benchmark/measurements/implicit_em_turns_2026_12_27/README.md)
cover both precisions, both signs of travel, a coupled plasma mode and
restart across processes.

This option preserves the phase of the represented flight. The
velocity mean still rounds to grid precision. The force and raw current
still sample a single midpoint. For rapidly varying fields, check time
resolution independently. For example, a trajectory winding around the
domain may sample the same phase repeatedly. No orbit averaging or
subcycling is implied.

## Actual coupled map

The unknowns are the endpoint velocities of mobile particles and the
endpoint E and B. Each residual
evaluation:

1. Moves mobile particles to the half and full positions with the average velocity.
2. Deposits endpoint charge from all populations and raw midpoint current
   from the mobile populations, then applies the
   spectral longitudinal correction so that the current satisfies discrete
   continuity.
3. Projects the trial endpoint E onto Gauss's law for the endpoint charge and
   makes the trial endpoint B divergence-free.
4. Uses the mean of the old and projected endpoint fields as midpoint fields,
   gathered at the particle midpoints for a Boris-form velocity update and
   used in the curls.

For the serial Fourier curls, a large nearly axial component can leak
into a transverse derivative on a prime-sized grid. Subtracting a field
of the form `e_d f(x_d)` leaves the curl invariant. The solver compares each plane
with its first sample and subtracts that sample in scratch storage
only if the differences are exact. Each plane qualifies independently.
In 1D and 2D a component without a corresponding spatial axis occupies
a single plane. A [uniform transverse field](../benchmark/measurements/implicit_clouds_2026_12_29/gauss/transverse/README.md)
then gives zero curl even on a prime-sized grid.
[The per-plane check](../benchmark/measurements/implicit_dc_2026_12_28/finite/velocity/response/correction/planes/local/README.md)
requires no heap allocations in the measured curls. Gathers still
use the full field. The
[FFT plan sweep](../benchmark/measurements/implicit_dc_2026_12_28/finite/velocity/response/correction/planes/README.md)
checks the signed response and the original constraint bounds.

On a plane or volume, a strong offset can vary along one transverse
axis while remaining constant along the other. It can hide a small
derivative on a different line. Before publication the solver checks
both curls again wherever the nonzero samples on a line have the
same sign, none vanish and the largest magnitude is at most twice
the smallest. Subtraction is then exact. Each derivative can discard
its own line offset. In all dimensions, a one-spacing endpoint change
can disappear from a rounded midpoint. After shifting a line, the
solver restores the discarded part of the endpoint sum before
differentiation. A signed divergence then gives the corresponding
curl component. Both the raw and projected Maxwell rows must pass the
original tolerance. The original residual report remains when both
checks pass. No particle gather or current deposit is repeated.
The [three-point reference](../benchmark/measurements/implicit_clouds_2026_12_29/gauss/device/lines/substeps/pencils/README.md)
uses the two physical endpoints at 256-bit precision.
If a large Maxwell multiplier can amplify a tiny derivative, the
additional check may [scale both transverse inputs](../benchmark/measurements/implicit_clouds_2026_12_29/gauss/device/lines/substeps/pencils/amplified/README.md)
by the same power of two and remove that scale from the multiplier.
An unscaled transform may otherwise round a real update to zero.

Newton and GMRES use signed Maxwell rows for the raw trial fields. The
midpoint curls and the current already use the projected endpoint. For
the final check evaluate these same rows twice, once at the raw unknown
and once at the projected fields that would be published.

```text
rE(F) = [F − E₀ − h(c² curl Bmid − J)] / electric_scale
rB(F) = [F − B₀ + h curl Emid] / magnetic_scale
```

The report's `electric_residual` and `magnetic_residual` each give the
larger infinity norm of the two evaluations. Both must pass the original
nonlinear tolerance. A projection can increase the largest component
even when the unprojected rows pass. At a line search trial with small
enough local raw rows, the solver includes the projected rows in the
maximum before deciding whether to stop Newton. If an accepted update
still exceeds tolerance after projection, iteration continues. The
opening guess and the finite difference probes retain their raw norms.
At final verification an excessive rounded norm raises
`ImplicitEMConvergenceError` with reason `:final_residual` before publication.
For a row that rounds to the tolerance on the final pass, compare the
exact numerator from the represented inputs with the exact product of
scale and tolerance. This also covers a positive defect that rounds to
zero. The check applies to the Boris endpoint difference and both forms
of each Maxwell row. An excess hidden by the rounding rejects that
trial with `:final_domain` and cause `:exact_final_residual` on the
rank that encountered it. The Newton probes still use rounded values.

The solver is the bounded Newton / forward-difference Jv / restarted GMRES /
Armijo algorithm shared with the synchronous implicit hybrid stepper, with the same
[rule for the linear tolerance](IMPLICIT_HYBRID.md#bounded-newton-and-gmres-policy). GMRES
always starts from the exact inverse of the midpoint equations without particles, one block
for each Fourier mode. Light that crosses many cells in a step then needs no iterations of
its own.

If a field varies only along one coordinate, its axial components
have zero curl. The serial and pencil inverses preserve them directly.
The [mixed-wave checks](../benchmark/measurements/implicit_clouds_2026_12_29/axial/planes/mixed/README.md)
show why both forward and inverse transforms of these rows must be
omitted. The pencil solver verifies equality across the full transverse
plane before using this property. For an exactly repeated line,
[the packed solve](../benchmark/measurements/implicit_clouds_2026_12_29/axial/planes/mixed/polarization/README.md)
transforms each independent transverse polarization separately.
A jump across a rank boundary can
still drive a curl even if every rank sees a constant local field.

At a CIC node, different Krylov directions can sample different slopes of
the cloud. The forward difference of the full correction can then miss
the required factor of two reduction in the linear residual. If a linear
iteration remains, both spectral solvers can refine the field rows.
At fixed velocities these rows have the vacuum Maxwell Jacobian. If
that correction falls short, the solver can take the current Boris
kick for the velocity rows, then refine the field rows once more.
Changing only the fields can change the probe length and thus the
rounded particle midpoint. With large weights a one-ulp difference in
velocity can move enough charge to invalidate the correction.

Let `s = max(1, maxabs(z/S))` and let p be a correction in scaled
coordinates. When its largest scaled velocity component exceeds the
nonlinear tolerance or the solver retries a nonzero Boris kick, the
spectral solver probes the full correction if

```text
eps(T)^(3/4) <= maxabs(p) / s <= eps(T)^(1/4).
```

This bounds both the relative displacement and the ratio of machine
epsilon to that displacement by the fourth root of epsilon. At unit
probe length the forward difference plus the base residual equals the
residual of the proposed step in exact arithmetic. If both field
refinements use unit length, fixed particle corrections give the same
deposited charge. Outside these bounds a retried kick targets a scaled
velocity perturbation of `sqrt(eps(T))`. The step can increase to at
most `eps(T)^(-1/4)` times the usual step. The Arnoldi directions keep
the original probe rule.

A converged line trial can leave a streaming velocity unchanged,
reverse its impulse or overshoot by at least the full impulse. The
solver can spend remaining iterations on a Boris kick rounded once
and up to three field refinements. It also tries this correction
when both native half kicks round away but the trial velocity moves.
A replacement must pass the factor of two linear test, the original
nonlinear tolerance and the endpoint gates. Its maximum velocity
residual cannot increase. The original Boris map still determines
that residual. [An earlier 1,440-case
comparison](../benchmark/measurements/implicit_dc_2026_12_28/finite/velocity/response/README.md)
removed eight reversed responses without changing the 74 refusals.
At high weight contrast, even correct signs and a small equation
residual can coexist with an inaccurate signed kinetic energy change.

A line trial can also meet the normwise tolerance while missing
the entire impulse of a streaming component. If the velocity error
is at least the size of that impulse, the solver may propose a
single-rounded kick and correct the field rows with the vacuum
inverse. The alternate needs the same verified linear reduction,
raw and projected residuals, exact boundary checks and physical
constraints. It uses the remaining linear budget. If both half kicks
round away but the trial moves, the solver also checks this proposal.
[The three-cell test](../benchmark/measurements/implicit_dc_2026_12_28/finite/velocity/response/correction/acceptance/README.md)
still has a wrong sign of the Float32 kinetic change with linear
budgets of one and two.

On a Float32 line with nonzero initial axial field, a current impulse
of at least 64 opening electric scales triggers a double-precision
longitudinal projection. The transform scratch and plans are reused.
If even the nearest axial field cannot meet the Ampère row at fixed
velocity, a first full trial can move a resolved streaming kick by
one velocity spacing. The [three-step history comparison](../benchmark/measurements/implicit_dc_2026_12_28/finite/velocity/response/correction/README.md)
found 380 completions among 496 histories, up from 318.
A [fixed-velocity retry](../benchmark/measurements/implicit_dc_2026_12_28/finite/velocity/response/correction/fixed/README.md)
raised the count to 408. A [second axial proposal](../benchmark/measurements/implicit_dc_2026_12_28/finite/velocity/response/correction/fixed/opposite/README.md)
tries the opposite neighbor of the full kick if both currents lack a
representable endpoint field. It raises the count to 416 with no loss
of earlier successes. All 496 first steps succeed. Of the 80 remaining
refusals, 24 have no field and current pair in the observed binades.
The bounds and line search remain unchanged.

When a coherent shift cannot resolve the current, the serial
[stream correction](../benchmark/measurements/implicit_dc_2026_12_28/beams/README.md)
tries the two directions independently at the peak marker weight.
It stays within one velocity spacing and the original linear
budget. A three-node Float64 line also has a direct inverse
derivative with certified component rounding at high current.
The history sweep reached 441/496 and a wider Float32 study
reached 4,476/5,400. For the extra 221 wider completions, all
signed work checks passed but the stored kinetic change differed
by up to 18.42% from the 256-bit midpoint solution. An
[earlier projection check](../benchmark/measurements/implicit_dc_2026_12_28/beam_projection/README.md) lowered
that maximum to 11.02%. Across the older 4,255 accepted rows,
66 kinetic changes had the wrong sign and 2,004 rounded to zero.
Particle work retained its sign throughout. Use the separate
stored energy and work diagnostics when the net impulse is small.

On a three-node Float64 line starting with zero axial field, the
[opening correction](../benchmark/measurements/implicit_dc_2026_12_28/beams/opening/README.md)
tries the once-rounded kick when the peak raw axial current exceeds
64 times the corrected peak. Small velocity differences can otherwise
move the next projected field outside the error budget. The sweep
then completed all 16 Float64 histories and 426/480 Float32 histories.

In 24 of the 54 single-precision refusals the
[represented Ampère row](../benchmark/measurements/implicit_dc_2026_12_28/beams/reach/README.md)
forces at least 39.52% relative field error against a 256-bit
midpoint reference for the stored opening. In a separate set of
4,476 successful continuations, 1,564 had a kinetic change error
of at least 50% for every combination of axial velocities within
two Float32 epsilons of the reference. The kinetic bound concerns
the error magnitude. A change of sign requires a separate check.

The [balanced pair check](../benchmark/measurements/implicit_dc_2026_12_28/beams/reach/paired/README.md)
covered the 54 Float32 refusals. A pair of equal weights with
opposite velocities can move together at an impulse of two
velocity spacings. The leading terms in the change of kinetic
energy cancel. Two more histories then complete all three steps,
for 444 of 496. In the other 28 cases beyond the global field
bound, no correction within two Float32 epsilons of the reference
velocities meets the raw field, projection and one-epsilon velocity
requirements together. This result concerns the serial axial
correction at the stored opening. The public nonlinear tolerance
is larger. New stress cases still had up to 12.75% relative error
in kinetic change.

For extremely small fields, every stencil product can round to
zero even when the full Lorentz kick is representable. The serial
and pencil gathers [recompute affected components](../benchmark/measurements/implicit_clouds_2026_12_29/range/README.md)
from the represented weights and fields. The check also covers a
finite result after overflow in an intermediate sum. An independent
circular wave with two offset mobile species gave TSC and PCS time
orders of 1.9716–1.9932 on the serial grid and on 2, 4 and 8 ranks.

A nonfinite charge or current deposited by a serial trial is a
[trial range failure](../benchmark/measurements/implicit_dc_2026_12_28/finite/velocity/response/correction/README.md#charge-and-current-outside-the-representable-range).
An initial failure rejects the solve without changing the accepted
state. A finite-difference probe can shrink within the configured
`max_jv_shrink` limit. Both probes count as residual evaluations.

When velocity rows have converged, the solver may try a vacuum
correction at fixed velocity before rejecting a linear solve or
halving a rejected full line trial. Each extra
action counts against `max_linear` and appears in `linear_iterations`.
The full forward difference must pass the same factor of two check for
any direction entering line search. The Armijo, backtracking and physical
checks still apply. [The three-plane study](../benchmark/measurements/implicit_dc_2026_12_28/finite/velocity/README.md)
records the original failures. [Larger weights](../benchmark/measurements/implicit_dc_2026_12_28/finite/velocity/weighted/README.md)
test the bounded probe, the physical current from the represented
sources and the difference from the continuous reference separately.

Set `component_forcing=true` to cap the absolute GMRES target at one
quarter of the largest normalized equation defect at each Newton step.
At high particle counts the Euclidean norm can be dominated by many
similar particle equations. The field defect can still be too large
for the line search. The [cold plasma sweep](../benchmark/measurements/implicit_em_turns_2026_12_27/forcing.md)
passed at all ten occupancies with this option. The original control
missed six. The cap can require additional Krylov iterations.

The default settings follow.

| Keyword | Default |
| --- | --- |
| `nonlinear_rtol`, `nonlinear_atol` | `sqrt(eps(T))`, `64eps(T)` |
| `max_newton`, `max_linear`, `memory` | 20, 200, 20 |
| `max_backtrack`, `max_jv_shrink` | 12, 8 |
| `constraint_rtol`, `constraint_atol` | `256eps(T)`, 0 |

A component independent of its own coordinate has zero derivative
in the divergence. Its transverse variation can hide a small longitudinal
pulse in the FFT. For E, B and J the solver treats each line along the
derivative axis separately. If the range on a line is at most √ε times
the magnitude of its maximum, the solver subtracts that maximum in
scratch. The subtraction is exact. The [pulse controls](../benchmark/measurements/implicit_clouds_2026_12_29/gauss/README.md)
cover initialization, accepted states and restart.

On a plane or volume a vector with each component constant along
its derivative lines has exactly zero divergence. When the required
divergence is also zero, the solver keeps the vector exactly. This
avoids an FFT projection that could introduce a longitudinal error.
The test applies to the seed and to each nonlinear trial. It requires
zero deposited charge for E and unchanged charge at every node for
the raw current. B always has a zero divergence target. The residual
and endpoint checks still apply.

Continuity, Gauss and `div B` defects are gated separately against fixed
opening scales. In both the serial and pencil solvers, Gauss and `div B` must
also pass at the closing scales before publication. The charge scale is
the largest of one, the total absolute particle charge per cell volume
and `max |div E|`. The magnetic scale is `max(1, max |B| / min(dx))`
using the largest absolute component. A shrinking field can make this
second check stricter. The report keeps the opening scales and normalized
defects. A failed nonlinear solve throws `ImplicitEMConvergenceError`
and leaves the previous boundary intact. A completed directional probe
or rejected line trial supplies the residuals in the error. Incomplete
evaluations can leave infinite values. Backtracks count actual halvings.
The solver makes no automatic
timestep retry. Intermediate curls, FFTs, currents and gathers
must stay finite.

### Exact maximum continuity defect

The solver compares `abs(ρ₁ − ρ₀ + h div J)` across the grid. Under
nearest rounding with gradual underflow, an error-free addition first
tests whether the density difference is representable exactly. For
these cells one fused multiply-add gives a rounded absolute defect.
Monotonicity excludes strictly smaller rounded candidates. Ties, lost
tails and nonfinite differences still enter the exact rational
comparison. The test changes no threshold.

[Direct rational comparisons](../benchmark/measurements/pencil_exact_moments_2026_12_28/oracle_serial.jl)
include a final tiny tail competing with the first of 2,048 cells,
shuffled magnitudes, cancellation and subnormal values. The
[arithmetic checks](../benchmark/measurements/pencil_exact_moments_2026_12_28/mo188arithmetic.txt) passed
4,610 assertions per precision across continuity and product rounding.
The [spectral solver suites](../benchmark/measurements/pencil_exact_moments_2026_12_28/mo188serial.txt)
passed 1,108 assertions.

## Work and diagnostics

Each step stores an `ImplicitEMSolveReport` with residuals, scales, iteration
and backtrack counts, constraint defects and exact rational energy and
momentum changes. The energy change splits into four signed terms:

- Particle map defect: `ΔK` minus particle electric work.
- Pairing defect: particle work minus raw grid-current work.
- Continuity-correction work: raw minus corrected grid-current work.
- Field defect: `ΔU` plus corrected grid-current work.

The continuity correction changes the current spatially, so its work can
persist as `dt → 0` at fixed mesh and is not removed by a tighter nonlinear
tolerance. This differs from the compatible interpolation behind the energy
theorem of
[Angus et al. (2023), Eqs. 9–11, 18–19](https://debog.github.io/Files/2023_Angus_EtAl_JCP.pdf).
The scheme makes no exact energy or momentum conservation claim.
In the [homogeneous high-contrast control](../benchmark/measurements/implicit_dc_2026_12_28/finite/velocity/response/correction/README.md#storage-error-in-kinetic-energy)
the exact change of −2.624 per cell became +2557.376 after rounding
the individual velocity endpoints to their nearest Float32 values.
The solver reproduced those endpoints. Float64 recovered the correct
sign and the change to within 0.000001 on the same input. Check the
map defect and repeat with finer velocity precision when a net change
depends on cancellation between much larger transfers.
`implicit_em_diagnostics` rounds the exact reservoirs for display and keeps
overflow as `Inf`.

## Publication and persistence

One stepper permits one caller at a time. All validation and the complete
solve finish before a single commit; a failed step leaves public fields,
particles, bindings, clock and report unchanged.

Checkpoints use integrator `:implicit_empic_midpoint`. The default policy
uses schema 1 with all mobile populations and schema 2 with a charge-only
population. The corresponding schemas for `reduce_turns=true` are 3 and 4.
Component forcing adds four to the schema. These eight CIC schemas are
unchanged. TSC adds eight to the corresponding CIC number, PCS adds
sixteen. The [restart and migration checks](../benchmark/measurements/implicit_clouds_2026_12_29/README.md)
cover both precisions and all three shapes. Choose the same policies
on restore, including for archives. They save E,
B, J, Jraw, `rho_n`, `rho_np1`, ordered particles with provenance, the fixed
configuration and solver policy, the clock and the last report. Solver plans,
iterates and warm starts are not saved. At step 0 the currents and history
must be zero and the two charge snapshots equal. There is no RNG;
`rng_seed` is provenance only. Raw checkpoints are written atomically without
a checksum; `archive_run` adds the archive checksum.

Restore requires the same grid, precision, `q/m`, shape, solver and constraint
policy, population count and order, and the mobility mask. It deposits charge
in private storage to check the saved endpoint. For a completed step, it
checks the saved charge scale against the total absolute particle charge per
cell volume and the opening Gauss constraint. It also checks the magnetic
divergence scale against the opening magnetic amplitude and grid spacing.
These bounds use the available interval data because the opening fields
are absent. The same checks run before the next solve can replace the
opening density. If the cached and redeposited endpoint charges differ
within tolerance, each must satisfy Gauss's law. Restore copies the saved
state verbatim. Payloads from other explicit or hybrid steppers are rejected.

The signed changes and closing particles imply the opening kinetic energy
`K` and momentum `P`. Restore and live validation require
`0 ≤ 2K ≤ 3 M V²`, `|Pᵢ| ≤ M V` and `|P|² ≤ 2 M K` exactly, where
`M` is the total mobile mass and `V` bounds the opening velocity components.
These necessary bounds cannot reconstruct individual opening velocities.

The closing field energy minus the signed field change fixes the opening
energy U₀. A reported electric or magnetic scale above one requires at
least one component at that amplitude. All 3N components in each field
are bounded by its scale, where N is the cell count. The magnetic
divergence scale can also fix an amplitude below one. Live validation and
restore apply the resulting energy bounds using the exact cell volume V.

For both midpoint currents J, let W be the corresponding reported grid
work and use a volume-weighted inner product. Then
`2W − h⟨E₁,J⟩ = h⟨E₀ + δ,J⟩`, where δ is twice the midpoint rounding
error. Componentwise, `|δ| ≤ eps(T) max(1, |E₀|, |E₁|)` under nearest
rounding, including subnormals. Thus `‖δ‖² ≤ eps(T)² (3NV + 2U₀ + 2U₁)`.
Applying Cauchy–Schwarz with `‖E₀ + δ‖² ≤ 2(2U₀ + ‖δ‖²)` gives a
necessary check on signed work. A zero current cannot support nonzero
work.

Both recorded works use the same rounded midpoint, so this bound must
also hold for every linear combination of J and Jraw. Write D for the
bound on h²‖E₀ + δ‖² and x and y for their respective values of
`2W − h⟨E₁,J⟩`. The two margins are `D‖J‖² − x²` and `D‖Jraw‖² − y²`.
Their product must be at least `(D⟨J,Jraw⟩ − xy)²` for the quadratic
bound to be nonnegative in every direction. This checks proportional
currents as well. Identical currents require identical grid work.
Other histories can share these bounds.

The initial Newton iterate uses the opening particle velocities. If it
passes without an update, both kinetic energy and momentum must be
unchanged. A nonzero current is still possible for a moving charge.
In this case, if every weighted mobile charge is at rest, the
two charge densities must agree and the raw and corrected currents
and all three work terms must vanish. More generally, a raw current
component must vanish when no weighted charge moved along its axis.
The longitudinal correction can mix the spatial components only.
If the initial velocities pass without a Newton update and the weighted
charges move only in the extra velocity components in 1D or 2D, the
density stays unchanged and the corrected spatial current must vanish.

When both field energies vanish, the electric field is zero at every
node of both endpoints. All three electric work sums must then vanish,
even with a nonzero current. If the initial Newton iterate passes, the
velocity and Faraday residuals must also vanish because the raw trial
equals the opening state. The raw and projected Ampère rows
then coincide. The maximum absolute corrected current times the step
duration, divided by the electric scale and rounded once, must equal
the reported electric residual. This also allows a real current on a
short interval. The checks apply at live boundaries and on restore.

The Maxwell endpoint check itself keeps the checkpoint schemas. Earlier reports
contain only the raw Maxwell norms. Restore retains the saved report
because the opening fields needed to repeat the check are absent. The
next step checks both pairs of fields.

## Tests and limits

The [shared Maxwell check](../test/support/implicit_em.jl) uses a neutral
pair at every cell center on a 5³ grid. An oblique velocity wave with
wave vector proportional to (1, 1, 2) makes either the raw or projected
Ampère row larger, depending on the velocity direction. Starting from
zero fields and accepting the initial Newton guess gives an independent
comparison of `h J` with `E₁ + h J`. A subsequent longitudinal magnetic
perturbation passes the divergence gate but fails Faraday's law at the
projected endpoint. The test checks rollback of the previous work report,
particles, fields and clock, then retries with a smaller perturbation.

At `7da6b5fc`, a vacuum wave could finish a step and then fail its
first diagnostic at the new magnetic scale. On three cells per axis
with `dx = c = 1/8`, start from zero E and
`Bx = −By = sin(2π(i+j)/3)` at zero-based nodes. The remaining component
is zero. Use nonlinear absolute tolerance `1e-10`, zero relative tolerance
and zero absolute constraint tolerance. These Float64 results use
Julia 1.13.5 with one thread and `-O0` on Windows.

| Solver | Step | Relative constraint tolerance | Reported div B | At closing scale |
| --- | ---: | ---: | ---: | ---: |
| 2D serial | 0.5968310365946076 | 6.716 × 10⁻¹⁶ | 1.399 × 10⁻¹⁶ | 9.692 × 10⁻¹⁶ |
| 3D, two CPU pencils | 0.238732414637843 | 7.564 × 10⁻¹⁶ | 6.619 × 10⁻¹⁶ | 8.510 × 10⁻¹⁶ |

The corrected solvers rejected both steps before publication. Diagnostics
and a zero step still succeeded. Explicit retries at one quarter and one
half of the respective intervals succeeded. These near-roundoff numbers
depend on the transforms. The [serial](../test/models/implicit_em.jl)
and [pencil](../test/mpi/pencil_implicit_empic.jl) tests also impose a
known defect on a private candidate. On the pencils one rank has the
largest field and a different rank has the largest defect.

`test/models/implicit_em.jl` compares single steps in 2D with an independent dense
form of the midpoint equations, with two mobile species and a fixed charge. It also
covers the constraint tolerances, restarts, damaged checkpoints, failed solves and
refused arguments.

[`implicit_time_to_error.jl`](../benchmark/implicit_time_to_error.jl) follows a plasma
oscillation across a magnetic field while light crosses many cells in each step. The order
rises to 1.96 at the shortest steps. In [one run](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/51395581843) the errors 0.1, 0.01 and
0.001 took 0.087, 0.31 and 0.63 s, or 0.085, 0.23 and 0.41 s with `nonlinear_rtol = 1e-5`. The
explicit model has to resolve the light and took 0.17 s for an error of 7e-5. The implicit model
is thus faster only if errors of a few percent suffice. Before the vacuum inverse it took
more than 11 s for each error.

[`implicit_dispersion.jl`](../benchmark/implicit_dispersion.jl) follows the four oblique waves
of cold electrons in a plane and compares them with the linear equations.

Not established: nonlinear stability at large steps. The [gate record](IMPLICIT_YEE_EM.md#package-gates)
covers this model too.

## Separated electric and magnetic scales

Packing the two right-hand sides into one complex signal can erase
the smaller Fourier mode. The [vacuum inverse](../benchmark/measurements/pencil_independent_2026_12_28/vacuum/README.md)
separates the spectra at extreme scales. The solver returns to the
represented factors when the wave parameter, field ratio or direct
coefficient loses range. It also checks intermediate cross products
before a large ratio can amplify rounding loss. The split solve needs
three extra local spectra. The [exact homogeneous reference](../benchmark/measurements/pencil_independent_2026_12_28/homogeneous/README.md)
checks both velocity blocks, the fields and currents, followed by
an independent simultaneous solve of all substep endpoints.
