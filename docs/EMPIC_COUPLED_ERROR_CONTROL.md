# Coupled error control for periodic EMPIC

Periodic `EMPIC` and planar `EMPIC1D` collections can advance positions,
velocities, E and B together at one full time level under an adaptive
projected Euler–Heun pair. The embedded defect sets the step size. Planar NGP
uses a separate one-sided owner model, `PlanarNGPEMPICStepper`, described in
the second half of this guide. Both run on CPU with Float32/Float64 Fourier
grids.

Sources: `src/models/empic_coupled_error_control.jl`,
`src/models/empic_radix_fft.jl`,
`src/diagnostics/empic_coupled_error_control.jl`,
`src/diagnostics/empic_coupled_effectivity.jl`,
`src/io/empic_coupled_error_control_checkpoint.jl`, and the
`src/models/empic_ngp_*.jl` files with
`src/io/empic_ngp_persistent_checkpoint.jl`.

## Select the policy

Pass `species_dt`, `event_budget` and `error_control` together to the `EMPIC`
or `EMPIC1D` constructor. The policy supports CIC, TSC and PCS. NGP is
rejected with a pointer to `PlanarNGPEMPICStepper`. `species_stride` cannot be
combined with this policy. No setter or restart converts an existing half-step
phase into this one.

The basic proposal is a closed NamedTuple with five tolerance roles.
Supply the keys in this order. A transform option adds one key. The
optional source projection policy follows all other keys.

```julia
T = Float64
proposal = (
    pair=:projected_euler_heun_v1, metric=:component_max_v1,
    domain=:cic_tsc_continuous_v1,
    atol=(x=T(1e-5), v=T(1e-5), E=T(1e-5), B=T(1e-5), clock=T(1e-12)),
    rtol=(x=T(1e-3), v=T(1e-3), E=T(1e-3), B=T(1e-3), clock=zero(T)),
    h_min=T(1/65536), h_max=T(1/128), max_trials=1024,
    max_force_evals=100_000, max_deposits=1_000_000,
    max_fft_calls=100_000, max_report_cells=2_000_000,
)
```

For `shape=PCS()`, set `domain=:pcs_continuous_v1`. CIC and TSC use the
domain shown above. The domain must match at construction, schedule changes
and restart. Choose tolerances for your units and problem.
Each `atol` must be finite and positive after conversion to `T`; each `rtol`
must be in `[0,1)`. For different particle scales, any `atol.x`, `atol.v`,
`rtol.x` or `rtol.v` can be an immutable tuple ordered like the constructor's
population list, with an entry for each slot. Scalars apply to every mobile
population. Field and clock tolerances are scalar. The separate planar NGP
controller uses scalar tolerances.

`0 < h_min <= h_max`, both resolved in `T`. Each budget is
a positive integer that fits in `Int`. The policy requires nearest rounding
and gradual underflow (no flushed subnormals). For range-guarded current
and constraint projections, append `extended_spectral_range=:integer_fft_v1`
to the proposal. This preserves the longitudinal null field during planar
initialization and uses [fixed-point recovery](EMPIC_SPECIES_IMPLEMENTATION.md#cancellation-in-the-range-fallback)
on grids with an axis outside 1, 2 or 4 cells. Each nontrivial forward or
inverse grid transform costs one `fft_calls` unit, including a transform
that uses padded convolutions internally. Skipped zero transforms cost
nothing. The cap counts transforms, so it cannot bound elapsed time.
The earlier `extended_spectral_range=true` option retains the banded FFTW
path and its sensitivity to cancellation. Both options leave ordinary
in-range FFTs unchanged.

### Fix the order of Fourier arithmetic

On grids whose axes are all powers of two, including 1, append
`spectral_plan=:fixed_radix2_v1` to the basic proposal. This option
supports both pairs, continuous shapes, scalar and population tolerances
and one to three dimensions. Use it when the destination may have
different FFTW wisdom. It uses the ordinary range policy and cannot
be combined with `extended_spectral_range`.

```julia
fixed = (; proposal..., spectral_plan=:fixed_radix2_v1)
```

Pass `error_control=fixed` in the constructor below. This gives the
controller its own Fourier grid with the supplied geometry, fresh
scratch and [fixed transform plans](../src/models/empic_radix_fft.jl).
The supplied native grid and FFTW wisdom stay untouched. The public
model and trial stages share the controller's grid. Use `st.g` for
operations that need the same arithmetic. Avoid concurrent use of
that grid's scratch.

The plan computes roots once from the integer series with
`2precision(T) + 64` fractional bits, rounds them to `T` and applies
radix-2 butterflies along each axis in order. Inversion conjugates the
input and output and divides by the total cell count. Each transform
retains its existing budget charge. The root tables occupy one complex
value per axis point. This fixes the transform order and still incurs
floating-point roundoff. It provides no additional range or cancellation
guarantee. The basic proposal keeps using the supplied FFTW grid.

### Stabilize charge, current and Fourier projections

For a new continuous-shape run, append `source_projection=:stable_v1`
as the last key. It works with the basic proposal, either extended
range policy or the fixed radix-2 plan.

```julia
stable = (; proposal..., source_projection=:stable_v1)
fixed_stable = (; fixed..., source_projection=:stable_v1)
```

Pass the chosen proposal as `error_control`. This policy uses
[signed charge recovery](EMPIC_SPECIES_IMPLEMENTATION.md#cancellation-between-populations)
where populations nearly cancel. It includes cumulative cancellation
across three or more contributions. [Restart tests](../benchmark/measurements/cumulative_charge_2026_12_27/README.md#a-tracer-and-saved-endpoints)
show that a saved `stable_v1` endpoint carrying the old charge error
can fail replay. In that case recompute from consistent initial data.
Schemas 4–35 keep their previous arithmetic.

The policy sums mobile currents across all
populations before rounding. The vector solver uses a double-double
estimate with a rounding bound and an exact sum wherever that bound
cannot certify the result. The planar solver sums both transverse
current and the longitudinal mean exactly before rounding.

On an axial Fourier mode, the constraint determines the longitudinal
field or current independently of the seed. Nearly longitudinal oblique
modes use the [stable modal projection](EMPIC_SPECIES_IMPLEMENTATION.md#nearly-longitudinal-field-and-current-modes).
The same arithmetic applies during initialization, both trial stages,
constraint checks and replay. The transform count for a given projection
is unchanged unless the corrected values change a range decision or the
controller takes a different trial. Each current evaluation still counts
three deposited components per mobile marker or two in the planar
solver. The [measurements](../benchmark/measurements/coupled_projection_2026_12_27/README.md)
cover work counters, time, memory and restart. Roundoff in the forward and inverse
transforms can still affect the final field. The separate one-sided NGP
controller does not accept this option.

### Construct a coupled model

```julia
using HybridPlasmaPIC
g = FourierGrid((8,), (one(T),))
a = ParticleSet{1,T}(1; q=T(-2), m=T(3))
b = ParticleSet{1,T}(1; q=one(T), m=T(5))
a.x[1][1], a.weight[1], a.v[1][1] = T(7/32), T(1/2), T(1/16)
b.x[1][1], b.weight[1], b.v[1][1] = T(21/32), one(T), T(-1/32)
species = [a, b]
st = EMPIC(g, species; c=one(T), shape=CIC(),
    species_dt=T[1/8, 3/16], event_budget=1024, error_control=proposal)
fill!(st.E[2], T(1/32))
init_empic!(st, species)
step_empic!(st, species, T(1/64))
diag = electromagnetic_diagnostics(st, species)
```

Particles need finite positions and velocities, finite nonnegative weights,
finite charges and positive masses. Fixed populations need zero velocity and
`species_dt=0`; they deposit charge and do not move. Empty populations and
zero-weight mobile markers are allowed; mobile markers enter the force and
error checks regardless of weight.

## The actual coupled pair

`init_empic!` takes full-time x, v, E and B, prepares the charge/Gauss state
and starts the controller clock at zero. There is no velocity or magnetic half
prime: `phase_policy=:full_time_coupled` and the velocity and magnetic time
offsets are zero. The planar model keeps its usual polarization (stored
`v_z=0`).

Each trial picks an exact source-calendar gap bounded by the next mandatory
deadline and the proposed interval, then one represented step `h::T`. Both
branches use the same `H=Q(h)`:

1. Gather and deposit at the origin; form Euler x, v, B.
2. Deposit the Euler charge, correct its current through the continuity
   projection, and complete Euler E.
3. Use the stored Euler state for the second force/current stage.
4. Form Heun from the origin and both stages, deposit its own charge,
   correct its averaged current and complete its E/B update.

Only an admitted Heun branch is published. Euler and Heun usually end with
different charge but share the source endpoint, `h`, inventory and phase.

### Optional second Maxwell correction

For CIC, TSC or PCS, select `pair=:projected_euler_heun_icn_v1` to take
one further trapezoidal iteration on the fields. The particles, endpoint
charge and projected current keep their Heun values. The field update
starts again from the origin and averages the opening curls with the
curls of the first corrected fields. The low branch stays Euler. The
embedded estimate, work and constraints use the final corrected fields.
The extra FFT calls and report storage count against the same caps.
The interval retains the first corrector's rounding errors in
`rows.predictor`, its curls in `rows.curls` and the final rounding
errors in `rows.high`.

For a transverse wave in vacuum, write `z = -im*c*|k|*h`. Applying the
trapezoidal iteration to the Heun transfer `1 + z + z²/2` adds `z³/4`.
The squared gain becomes `1 - |z|⁴(4 - |z|²)/16`. The wave is damped
for `0 < |z| < 2` and grows for `|z| > 2`. This bound applies only to
the homogeneous Maxwell part. The stepper does not impose a spectral
step limit. The default pair retains its original transfer.

Nonrelativistic force uses the exact scaled `q/m` increments. Relativistic
force uses physical velocity:

```text
Delta v = H*q/(m*gamma) * [E + v × B - v*(v·E)/c²]
```

Every relativistic stage and output must have rounded normalized squared
speed strictly below one. Velocities are never clipped or renormalized.

On effective Fourier range modes, with `G=-i*k/|k|²` and `P=I-G*D` built from
the stored `kvec` (including its Nyquist zeros), the consumed current is

```text
J = P*Jraw - G*(rho_end - rho_start)/H.
```

The high-minus-low longitudinal field therefore includes
`G*(rho_high-rho_low)`. True DC raw current stays physical; non-DC current on
all-zero-effective-k modes is suppressed. Gauss is enforced on range modes;
DC charge and excluded density modes are reported separately.

## Norm, cuts, clocks and retries

The error norm is the component maximum over all mobile positions, all three
velocity components and every represented E/B component. Velocity and field
scales are `atol+rtol*max(abs(start),abs(low),abs(high))`; the position scale
is `atol_x+rtol_x*L_d`, applied to the lifted high-minus-low displacement.
Population-specific particle scales enter the same maximum and are reused
when measuring effectivity against the detached reference. The controller
uses the raw embedded difference to decide whether to accept a trial.

CIC and PCS use integer cell cuts. TSC uses half-integer cuts. All three
admit seam crossings. All
stages use the actual rounded stencil; there is no smoothing. Ideal and
represented branch travel must each stay below `L/4`, and the branch
separation below `L/2`, so the torus distance is unambiguous.

The clock role measures actual-`h` minus calendar gap, public rounded clock
increment minus `h`, and their sum. Source time advances by the exact gap;
public time accumulates rounded additions. Species deadlines and base
partition edges are mandatory, but every trial evaluates both force stages
for all mobile species. A deadline at the right edge of a call stays pending
until the next positive call. A zero-duration call validates and changes
nothing.

A trial is accepted when `norm <= 1` and every finiteness, constraint, speed,
travel, clock and budget check passes. A retryable rejection discards both
branches and retries half the gap from the same origin. After acceptance the
next proposal is `2h` when `norm <= 1/4`, otherwise `h`, clamped to
`[h_min, h_max]`. A mandatory gap below `h_min`, or an exhausted budget, fails
the call. Internal errors propagate; they are not turned into retries.

## Receipts, budgets and persistence

`electromagnetic_diagnostics` returns, among others:

| Key | Meaning |
|---|---|
| `last_error_control_report` | last call's accepted `intervals`, bounded rejection and deadline receipts, branch states, norms and costs |
| `error_control`, `controller_next_h` | future proposal and next interval hint |
| `admission_control` | the proposal that admitted the current state and report |
| `nominal_H`, `last_deadline`, `next_deadline` | nominal species calendar |
| `source_time`, `actual_elapsed`, `public_clock_defect` | the separate clocks |
| `field_defect`, `particle_defect`, `coupling_defect`, `physical_work_defect` | signed work ledger |
| `cumulative_costs`, `spectral_signature` | spent budgets and operator identity |

The field, particle and coupling defects sum to the reported total energy
change. These are accounting identities; they do not imply conservation or
stability. Rejected trials spend budget but contribute no physical work.
Budgets count trials, force evaluations, deposition contributions, FFT plan
calls (including replays) and retained report cells. FFT counts are not CPU
time or memory measurements.

When a step first produces its report, `verification_costs` counts the
replay of the accepted intervals and the final state checks. Radiation also
replays refusals at that point. Every later reader replays all trials,
including each refusal from its original starting state. A change to the
reason, location, defect or cost invalidates the report. The reader pays
for this work from its own budget. For example, a nonradiating first step with
one rejection and three accepted intervals spends seven trials on the
step and its verification. Diagnostics then spend four trials on replay.

The budget charges the full public record. For continuous shapes with
particles in the primary box and no radiation, the live record keeps the
two field samples, both branch endpoints and their winding numbers. A
bounded calculation accepts a velocity or position only when the rounding
is determined. Ambiguous cases use the exact force and displacement.
Diagnostics and checkpoint writers reconstruct the increments, wrapped and
lifted coordinates, cuts and stencils. They compare those results with the
stored endpoints before returning them. Neither reconstruction nor replay
writes into the stored endpoints. Radiation and one-sided NGP keep their
full stage data throughout.

`set_empic_schedule!` (EMPIC) and `set_empic1d_schedule!` (EMPIC1D) accept a
new complete `error_control` proposal and the persistent keywords
(`species_dt`, `species_adaptive`, `species_dt_min`, `schedule_limits`,
`event_budget`). Pair, metric, domain, source projection, spectral plan,
range and the use of population tuples for particle tolerances are fixed.
Updates affect future choices.
Pending deadlines and the existing report keep their original
admission. All fallible work finishes before publication, so a late failure
leaves the whole call unpublished. States that share a grid and its FFT
scratch must not be used concurrently.

Raw `save_checkpoint` and checksummed `archive_run` store schema 4 for
scalar tolerances or schema 5 with extended spectral range. Schemas 6 and 7
are the corresponding population-tolerance modes. PCS adds four to each
schema (8–11) and replays the cubic stencil receipt. Fixed-point recovery
uses 12 and 13 for CIC/TSC with scalar and population tolerances respectively,
or 14 and 15 for the corresponding PCS modes. The additional Maxwell
correction adds 12 to each native schema number (16–27).
The fixed radix-2 plan uses schemas 28–31 for Euler–Heun and 32–35 with
the second Maxwell correction. Within either group, add two for PCS
and one for population tolerances. Stable source projection adds 32
to the corresponding schema number, giving schemas 36–67. All variants use
`schedule_policy=3` and `phase_policy=:full_time_coupled` and store full-time
primaries, source state, spectral-operator signature, clocks, calendar,
future and historical controller state, the bounded report and the ledger.
Restore requires matching pair, source projection, spectral plan, range
and population tolerance policies. It replays the last report and publishes the saved phase without
re-solving or re-priming.
Schemas 1–3 and other operator signatures are not migrated. Uninitialized
seeds restore as uninitialized. Files in schemas 4–35 replay their earlier
charge, current and projection arithmetic. Changing the source projection
requires a new run. Native FFT plans and wisdom are not saved. Replay
must agree on the destination.

A [checkpoint cost study](../benchmark/measurements/coupled_empic_history_2026_12_28/README.md)
counts one actual replay per save or restore. The live writer captures
the population references under the model lock before replaying.
The reader checks the original storage graph, validates the detached
copy and reserves space before publishing. The first trial must begin
with initialized charge and current. Later cost totals must account
for the accepted trials and their verifications. Only the latest macro
has individual trial records.

Fixed-plan files include the policy and a digest of the root tables in
the spectral signature. The destination regenerates the tables when its
model is constructed and verifies them before replay. A changed root,
mixed policy or differing trial prevents publication. Old files require
their original policy. To start a new run with fixed arithmetic, select
the plan before initialization.

[Six x86 jobs](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/51506895788)
on AMD Zen 3, 4 and 5 produced the same forward and inverse transform
fingerprints in both precisions on nine grids. On
[Arm Neoverse N2](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/51508405684)
both fingerprints agreed on 8, 12 and 8×8. They differed in at least
one precision on 64, 100, 1024, 32×32, 16³ and 10³.
[The test](../benchmark/transform_bits.jl) probes one input per grid.
A matching fingerprint alone cannot certify a restart.

FFTW wisdom in the reader can affect replay even on the writer's CPU.
In a [Windows replay study](../benchmark/measurements/coupled_2026_12_27/planner.md),
each of two fresh readers reproduced the saved state and the next step
for all 40 files with empty wisdom. After training FFTW on the destination
sizes, each reader reproduced eight files and rejected 32 when the accepted
trial changed. The failed loads preserved the destination state. For a
reproducible run, construct the writer's and reader's grids in fresh
processes with the same FFTW build and thread count before importing
wisdom or timing other plans. Check the actual continuation on the target.

With [fixed radix-2 plans](../benchmark/measurements/coupled_2026_12_27/radix.md)
the default and generic Julia CPU targets each continued all 40 files
after FFTW training, including radiating and collisional runs. The
native probe changed in nine of the 20 profiles. The reader also
continued all 48 earlier files covering schemas 4–27 with empty
wisdom. The fixed-plan tests cover Float32 and Float64 in one to
three dimensions. [Linux checkpoints from AMD x86-64 and AArch64](../benchmark/measurements/coupled_2026_12_27/radix.md#linux-writers-and-windows-reader)
continued exactly on Windows Intel x86-64 for all 72 deterministic
files including radiation. The eight stochastic files were rejected
under the collision model's same-platform rule with the reader state
unchanged.

Compositions:

- Full-time Coulomb collisions at the accepted endpoint:
  [COLLISIONAL_EMPIC.md](COLLISIONAL_EMPIC.md#full-time-coupled-endpoint).
- Radiation drag inside both Euler–Heun stages:
  [RADIATING_EMPIC.md](RADIATING_EMPIC.md).

## Observe temporal true error and effectivity

`empic_error_effectivity(es, species; interval=nothing, refinements=3)`
compares the embedded estimate of one accepted interval of the last call
(default: the last interval in `last_error_control_report.intervals`) with a
substep reference. It does not change state, report or checkpoint.

Use `interval = :` for the whole call. The result contains
`observations` in accepted order and one `costs` record. The routine
checks the accepted history once, then charges every reference substep
to the same historical budget. If the budget is exhausted the operation
fails without publishing a partial result.

From the saved origin, level `l = 1..m` (`m = refinements`, in `2:16`) repeats
the same projected Euler–Heun pair with `2^l` substeps of `h/2^l`, using the
same charge target, radiation coefficients and historical
`admission_control`. Positions compose the exact lifted substep
displacements; velocities and fields are the last substep's Heun branch.
Level 0 is the accepted Heun branch.

Each level reports `low`, `high` and `change = metric(ref(l-1), ref(l))`,
using the controller's component-maximum metric. The extrapolated reference
is

```text
ref* = (4 ref(m) - ref(m-1)) / 3
```

which assumes second-order substep convergence; knot crossings can break that.
`contraction[l-1] = change(l-1).max / change(l).max` for `l = 2..m` should be
near 4 when the assumption holds. Effectivity is
`max(norms.x, norms.v, norms.E, norms.B) / metric(branch, ref*).max` for each
branch. All metrics are exact `Rational{BigInt}`; a ratio with zero
denominator is `nothing`. The result also has `references` (finest and
extrapolated) and `costs = (ready, reference, total)`.

This measures only the temporal error of the same discrete operator (grid,
shape, Fourier symbol, rounding), not the PDE error, and it is not an error
guarantee. An endpoint Coulomb update is excluded. Reference trials count
against the historical work caps (level `l` adds `2^l` trials). A rejected
substep, ambiguous torus separation or exhausted cap throws `ArgumentError`.

The [support-cut test](../test/models/coupled_empic.jl) shows how the
embedded estimate can miss a real error. On an even grid with unit
alternating `Ey`, zero `Ex` and `Bz`, the Fourier derivative vanishes.
A weightless unit-charge, unit-mass tracer moving one cell per unit
time samples `1 − 2|z|` with CIC, where `z` is its offset in cells from
the periodic seam. From `−1/8` to `1/8` both endpoints give the same
force. Euler and Heun each add `3/16` to the transverse velocity, so
the estimated error is zero. Integrating the force gives `7/32`.
The actual error is `1/32`, twice the test's velocity tolerance.

The [effectivity campaign](../benchmark/empic_effectivity.jl) compares
these estimates with a planar plasma oscillation. A complete lattice of
each species produces uniform transverse current. With unit masses and
`vᵧ,s = qₛ u`, the system satisfies `u′ = Eᵧ` and `Eᵧ′ = −(3/4)u`.
The campaign alternates which population has the tighter velocity
tolerance. For CIC, TSC and PCS, it checks both branch errors, the reference
contraction and the observed order of the final field and velocities at
one common time. This uniform mode measures temporal accuracy only.

[Julia 1.13.5 on `30336fc2`](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/49439761776/job/152185881011)
passed 2,291 checks and all 18 oscillation cases. The last refinement
gave observed order 1.971 for the field and 2.030 for velocity across
the three stencils and both population tolerance assignments.

## D1 longitudinal charge-jump operator

The planar NGP model treats a node-to-node crossing as a zero-duration
charge transfer. The NGP cuts are `b_j = (j+1/2)d`; a rightward crossing
moves ownership from node `j` to `j+1`, a leftward one the reverse. The ideal
density jump is

```text
Δρ*[i] = Σ_crossing (q w/d) ([i = to] - [i = from])
```

and the field is updated with an integrated current row `I` (no duration):

```text
I_hat[k] = -Δρ_hat[k]/(ik)   for ik ≠ 0,   I_hat[k] = 0 for ik = 0
E_x^+    = E_x^- - I
```

using the grid's stored derivative multiplier `ik`, including DC and Nyquist
zeros. `E_y`, `B_z` and particle velocities are continuous across the jump.
The signed jump work and its row defect satisfy

```text
W_jump = d Σ_i I[i] (E_x^-[i] + E_x^+[i])/2
ΔU_x   = d Σ_i (E_x^+[i]^2 - E_x^-[i]^2)/2
η_E    = E_x^+ - E_x^- + I
ΔU_x + W_jump = d Σ_i η_E[i] (E_x^-[i] + E_x^+[i])/2
```

checked on exact rationals of the stored values. There is no particle
kinetic impulse, so the jump's uncompensated work appears in the coupling
defect.

`empic1d_charge_jump(grid, Ex_before, rho_before, rho_after; charge_atol=0,
field_atol=0, rtol=64eps(T))` builds this candidate from two density arrays.
The input field must satisfy range-mode Gauss with `rho_before`. Inputs and
FFT scratch are not modified. The result holds both density and field
limits, the represented density delta, the impulse, signed field work and
receipts: `continuity` and `gauss` on nonzero derivative modes, `excluded`
for derivative-zero modes (DC, even-grid Nyquist), and `realness`. A failed
check throws before anything is returned.

`empic1d_charge_jump(grid, Ex_before, species, owners, crossings; mobile,
background_charge, neutralize, charge_atol, field_atol, rtol)` derives both
densities from the markers. Each crossing is `(population, particle, id,
direction)` with the stored UInt64 ID and direction `±1`; the marker must sit
exactly on its half-node cut with outgoing longitudinal velocity. Repeated
rows for one marker are rejected. Pass `owners=nothing` to initialize from
ordinary NGP's upward tie; afterwards pass the previous `owners_after`, which
keeps the true post-crossing owner even when a leftward crossing ends on a
tie coordinate. The result reports `ideal_charge_delta` separately from the
represented density difference. The grid needs at least two cells, a
power-of-two spacing and exact `Q(L) = n Q(d)`.

`empic1d_ngp_localize(grid, species, owners, Ex, Bz, horizon; mobile, h_min,
position_atol, position_rtol, clock_atol, clock_rtol, max_evaluations,
max_crossings)` finds the first crossing group within `horizon` from a
full-time origin. Ex and Bz are sampled at the incoming owner, giving the
exact longitudinal acceleration `a_x = (q/m)(Ex + v_y Bz)`. The trial paths
are

```text
x_E(s) = x_0 + s v_{x,0}
x_H(s) = x_0 + s v_{x,0} + s² a_x/2
```

and roots of `x_H(s) - b_j` are certified with exact coefficients. The plan
has `duration`, ordered `crossings` and a `phase` with exact motion
coefficients, the represented time bracket, root identities, winding and
Euler/Heun positions (`positions[s].euler[p]`, `positions[s].heun[p]`). An
irrational root uses the lower of its two adjacent represented times and pins
the marker to the cut, recording the pin displacement. Simultaneity requires
proof; unordered distinct roots, grazing and reversing crossings are
rejected. A stationary marker on a tie keeps its owner.

After advancing the smooth stages to `plan.duration`, call
`empic1d_charge_jump(grid, Ex_before_jump, accepted_species, plan)`. It
checks identities, weights and positions against the plan and the outgoing
velocity signs, then applies the grouped jump. Every simultaneous
crossing must be present exactly once. The localizer retains the group
size separately from the root and crossing vectors. The jump compares
population, marker and direction with the certified roots and accepts a
permutation without changing the order supplied by the caller.

## One-sided smooth NGP candidate

`empic1d_ngp_trial(grid, species, owners, fields, horizon, error_control;
mobile, c, time, background_charge, neutralize, charge_atol, field_atol,
jump_rtol, max_evaluations, max_crossings)` runs one smooth Euler–Heun
segment up to the first localized crossing or `horizon`, followed by any
crossing group at its end. Pass `fields = (Ex=Ex, Ey=Ey, Bz=Bz)` at the
full-time origin with Gauss satisfied, and the same proposal as above with
`domain=:ngp_planar_one_sided_v1`.

Both force stages gather from the incoming owner, even when the Euler
predictor lies past a cut; the Heun branch uses the localized position.
Charge is fixed during the smooth segment. The longitudinal current is the
spatially uniform physical mean `Σ q w v_x / L`; the transverse current
`Σ_node q w v_y / d` uses the same owners. The result contains the plan,
`smooth` and (when present) `jump` receipts, combined `work`, operation costs
and a detached outgoing `phase` (particles, fields, charge, owners, clock).
Inputs are never modified; a failure throws.

## Detached planar NGP macro candidate

`empic1d_ngp_macro(grid, species, owners, fields, dt, error_control; ...)`
composes trials over a whole macro step `dt`. Continue from a previous result
with its `phase` and the keywords `time`, `source_time`, `elapsed`, `next_h`
and `charge_before`. The source clock lands exactly on `dt`; smooth intervals
keep their represented clock additions and jumps advance neither clock.

A smooth-defect or travel rejection retries from the same state with half the
proposal. An incoming constraint failure, ambiguous crossing, grazing or
exhausted budget rejects the whole macro. A marker cannot change owner twice
at the same source time. `dt = 0` validates the phase without applying a
pending jump. `accepted` and `rejected` list every attempt with its gap,
horizon and costs; the final `phase` holds `species`, `owners`, `fields`,
`charge`, `time`, `source_time`, `elapsed` and `next_h`. Work budgets cover
all attempts.

### Recover a trial horizon after an early jump

By default a small embedded defect allows at most twice the duration
of the smooth flight. A crossing very close to the start can therefore
shorten many later flights. For planar NGP only, append
`event_growth=:recover_horizon_v1` to the control tuple to let the next
trial recover the horizon that was cut short. For example, two opposite
charges moving together without fields can cross after 1/16 of a time
unit. A proposed interval of 1/2 then resumes at 1/2 after the jump,
instead of growing through 1/8 and 1/4.

For a nonzero flight of length `d` ending at a jump, let `H` be the
represented trial horizon and `e` the embedded norm. The new rule uses
`H` only when it exceeds the usual recommendation and `e H² ≤ d²`.
This quadratic extrapolation proposes a trial on the new owner chart.
It cannot admit the trial. All deadlines, localizations, error checks,
retries and work limits still apply. A zero-time jump leaves the
recommendation unchanged.

## Persistent synchronous planar NGP

`PlanarNGPEMPICStepper(grid, species; error_control, mobile, background_charge,
neutrality, charge_rtol, c, charge_atol, field_atol, jump_rtol,
max_evaluations, max_crossings, species_dt, event_budget,
adaptive_nominal_quantum)` owns a periodic, nonrelativistic planar NGP phase
on the full-time clock. Use the `:ngp_planar_one_sided_v1` proposal. The
grid needs at least two cells, power-of-two spacing and exact `Q(L) = n Q(d)`;
particles use ordinary `Vector` storage.

Seed `state.inner.Ex`, `state.inner.Ey` and `state.inner.Bz` with full-time
fields, call `init!(state, species)` with physical velocities, then
`step!(state, species, dt)`. `init_empic!` and `step_empic!` are aliases.
Initialization projects longitudinal Gauss, keeps imposed Fourier null
fields and assigns upward-tie owners. Population counts, charge, mass,
weights, IDs and tags are fixed after initialization; reinitialize to change
them. The inner planar collection supplies storage without a separate
leapfrog schedule. Its field and particle histories belong to the NGP
controller. Use the outer stepper for stepping, diagnostics and persistence.

Each positive step builds the whole macro privately and publishes positions,
velocities, Ex/Ey/Bz, the last smooth Jx/Jy, charge, owners and clocks
together. A failure leaves the previous phase intact. `dt = 0` only validates.
Diagnostics report zero time offsets, owners, cumulative work and
last-macro receipts.

Before using an advanced live boundary, the stepper checks that the
preceding owners and the last macro's ordered crossings give the current
owners. This matters even for a zero-weight tracer at a tie. The two
neighboring nodes can exert different forces with identical charge.
For a nominal calendar the preceding deadlines and the last macro's
decisions must also reproduce the current deadlines after retiming.

With `species_dt` (one entry per population: positive for mobile, zero for
fixed, each at least `h_min`) and `event_budget`, each population gets a
nominal cadence on the shared clock. All mobile populations still advance
together in every smooth segment. Each segment ends at the earliest deadline,
crossing or macro end; at a coincidence the crossing completes first. A
deadline at the macro end stays pending until the next step. The event
budget bounds nominal decisions plus accepted intervals per macro.

Checkpoint and archive (`save_checkpoint`/`load_checkpoint!`,
`archive_run`/`load_archive!`) use integrator `:planar_ngp_empic` with:

| Schema | `phase_policy` | Used when |
|---|---|---|
| 1 | `:full_time_one_sided_ngp` | no `species_dt` |
| 2 | `:full_time_one_sided_ngp_nominal` | fixed nominal cadence |
| 3 | `:full_time_one_sided_ngp_retimed` | cadence changed by `set_empic1d_schedule!` |
| 4 | `:full_time_one_sided_ngp_sampled_nominal` | `adaptive_nominal_quantum` set |

With horizon recovery, add four to the schema number. Schemas 5–8
keep the four calendar policies above and require matching event growth
at restore.

For an advanced checkpoint, each save or restore uses one replay to
validate the two boundaries. The first flight checks the incoming
owner charge and fields. The publication check verifies the outgoing
fields and the replay must match the saved state exactly. A standalone
seed has its own metered inventory and constraint check.

The destination needs matching counts, charge/mass, configuration and
grid/operator bits; stale array values are overwritten. The format stores the
current and previous boundary, exact clocks, owners, ledgers and the last
macro transcript. The loader replays the last macro and checks it before
changing the destination. For schemas 2, 3, 6 and 7 the destination must be built
with the original constructor cadence and budget.

### Observe complete macro continuity

`charge_conservation_residual(state)` returns the exact relative continuity
residual of the last macro on the Fourier derivative range (zero for an
initialized seed). An optional `dt` must equal that macro's duration. Use
`charge_conservation_residual(state; details=true)` or
`electromagnetic_diagnostics(state; macro_continuity=true)` for the full
observation: charge difference, integrated current (`Σ h Jx` plus jump
impulses), absolute residual, bound, DC and Nyquist observations, and
separate replay and observation costs.

The observation replays the last macro under its recorded admission. Smooth
currents are spatially uniform, so only jumps contribute on the range. The
bound is the sum of the accepted jump bounds. The replay and extra FFT work
count against the configured caps; if they would exceed a cap the call fails
without changing state. Ordinary steps do no extra replay.

### Update future nominal intervals

`set_empic1d_schedule!(state; species_dt=[0.25, 0.1875], event_budget=64)`
changes the future cadence and budget at an initialized boundary; `nothing`
keeps a value. Each population keeps its pending deadline and the interval
that produced it; the new cadence starts when it next becomes due. The new
budget applies to the next macro, which rolls back if the budget is too
small. Fields, particles, owners, clocks and the last report are unchanged.
Diagnostics show `species_dt` and `event_budget` (future),
`pending_species_dt` (in effect) and `admission_schedule` (last macro). An
effective update switches the checkpoint to schema 3. Reinitialization
restores the constructor settings.

### Sample adaptive nominal intervals

With `adaptive_nominal_quantum=q` (plus `species_dt` and `event_budget`),
`species_dt` entries become caps and each macro samples the controller's
duration recommendation once. `q` must be an exact power of two in
`[h_min, h_max]`; every macro duration must be a multiple of `q`; mobile caps
must be at least `q`, fixed caps zero.

The recommendation is the controller's `next_h` after the previous macro
(`h_max` for the seed). For each population due in the next macro, the
interval is the largest multiple of `q` at or below both its cap and the
recommendation, and at least `q`. Pending deadlines keep their original
interval. The smooth solver can still subdivide; a crossing that leaves a
gap below `h_min` rolls back the macro. Diagnostics add `nominal_sample`,
`next_nominal_species_dt` and `last_nominal_species_dt`. The checkpoint uses
schema 4, which replays the sampled decisions on restore.

### Planar jump and calendar campaign

Run `julia --startup-file=no --threads=1 --project=. benchmark/planar_ngp_calendar.jl`
or run it in the [benchmark workflow](CI.md#benchmarks). On four unit cells,
two mobile unit charges depart from the same node in opposite directions.
A stationary charge of −2 cancels the initial density. The simultaneous
jump has density change (−2, 1, 0, 1). Its resolved impulse is
(0, 2/π, 0, −2/π) and the excluded Nyquist charge is −1. The work used
is minus half the squared norm of the stored impulse.

The second case pairs equal and opposite charges on each trajectory.
Ballistic motion then gives exact crossing times and owners through a
full period. The campaign checks a zero-time crossing, a late budget
rejection, preservation of pending deadlines during retiming and raw
restart. A third case checks a sampled nominal interval, rejection off
the time lattice and archive replay. All three use Float32 and Float64.

[All six cases passed](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/49450345674/job/152221955937)
alongside 1,036 regression checks. The largest component error against
the reference impulse was 2.57 × 10⁻⁸ in Float32 and zero in Float64.
The two populations retained the same exact next deadline after replay,
17/4 in the retimed case and 3/4 in the sampled case.

### Cost of range recovery

The [scaled-call campaign](../benchmark/empic_coupled_range.jl) multiplies every weight
and mass by `2^k`, which scales the fields and leaves the orbits unchanged. A call near
either end of the exponent range can then be compared with the same call at `k = 0`.
[All 34 calls passed](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/50446859145) at `0132ba74`, with
errors at most 0.21% of the gate and bitwise restart. The table gives the time and
allocated bytes of one warmed call with integer recovery, relative to the same call at a
middle exponent that needs no recovery.

| Grid | Float32 time | Float32 bytes | Float64 time | Float64 bytes |
| --- | ---: | ---: | ---: | ---: |
| Planar, 12 | 1.2–1.3 | 1.2–1.3 | 1.4–3.6 | 1.5–2.8 |
| 5 | 1.1 | 1.1 | 1.1–2.5 | 1.1–2.0 |
| 6×5 | 2.1–2.3 | 1.4–1.5 | 2.4–4.5 | 1.8–3.5 |
| 6×5×5, CIC | 3.2–3.3 | 2.7–2.9 | 4.2–8.0 | 3.8–8.8 |
| 6×5×5, PCS | 3.1–3.5 | 2.8–3.0 | 4.3–7.7 | 4.0–9.0 |

The larger Float64 values belong to the upper end of the range. The slowest call took
2.8 s and allocated 2.7 GB in total. Process peaks stayed below 1.27 GB, including Julia
and compilation. Each time is a single sample, and larger grids are unmeasured.

The [workstation follow-up on Linux CI](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/51968359143)
used `8afe400d` and Julia 1.13.5. All 34 calls passed. The worst field
and orbit differences were 8.14 × 10⁻⁷ and 1.50 × 10⁻⁸ in Float32,
and 8.62 × 10⁻¹⁶ and 5.43 × 10⁻²⁰ in Float64. Each error stayed below
0.21% of its own gate. The largest cumulative allocation was 2,503,718,704
bytes. The slowest call took 2.653 seconds. Peak process memory reached
1,371,058,176 bytes. These are single samples.

On the Windows workstation at the same revision, eight isolated mixed
residual and correction checks also passed. The largest relative error
was 3.13 × 10⁻⁸, rounded up. These runs exercise the current integer
recovery path. The older FFTW checkpoint arithmetic retains its
cancellation limit.

### Replay of earlier coupled checkpoints

The [range benchmark](../benchmark/empic_coupled_range.jl) also accepts
`--history`. Start in the instantiated reader project and supply a separate
clean checkout of `fd3c0d991cb4a3c1e44e512072a1cc0aa7eca720`.

```sh
julia --startup-file=no --threads=1 --project=. benchmark/empic_coupled_range.jl --history PATH_TO_WRITER
```

The benchmark copies the earlier code into a temporary directory under the
writer checkout and shares the reader's dependency versions. It adds the
writer's Krylov dependency there. The raw checkpoints, archives and
uninterrupted next steps stay in a new directory under `results/`.

The writer saves both `EMPIC` and `EMPIC1D` after one call of length 1/32
on a five-cell Float64 line. Schemas 4–7 use CIC and 8–11 use PCS.
Schemas 6, 7, 10 and 11 use different absolute position tolerances for
the two populations. Even schemas use ordinary values. Odd schemas use
the earlier banded FFTW policy with weights and masses scaled by 2⁻¹⁰¹⁰.
The writer checks that these sources leave the native range. For each
format, the reader checks the entire saved state on restore and after one
more call against the writer, including signed zeros.

All 16 raw and 16 archive replays passed at `963b324c` on Windows with
Julia 1.13.5, one thread, FFTW 1.10.0 and SpectralOperators 0.1.10.
The writer used Krylov 0.10.14. Raw files occupied 21,992–38,994 bytes
and archives occupied 22,534–39,536 bytes each. This checks continuity
of the earlier arithmetic on one host. It leaves the FFTW cancellation
limit and portability across platforms open.

### Cost of coupled steps

[Five paired jobs](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/51874957053)
ran [the same script](../benchmark/empic_coupled_steps.jl) at `28a97b35` and
`96fa8b2b` on Julia 1.13.5 with one thread. Two warm species each had 16
markers per cell. Each job checked all saved field and particle arrays and
the step and time after each of five steps. They agreed in all five jobs.
Each step accepted one interval. The line used a step of 1/8192 to resolve
the high Fourier modes and the other grids used 1/256.

| Grid and shape | Earlier median ms | Median ms | Earlier minimum MB allocated | Minimum MB allocated |
|---|---:|---:|---:|---:|
| [1024 CIC](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/51874957053/job/160380650205) | 18,676.1 | 486.1 | 9,592.37 | 404.00 |
| [32×32 CIC](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/51874957053/job/160380650405) | 36,396.1 | 702.7 | 14,417.35 | 420.43 |
| [32×32 TSC](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/51874957053/job/160380650610) | 33,671.4 | 595.2 | 14,496.83 | 420.60 |
| [32×32 PCS](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/51874957053/job/160380650537) | 32,475.9 | 753.1 | 14,709.47 | 420.60 |
| [10³ CIC](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/51874957053/job/160380650783) | 43,886.8 | 610.6 | 18,883.81 | 418.08 |

The step times exclude diagnostics and writing files. Allocated bytes
count all allocations during the call. Peak resident memory also includes
Julia and compilation and is logged separately. Each pair used one host.
Different rows ran on different processors.

## Tests and open limits

Tests: `test/models/coupled_empic.jl` compares one interval with an independent
Heun step, and checks the chosen intervals, the ledger, the work budgets and the
effectivity. `test/models/coupled_empic_restart.jl` covers checkpoints. The planar
NGP path has `test/models/empic_ngp_localization.jl`,
`test/models/empic_ngp_persistent.jl` and `test/models/empic_ngp_restart.jl`.

The [uniform oscillation study](#observe-temporal-true-error-and-effectivity)
measures temporal order in its stated regime. Error bounds and effectivity
across support cuts, asynchronous per-species force updates, radiation or
relativistic planar NGP, resource acceptance and native FFT replay across
planning or backend environments remain open. See
[OPENCODE_PACKAGE_STATUS.md](OPENCODE_PACKAGE_STATUS.md).
