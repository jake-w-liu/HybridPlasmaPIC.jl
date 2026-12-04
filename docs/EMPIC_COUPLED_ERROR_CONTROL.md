# Coupled error control for periodic EMPIC

`EMPIC` and planar `EMPIC1D` accept an explicit `error_control` proposal on an
ordered persistent species schedule. This CPU Float32/Float64 policy evolves
physical positions, velocities, E and B at the same full-time phase, using a
projected Euler–Heun pair and the canonical charge/current/Maxwell operators.
It measures a coupled embedded defect. Scientific order, true-error guarantees,
effectivity across support cuts and resource acceptance require independent
remote results; source implementation alone does not establish them.

## Select the policy

Use `species_dt`, `event_budget` and `error_control` together. The opt-in supports
CIC/TSC; NGP is rejected at this constructor selection. Existing NGP ordinary,
dividing and persistent schedules remain available with their existing phases.
`species_stride` cannot be combined with this policy. No old phase is migrated
or inferred by a setter or restart.

The proposal has exactly these keys, including exactly five named tolerance
roles in the displayed order. There are no hidden common-unit tolerances:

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

This is an unexecuted API illustration; its tolerances, budget and time bounds
must be chosen for the user's units/problem. Atols must remain finite positive
after conversion; rtols are finite in `[0,1)`. Time bounds are positive resolved
T intervals, with `h_min<=h_max`; each budget is a positive Int-sized integer.
The policy requires nearest rounding and gradual underflow.

```julia
using HybridPlasmaPIC
g = FourierGrid((8,), (one(T),))
a = ParticleSet{1,T}(1; q=T(-2), m=T(3))
b = ParticleSet{1,T}(1; q=one(T), m=T(5))
a.x[1][1], a.weight[1], a.v[1][1] = T(7/32), T(1/2), T(1/16)
b.x[1][1], b.weight[1], b.v[1][1] = T(21/32), one(T), T(-1/32)
species = [a,b]
st = EMPIC(g,species; c=one(T),shape=CIC(),
    species_dt=T[1/8,3/16],event_budget=1024,error_control=proposal)
fill!(st.E[2],T(1/32))
init_empic!(st,species)
step_empic!(st,species,T(1/64))
diag = electromagnetic_diagnostics(st,species)
```

Particles must have finite loaded positions and velocities, finite nonnegative
weights, original finite charges and positive masses. Ordinary injective writable
CPU storage and ordered fixed source inventory retain their collection meanings.
Fixed rows require zero velocity and `species_dt=0`; they deposit charge and
stay fixed. Empty rows and zero-weight mobile markers are admitted. Mobile
markers participate in force and error/domain checks regardless of weight.

## The actual coupled pair

`init_empic!` receives full-time x/v/E/B, prepares the canonical source/Gauss
state and starts a zero-time controller/calendar. It performs no velocity or
magnetic half prime. `phase_policy=:full_time_coupled`; physical velocity and
magnetic diagnostic offsets are zero. The planar model keeps its existing
polarization, including stored `v_z=0`.

For each trial, choose an exact source-calendar gap `delta` bounded by the next
mandatory edge and proposed interval. Materialize one resolved actual `h::T`;
BOTH branches consume `H=Q(h)`. Gather/deposit at every mobile origin, then form
Euler x/v/B. Deposit Euler charge and correct its current through the canonical
finite-interval continuity owner before completing Euler E. The actual stored
Euler fields and particles supply the second force/current stage. Construct
Heun from the original state and both stages, deposit its own charge, correct
its actual averaged current and complete its own E/B update. Publish only an
admitted high branch. Euler and Heun normally have different endpoint charge;
they share the source endpoint, actual h, source inventory and physical phase.

Nonrelativistic force retains original q/m in exact scaled increments.
Relativistic force uses physical velocity:

```text
Delta v = H*q/(m*gamma) * [E + v × B - v*(v·E)/c²].
```

Completed Euler/Heun outputs use the shared exact rational/radical combination
and rounding owners. No pre-rounded q/m, unscaled overflow-prone acceleration,
rounded half-h or separately rounded stage increment replaces that formula.
Every materialized relativistic stage/output must satisfy the shared supported
velocity rule: its rounded normalized squared speed stays strictly below one,
with an exact stored-speed check on the admitted near-boundary side. Exact
subluminality alone does not widen that rule. No velocity clipping or
renormalization is supplied.

On effective Fourier range modes, let `G=-i*k/|k|²` and `P=I-G*D`, using the
actual stored `kvec`, including its per-axis Nyquist zeros. The consumed current
is `P*Jraw-G*(rho_end-rho_start)/H`. The longitudinal high-minus-low field
therefore includes `G*(rho_high-rho_low)`. A raw-current difference alone is
not the coupled embedded defect. True DC raw current remains physical; non-DC
all-zero-effective-k current is suppressed. Mixed Nyquist/range modes retain
their valid components. Initial homogeneous excluded E/B modes are retained.
Gauss is a range-mode constraint; physical DC charge and excluded density modes
remain separately observed channels.

## Norm, cuts, clocks and retries

The component maximum includes all mobile spatial positions/all three velocities
and every represented E/B component. Velocity and field scales are
`atol+rtol*max(abs(start),abs(low),abs(high))`; position scale is
`atol_x+rtol_x*L_d`, with the actual unique lifted high-minus-low displacement.
There is no Richardson divisor or assumed convergence exponent.

CIC integer cuts, TSC half-integer cuts and physical periodic seams are admitted.
All stages use their actual canonical rounded stencil, including knot ties;
there is no artificial smoothing or single-piece rejection. Actual branch lifts,
BigInt winding, ideal/represented endpoint difference, sampled stencils and
compact directed cut ranges are retained. Ideal and represented branch travel
must each stay below `L/4`, and branch separation below `L/2`, to give an
unambiguous torus metric. These sampled straight stage paths are not an exact
orbit event history. The physical seam remains explicit when represented
`L` differs from `n*dx`.

The controller separately observes actual-h minus calendar-gap, public rounded
clock increment minus actual h, and their sum under the clock role tolerance.
Source time advances by delta; public time follows actual repeated additions.
Neither clock replaces the other. Nominal species caps/deadlines and exact
base-partition edges remain mandatory. They control future nominal decisions,
not whether a mobile force is sampled: every trial has both force stages even
during a pending nominal interval. Right-edge decisions stay pending until the
next positive call. Zero duration validates and consumes nothing.

Accept only norm<=1 plus finite/source/constraint/speed/travel/role/phase/budget
admission. On an observed retryable rejection discard both branches and retry
half the gap from the identical accepted origin. After success, recommend at
most `2h` when norm<=1/4, otherwise h, within the explicit bounds. These are
controller rules, not an order theorem. Unresolved/below-hmin mandatory gaps or
exhausted budgets fail visibly. There is no promise that every tolerance/macro
endpoint is reachable. Canonical source/FFT/programming errors propagate; they
are not converted by broad exception catches into successful retries.

## Receipts, budgets and persistence

`last_error_control_report` retains its historical control/event proposal,
accepted `intervals`, bounded rejection/deadline receipts, actual origin/low/high
particles/fields/source/current/derivative operands, lifts, norm and work/cost
observations. `error_control` and `controller_next_h` describe future choices;
`nominal_H`, `last_deadline` and `next_deadline` describe the nominal calendar.
`admission_control` retains the policy that admits the current physical state
and report, separately from the future `error_control` proposal.
The full external `step_empic!` increments public step once.

Signed field, particle and coupling defects sum to the actual reported total
energy change. Consumed field work uses actual high current and mean endpoint
E; particle work uses actual gathered electric samples. Generic raw work has
all three current components; planar raw work is explicitly transverse Jy-only.
Relativistic kinetic energy is the canonical reported rounded physical moment,
not an exact irrational number. Rejected trials spend computational budget and
contribute no accepted physical work. Conservation, passivity and stability are
not inferred from these accounting identities.

Budgets count all attempted force evaluations, scalar deposition contributions,
reserved primitive FFT-plan calls including range replays, trials and retained
report scalar cells. Actual admission and final-verification replay costs are
separate receipts and count against each positive operation's work budget.
Valid historical reports use their own retained admission policy for observation
and capture; a smaller future budget can require raising it before advancing.
FFT reservations bound primitive plan calls in the reviewed canonical
dependency; dependency changes require rechecking them. They are not measured
CPU time or peak bytes. Full-operation
allocation/peak-memory/performance acceptance remains separate.

Existing family setters admit copied future proposals. Pair/metric/domain are
immutable; changing tolerances/caps does not retime pending deadlines or rewrite
old report/history. Each old report is validated under its own historical
proposal. A new owner-local guard covers init/step/setter/diagnostics/save/load.
All fallible work, including final cumulative ledger, complete report and shadow,
precedes ordinary publication. A late failure discards the entire external
operation, including previously accepted private subintervals. Independent states
sharing a grid/FFT scratch retain the existing concurrency restriction.

Completed-boundary raw/archive schema 4/policy 3 stores full-time primaries, source,
provenance, exact spectral-operator signature, clocks/calendar, future and
historical controller state, complete bounded report and cumulative ledger.
Original graph/live links are checked before copying. Restore supports changed
ordinary destination counts and stale old numerical values, then publishes the
saved phase verbatim without solving, reprojecting or re-priming. Different
operator bits or old schema 1/2/3 phases do not silently migrate. The canonical
atomic serializer/checksummed archive container remains the IO owner.
Uninitialized count-zero constructor seeds are also retained as uninitialized,
with finite data and empty zero-time history; their source/Gauss preparation
starts only at explicit `init_empic!`. Capture materializes admitted public
strided views into ordinary saved vectors; matching-count view destinations keep
their existing arrays on restore.

Accepted reports undergo exact typed native numerical replay. Reproducible
admission therefore uses the retained native arithmetic/FFT environment and
matching replay results. The operator signature is saved; native plans, wisdom
and library environment are not serialized. Essentials construct fresh target
grids/plans within their runtime. Broader planning/wisdom/backend portability is
unexecuted.

Full NGP jump handling, a true-error guarantee, measured knot/seam
effectivity and convergence (see the observation below), asynchronous multirate force reduction, source-growth/
boundary/backend intersections and measured resource acceptance remain open.
Minimum/latest supported Julia acceptance runs on GitHub; no local numerical
workload or unexecuted result is presented as a passing check by this guide.

The [full-time Coulomb endpoint policy](COLLISIONAL_EMPIC.md#full-time-coupled-endpoint)
adds one nonrelativistic generic CIC/TSC source composition. It uses the final
accepted full-time positions and velocities, preserves the original field and
current rows, and binds exact represented energy/momentum and replayable Xoshiro
state to the same boundary. Its scientific and restart acceptance is pending.

## Observe temporal true error and effectivity

`empic_error_effectivity(es, species; interval=nothing, refinements=3)`
measures, for one accepted interval of the last positive operation (default:
the last interval), how the embedded estimate compares with a substep
reference. It first runs the complete diagnostic admission and replay. From the
interval's saved origin particles and fields, level `l = 1..m`
(`m = refinements` in `2:16`) repeats the same projected Euler–Heun pair with
`N = 2^l` substeps of `h/2^l`. The pair uses the same charge target, radiation
coefficients and historical `admission_control`. The substep clock arguments
make both clock defects zero. Each reference composes the exact lifted
displacements of its substeps:

```
lifted_ref(l) = x0 + sum_j (lifted_high(j) - x(j-1))
```

Its velocities and E/B are the last substep's high branch. Level 0 is the
accepted high branch itself.

Each level reports `low`, `high` and `change = metric(ref(l-1), ref(l))`. The
metric is the estimator's component maximum without a Richardson divisor. It
has the position scale `atol_x+rtol_x*L_d` on the unique lifted torus
separation, which must stay below `L_d/2`. Velocity and field scales are
`atol+rtol*max(abs(start),abs(branch),abs(reference))`.

The extrapolated reference is `ref* = (4 ref(m) - ref(m-1))/3`, exact
componentwise. It assumes second-order global substep convergence, which CIC
and TSC support cuts can break. For that reason the raw levels and
`contraction[l-1] = change(l-1).max/change(l).max` for `l = 2..m` are returned
and should stay near 4. Effectivity is
`max(norms.x, norms.v, norms.E, norms.B) / metric(branch, ref*).max` for the
low and high branches. Every metric and ratio is exact `Rational{BigInt}`. A
ratio is `nothing` when its denominator is zero. The result also carries the
finest and extrapolated reference states and `costs = (ready, reference,
total)`.

The reference resolves only the temporal error of the same spatially discrete
operator: the same grid, shape, Fourier symbol and rounding. It does not
measure the PDE error and is not an error guarantee. An endpoint Coulomb
update applied after the interval is not part of it. Reference trials are
charged against the historical work caps, and level `l` adds `2^l` trials.
A rejected reference substep, ambiguous torus separation or exhausted cap
throws `ArgumentError` rather than relaxing the control. Nothing is published,
and state, report and checkpoint are unchanged. The owner-local operation
guard and the shared grid/FFT scratch restriction apply. Hosted acceptance of
`test/test_empic_coupled_effectivity.jl` is pending.

## D1 longitudinal charge-jump operator

`HybridPlasmaPIC.empic1d_charge_jump(grid, Ex_before, rho_before, rho_after)`
builds a detached candidate for a zero-duration change of represented total
charge on a planar Float32/Float64 Fourier grid. The input field must satisfy
range-mode electric Gauss with the incoming density. All input vectors and
the grid FFT scratch remain untouched. The inverse shares its nonzero-mode
quotient with the ordinary planar longitudinal current. The impulse has no
physical duration or prescribed mean current. The operator uses the actual
stored first-derivative multiplier, including its DC and Nyquist zeros.

The result contains both stored density and field limits, an exact represented
density delta, the represented current impulse, and its signed field work.
`continuity` and `gauss` compare the actual rounded candidate with the input
densities on nonzero derivative modes. Modal receipts use FFT coefficients
divided by the cell count and the larger of the absolute real and imaginary
components. DC charge change uses the exact stored density sums. `excluded`
reports density change, field change and impulse on derivative-zero modes,
including any permitted physical-space rounding leakage. A purely constant
or even-grid alternating density stays out of the range exactly. `realness`
checks the imaginary part before storing the impulse as a real vector.

The optional `charge_atol` and `field_atol` have density and longitudinal field
units. The dimensionless `rtol` defaults to `64eps(T)` for grid precision `T`.
The returned residuals and their bounds describe admission. The work and
electric row defects use the exact rationals of the stored operands. FFT
transforms retain their native approximation. The range-protected spectral
path admits finite representable modal and output inventories. Invalid
charge balance, incoming Gauss, output continuity, or unrepresentable
arithmetic rejects the candidate before publication.

An overload accepts `(grid, Ex_before, species, owners, crossings)`.
It derives the two density snapshots from the actual marker weights and
one-sided NGP nodes. A crossing row specifies the population index, particle
row, stored UInt64 ID and direction `±1`. The event must select a mobile marker
at its exact represented half-node cut with outgoing longitudinal velocity.
A group may include both directions. Repeated event rows for a marker are
rejected before publication. The returned event rows are ordered by
population and particle and retain both nodes.

Pass `nothing` as the initial owner inventory to initialize from the
ordinary upward tie. Pass explicit incoming ownership after a crossing.
`owners_after` selects the outgoing node for subsequent physics even when a
leftward event ends at the upward-tie coordinate. The overload returns the
exact ideal nodal delta separately from stored reconciled density differences.
It currently admits at least two periodic cells, power-of-two stored spacing
and exact `Q(L) = n Q(d)`.

`HybridPlasmaPIC.empic1d_ngp_localize(grid, species, owners, Ex, Bz, horizon)`
localizes events for a supplied **full-time** origin. Ex and Bz share the
same collocated NGP spatial node. Both are sampled at the incoming owner,
using the same time level as the smooth controller's full-time force.
The longitudinal acceleration is the exact stored-input
`(q/m)*(Ex[node]+vy*Bz[node])`. Retaining the owner's input label also
handles a marker whose tied coordinate would select the opposite side
through ordinary NGP. Only mobile rows participate.

The returned plan provides `duration`, ordered `crossings` and a `phase`.
The phase retains the exact dense motion coefficients, adjacent represented
time bracket, certified root identities, signed position winding and
stored-input identity and weight records. Its `positions[s].euler[p]` and
`positions[s].heun[p]` include ideal and represented lifted endpoints.
The Heun row also carries the exact event pin displacement and its final
rounding defect. A certified rational root on a represented time forms a
point bracket. Other roots use adjacent Float32 or Float64 times, with the
lower time chosen for the smooth candidate. Rational root equality or a
shared outward quadratic proves simultaneity. Overlapping distinct roots,
grazing and crossings that reverse from the incoming velocity are rejected.
A stationary tied marker keeps its owner. Localization budgets bound root
evaluations and crossing candidates. Position pin and clock uncertainty
have separate absolute and relative bounds.

After advancing the smooth field and velocity stages to the selected
duration, use the plan's Heun positions and call
`empic1d_charge_jump(grid, Ex_before_jump, accepted_species, plan)`.
The overload checks the actual identities, exact represented weights,
planar velocities and accepted coordinates. It then checks the outgoing
longitudinal signs and calls the grouped jump. Side ownership changes
only in the detached output of that operation.

## One-sided smooth NGP candidate

`empic1d_ngp_trial(grid, species, owners, fields, horizon, proposal)`
runs one complete candidate, through the selected smooth horizon and any
simultaneous crossing at its end. Give `fields = (Ex=Ex, Ey=Ey, Bz=Bz)`
at the common full-time origin with incoming Gauss already satisfied.
Use the same closed tolerance and work proposal as the projected pair, with
`domain=:ngp_planar_one_sided_v1`. Provide `nothing` as the initial owner
inventory or reuse a returned `phase.owners`. The operation leaves input
particles, fields and node owners intact, using the solver's usual FFT
scratch during the smooth field map.

Both force evaluations gather Ex, Ey and Bz from the same incoming owner.
The Euler predictor supplies its actual stage velocity even if its virtual
position extends across a cut. The high branch consumes the localized Heun
position. Both smooth charge arrays are identical and the longitudinal
current is exactly constant in space, with the represented physical mean
from the stage sum `Σ q w v_x/L`. The transverse moment
`Σ_{node} q w v_y/d` uses the same owner at each stage and the existing
Nyquist suppression. The controller's Maxwell map, relative embedded
position, velocity and field norms, and exact work accounting admit the
positive smooth segment.

The result contains the location plan, incoming constraint, a `smooth`
receipt, a separate `jump` receipt when present and a detached outgoing
`phase` with particles, full-time fields, represented charge, owners and
clock. The smooth receipt retains the consumed DC current and exact zero
range continuity residual. The positive-time and impulse work remain
visible separately. Combined `work` accounts for the signed impulse,
the represented change of field energy and its materialization defect. An
immediate event consumes no smooth duration or time advance. A trial
failure throws with the entire input intact. Localization evaluations,
current stages, FFT calls and retained report inventory are bounded.

The one-shot operation consumes a supplied horizon.

## Detached planar NGP macro candidate

`HybridPlasmaPIC.empic1d_ngp_macro(grid, species, owners, fields, dt, proposal)`
composes those trials across a complete requested macro duration. It binds
the incoming species, owners, mobility and full-time field values for the
whole candidate. The imported density can be supplied as `charge_before`
when continuing from a previous phase.

The controller selects each exact source gap from the pending macro duration
and its current interval hint. Localization searches this gap with an enclosing
represented time. The finite smooth interval uses a represented duration at
or below the source gap and the existing clock norm measures the difference.
An exact event at the right boundary is processed in that interval. The
source clock reaches the exact represented macro duration. The elapsed and
public clocks separately retain represented durations and additions. The
next accepted segment sees the outgoing owner labels, including when its
particle remains on a pinned tied coordinate.

The same private incoming state is reused after a typed smooth defect or
travel rejection. The next attempt halves the exact proposal and also
respects the rejected represented event interval. An incoming constraint
failure, ambiguous crossing, grazing, or exhausted work budget rejects the
whole operation. A marker cannot change owner twice at the same source time.
Zero-time jumps do not advance either clock. A zero requested macro duration
validates the phase without applying a pending jump.

`accepted` and `rejected` retain attempt numbers, source gaps, represented
horizons and separate actual work and localization counters. Accepted rows
retain their complete one-shot reports and contribute to the macro's signed,
exact energy balance. Final `phase` is detached from both the inputs and
retained history. It contains `species`, `owners`, `fields`, `charge`, `time`,
`source_time`, `elapsed` and the recommended `next_h`. A caller can feed these
values into a new candidate without mutating the earlier phase. The shared
work budgets apply across every attempt, including those that are rejected.

This entry point owns the macro edge and adaptive interval hint.

## Persistent synchronous planar NGP

`PlanarNGPEMPICStepper(grid, species; error_control)` owns a
complete synchronous planar NGP phase. Use the same
`:ngp_planar_one_sided_v1` proposal as the one-shot and macro operations.
Seed `state.inner.Ex`, `state.inner.Ey` and `state.inner.Bz` with the desired
full-time fields. Call `init!(state, species)` with physical velocities and
then `step!(state, species, dt)`. The model supplies
`init_empic!` and `step_empic!` aliases.

The persistent model uses the canonical periodic EMPIC1D collection for
field and particle storage. Initialization projects longitudinal Gauss,
preserves the imposed Fourier null fields, assigns upward-tie owners and
keeps particles and magnetic fields at full time. Calls use the same
population objects and ordinary Vector leaves. Counts and charge/mass are
fixed at construction. The initialized weights, IDs, and tags stay fixed
through evolution. Reinitialize after explicitly preparing new physical
initial values. Advance through the wrapper to retain one-sided state.

Each positive call constructs the whole macro privately. The wrapper checks
the outgoing constraint within the same macro work cap before publishing
positions, velocities, full-time Ex, Ey and Bz, the latest consumed smooth
Jx and Jy, and both post-event charge rows. The signed zero-duration current
has its own receipt. Node ownership and the represented, elapsed and exact
source clocks advance with those fields. Rejected attempts and failed later
intervals leave the prior public phase intact. FFT scratch is shared with the
canonical grid. A zero-duration call validates the boundary and leaves it
intact. Diagnostics report zero physical time offsets, the accepted owners,
exact cumulative work, and actual last-macro receipts.

The default raw `save_checkpoint` / `load_checkpoint!` and checksummed
`archive_run` / `load_archive!` use schema 1 with integrator `:planar_ngp_empic`
and phase `:full_time_one_sided_ngp`. Save after initialization or an accepted
macro. The destination requires matching ordered counts, charge/mass, fixed
configuration and grid/operator bits. Incoming arrays may contain stale
values because restore publishes the fully validated saved contents. The
advanced format stores the current and preceding boundary, exact clocks,
node owners, cumulative ledgers and the compact accepted/rejected macro
transcript. The loader reruns the last macro from its retained predecessor
and matches the current boundary, localization, events, retry accounting
and work before changing the destination. The seed schema checks the
initialized source and field phase directly. Native Fourier replay must
agree on the destination.

All mobile populations share a full-time field and particle clock. Pass
`species_dt` and `event_budget` together to schedule fixed nominal species
deadlines on that clock. Pass a vector with one interval per population in
input order, with a positive interval for each mobile population and zero
for each fixed population. Mobile intervals must be finite in the grid precision
and at least `error_control.h_min`. For example, two mobile populations can
use `species_dt = [0.125, 0.1875]`. Both dividing and nondividing periods
produce deadlines by exact addition of the represented interval. All
mobile populations contribute to both stage currents and advance together
through each accepted smooth segment, even when only one population is due.

A positive step processes due populations in input order and clips its next
candidate to the earliest exact deadline, localized NGP crossing, or macro
end. At coincident crossings and deadlines, the finishing segment completes
its private NGP event before the next segment processes the due populations.
A deadline at the macro end stays pending until the next positive step.
When an exact gap has no value in the grid precision, the smooth solver uses
the rounded-down duration and checks its difference from the exact source
advance against the existing clock tolerance. Rejected trials subdivide the
pending gap without replaying the due decisions. Mandatory gaps below the
controller's represented duration limit cause the whole macro to roll back.
The event budget bounds the combined nominal decisions and accepted smooth
or zero-duration crossing intervals within each macro.
Trial and work budgets continue to cover rejected evaluations.

Without a cadence or budget update, the nominal schedule uses schema 2 and
phase `:full_time_one_sided_ngp_nominal` for raw and archive restart. Each
boundary retains the exact last and next deadlines as rational clocks.
The last accepted macro retains its due population, time, represented
interval and next deadline receipts for deterministic replay.

### Observe complete macro continuity

`charge_conservation_residual(state)` returns the exact rational relative
residual of the last accepted macro. An explicit duration argument must
convert to that macro's represented duration. An initialized seed has
zero residual. Use `charge_conservation_residual(state; details=true)`
or `electromagnetic_diagnostics(state; macro_continuity=true)` for the
complete observation.

The observation verifies the last macro by replaying its preceding
boundary under its recorded admission policy. It sums each accepted
smooth interval's represented `h*Jx` and each accepted jump impulse in
exact arithmetic. The per-row charge changes telescope to the difference
between the represented macro endpoint charges. Each smooth current is
a uniform row with the actual physical mean, so only the jump current
contributes on the Fourier derivative range. The diagnostic applies the
grid's original stored multiplier to the complete endpoint charge change
and integrated current. The exact DC charge and smooth current, jump DC
leakage, and even-grid Nyquist charge and impulse are reported separately.

On the range, the absolute norm is the maximum absolute real or imaginary
residual coefficient divided by the grid size. It has the units of
charge density. The relative scale is the greater of the aggregate
observed scale and the sum of the accepted jump scales, with unit scale
for an entirely zero scale. The admission bound sums the individual
accepted jump bounds, so cancellation can reduce the residual without
reducing the allowances already used by those jumps. If the fresh
aggregate transform exceeds that bound, the observation independently
reconstructs the original jump spectra and adds the measured charge and
current-divergence transform closure terms to the bound. Exact DC charge
and excluded impulse leakage use the sums of their corresponding
accepted bounds. Nyquist charge is an observation of the omitted mode.

Requested continuity observations reserve their replay and extra Fourier
work and retained charge and impulse rows against the configured trial and work
limits. The detailed result gives the costs of replay and observation
separately. If the combined work exceeds a cap, the observation fails
without changing the state. Ordinary stepping and diagnostics have no
additional replay or continuity storage. Previously saved schemas replay
the same way through their existing historical admission state.

### Update future nominal intervals

At an initialized boundary, call
`set_empic1d_schedule!(state; species_dt=[0.25, 0.1875], event_budget=64)`
to change the future cadence and event budget of two already scheduled
populations. An omitted keyword or `nothing` retains the current value.
The setter validates the whole proposal before committing it. Each
population keeps its exact pending deadline and the represented interval
that produced it. Its new cadence takes effect when that population next
becomes due, including a due event at the start of the next positive
macro. The new budget applies to that macro. A budget too small to
complete the required intervals causes the macro to roll back.

Retiming preserves the completed field, particles, owners, exact clocks,
work and last-macro report. Diagnostics give future `species_dt` and
`event_budget`, the intervals still in effect in `pending_species_dt` and
the last macro's `admission_schedule`. Repeated setter calls replace the
future proposal at the same boundary. Reinitialization starts a new
calendar with the original constructor settings.

An effective update selects schema 3, `:full_time_one_sided_ngp_retimed`.
It stores the future proposal, the current pending intervals, and the
proposal and pending intervals that admitted the last macro. The loader
checks the exact difference between each active row's last and next
deadline against its pending interval. It reruns the last macro under
the recorded historical settings and matches the accepted receipts and
current pending intervals. A fresh destination for schema 2 or 3 requires
the original constructor periods and budget. Schema 3 restores the updated
future settings from the saved state. A previously accepted report can
be saved and restored after lowering the future budget.

### Sample adaptive nominal intervals

Pass `adaptive_nominal_quantum=q` with `species_dt` and `event_budget` to
sample the shared Euler–Heun duration recommendation once per completed
macro. The quantum must be an exact power of two in
`[error_control.h_min, error_control.h_max]`. Each positive macro duration
must be a multiple of the quantum in grid precision. Each mobile
`species_dt[i]` is a cap at least as large as the quantum. Fixed populations
still require a zero cap.

The last accepted positive smooth interval of the previous macro supplies
the shared recommendation. The existing controller keeps or doubles that
interval according to its normalized embedded defect, within its admitted
duration limits. The initialized seed uses `error_control.h_max`. For each
population due during the next macro, choose the largest exact quantum
multiple at or below both its cap and the recommendation, with one
quantum as the lower bound. The sample stays fixed for that macro.
Pending deadlines keep the exact interval that created them. Coincident
crossings, species deadlines and macro endpoints keep their usual order.

The numerical field and particle solver retains its live interval
recommendation and all trial, localization, work and event bounds. It
can subdivide any nominal interval. A localized crossing can still
leave a gap below `h_min`; such an inadmissible gap rolls back the macro.
All populations use the same accuracy observation and full-time force
updates.

`set_empic1d_schedule!` changes future caps or the event budget without
retiming pending deadlines. The diagnostics report the saved caps in
`species_dt`, the held recommendation for the next macro in
`nominal_sample`, and the resulting intervals in `next_nominal_species_dt`.
`last_nominal_species_dt` gives the sampled admission of the previous macro.

Raw and archive schema 4, `:full_time_one_sided_ngp_sampled_nominal`, retains
the cap and pending rows that admitted the last macro. Restore reconstructs
the sampled proposal from its previous boundary's saved recommendation,
verifies the source/deadline lattice, and replays the same macro and decision
receipts before publication. The additional retained cap and budget are
metered against the report-cell limit. Schemas 1–3 keep their fixed cadence
or explicit retiming behavior.

Hosted qualification should compare deterministic accepted decisions and
costs across fresh-plan raw and archive restores, including a lowered
future budget, an unsampled pending deadline and simultaneous due species.
Numerical benefit, error effectivity and work savings need independent
measurement against the fixed calendar.

Asynchronous force updates, radiation and relativistic intersections, and
independent numerical and resource qualification remain open.

## Planned D1 NGP event policy

The first controller implementation should target periodic, nonrelativistic planar
`EMPIC1D` on the existing CPU Float32/Float64 Fourier grid, with fixed
population order and weights. Start with grids for which the stored spacing
`d` is a power of two and `Q(L) = n Q(d)`. Require a representable coordinate
at every accepted crossing. Keep the CIC/TSC controller, radiation wrapper
and existing schemas on their current policies.

### Side ownership and event localization

The canonical NGP stencil rounds the fractional coordinate `mod(x,L)/d` to
nearest, with ties upward. The physical cuts on the admitted grid are
`b_j = (j+1/2)d` on the lifted line. A rightward crossing changes node `j` to
`j+1`. A leftward crossing makes the inverse transition. Fold node IDs
periodically. For example, a particle left at `b_j` after a negative
crossing still maps to `j+1` under ordinary NGP. The coupled phase must retain
its actual post-crossing owner `j`. A particle crossing the periodic seam
inside the cell centered at zero keeps its owner.

Initialize each owner from the canonical stencil. At an initialized cut, the
upward rule chooses the upper owner and an immediate leftward departure is
a zero-duration event before the first smooth interval. Group such departures
and require a certified outgoing sign. A grazing trial fails admission and
a stationary tied marker keeps its owner. Reject a repeated zero-time
owner change before publication.

Freeze the owner for both smooth force, raw-current and charge evaluations.
Keep the Euler position predictor for the embedded position defect. If this
predictor lies outside the cell near the end of the smooth segment, the
second force and current still evaluate the incoming one-sided operator.
The actual endpoint follows the accepted high branch. Use a separate
position rule for this policy so its dense trajectory and event search share
the same exact inputs. For elapsed time `s` within a smooth trial, let
`a_x` be the exact stored-input longitudinal Lorentz coefficient at the
origin, using the current owner. Use

```text
x_E(s) = x_0 + s v_{x,0}
x_H(s) = x_0 + s v_{x,0} + s² a_x/2.
```

The second identity uses the exact unrounded Euler drift velocity when
forming the Heun position. Continue to use the represented Euler velocity
for its Lorentz and current samples. Round each full position endpoint once
with the existing periodic lift. Keep the complete Euler/Heun velocity
and field endpoint comparisons.

Find the first outgoing root of `x_H(s)-b_j` over the proposed smooth
horizon using exact coefficients. Split the quadratic at its turning point
to bound monotone searches for the two boundaries of the current cell.
Order distinct candidate roots with certified rational brackets. Group
simultaneous transitions only when equality is proved. A final bracket for
an irrational root ends at adjacent represented times. Use its lower time
as the materialized smooth horizon, pin the crossing marker to the exact
cut, and record the bracket and the signed pin displacement. Admit the
position correction and event-time uncertainty under the existing position
and clock scales. Require a strictly positive outgoing normal speed in
the crossing direction after the accepted pre-jump update. A proved root
exactly at a mandatory calendar edge is part of that interval's event group.

Stop with the existing transaction intact if a positive event duration
cannot satisfy `h_min`, if distinct events cannot be ordered at the
supported time precision, or if localization, crossing or report budgets
are exhausted. An embedded defect failure retries from the same one-sided
origin with a smaller proposal. Localization itself selects an event
horizon directly. It avoids retrying an ordinary NGP deposition across the
jump until two endpoint deposits happen to agree.

### Integrated longitudinal current and field work

On a smooth interval, NGP charge stays on the retained nodes. Deposit
transverse current using those same owners and keep the continuous physical
mean longitudinal current from the velocity samples. At an event, apply the
simultaneous signed node transfers to the charge assembly before rounding
and reconciling the next stored charge. The ideal charge-density jump is

```text
Δρ*[i] = Σ_crossing (q w/d) ([i = to] - [i = from]).
```

Retain both the exact ideal delta and the delta between represented before
and after charge arrays, including charge reconciliation. The ideal sum
over nodes is zero. Project the represented delta onto the derivative range
using the actual stored Fourier multiplier `ik`, including its Nyquist
zeros. Use an integrated current row `I` with no duration denominator.

```text
I_hat[k] = -Δρ_hat[k]/(ik),       ik ≠ 0
I_hat[k] = 0,                    ik = 0
E_x^+    = E_x^- - I.
```

This is the same nonzero-mode inverse used for longitudinal current, applied
to a zero-duration charge transfer. Its identities are
`D_h I = -P_range Δρ` and `D_h E_x^+ = D_h E_x^- + P_range Δρ` before
materialization. There is no DC jump current and the Nyquist density jump
remains an explicit excluded-mode observation. Check represented
continuity, electric Gauss and the excluded field-mode rounding separately.
Keep `E_y`, `B_z` and all particle velocities continuous at the event. The
tagged particle at the cut changes its force stencil for the next smooth
interval.

The jump's field-current work uses the arithmetic mean of the pre- and
post-jump stored longitudinal fields. It is signed and contains no time
factor. With represented arrays, record

```text
W_jump = d Σ_i I[i] (E_x^-[i] + E_x^+[i])/2
ΔU_x   = d Σ_i (E_x^+[i]^2 - E_x^-[i]^2)/2
η_E    = E_x^+ - E_x^- + I
ΔU_x + W_jump = d Σ_i η_E[i] (E_x^-[i] + E_x^+[i])/2.
```

Track `W_jump` separately from smooth `h J⋅E` and particle `q v⋅E`.
There is no particle kinetic impulse in this reduced NGP law. Including
`W_jump` in the interval's used field work and using the actual post-jump
energy in the balance assigns the jump's uncompensated particle work to the
coupling defect. Check the last identity on the exact rationals of the
stored operands.

### Nominal scheduling and acceptance

1. Exercise independent single-event references in both directions, periodic
   seam transport, simultaneous cancellation, Nyquist-only charge changes,
   a start on the cut, a rejected tangency, close unordered events, and a
   late budget failure that rolls back earlier private jumps. Check both
   precisions, an empty mobile row, zero-weight crossing and fixed charge.
2. Check dividing and nondividing deadline order, deterministic coincident
   decisions, a deadline coincident with an NGP event, a mandatory short gap,
   and budget exhaustion after earlier private intervals.
3. Check retiming before the first step, after a completed step, at a due
   boundary, across mixed old and new row cadences, and after repeated
   setter calls. Exercise lowering the future budget, invalid updates,
   zero-duration calls, rollback and restored continuation from both
   the originally fixed and already retimed last-macro witnesses.
4. Compare fresh-grid raw/archive continuation against uninterrupted
   trajectories, and confirm the default planar NGP and the CIC/TSC phase
   layouts and replay stay compatible. Measure local true error and
   effectivity separately on smooth and event-bearing intervals.
5. Compare complete-macro continuity with independent endpoint Fourier
   sums for smooth-only, event-only interval contributions and cancelling
   transfers. Check the physical mean current, DC/Nyquist observations,
   restored observations and rejection on exhausted observation work.
