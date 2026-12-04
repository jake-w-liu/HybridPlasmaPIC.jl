# Electromagnetic PIC with local Coulomb collisions

`CollisionalEMPICStepper` composes the generic synchronous `EMPIC` species
collection with the existing cell-local `collide_coulomb!`. It supports CPU
Float32/64 in one to three spatial dimensions, all three velocity components,
ordinary Vector particle leaves, and arbitrary finite signed charges with
positive masses and nonnegative weights. The inner state uses
`relativistic=false` and `neutrality=:require`. Only the carried-half
policy requires all populations mobile and zero background charge.
The default `:carried_fast_half` policy requires
unscheduled `n_sub=1`. The opt-in `:integer_endpoint` policy accepts any fixed
positive `n_sub` with synchronous, dividing-stride or persistent-event
collections. NGP, CIC and TSC use the canonical EMPIC source and gather rules.
The opt-in `:full_time_endpoint` policy accepts generic CIC/TSC EMPIC with
the [projected Euler–Heun controller](EMPIC_COUPLED_ERROR_CONTROL.md) and an
explicit Xoshiro RNG. The wrapper borrows the inner state exclusively.
All policies require nearest rounding and gradual underflow. The
integer-endpoint and full-time endpoint policies also accept immobile
charged populations and a fixed uniform background, with zero incident
Coulomb logarithms for every immobile population. See the
[package tracker](OPENCODE_PACKAGE_STATUS.md) for qualification.

The public operations are:

```julia
composed = CollisionalEMPICStepper(inner, species;
    dt, rng, coulomb_log,
    epsilon0=N0, weight_to_number=N0, u_floor,
    collision_velocity_policy=:integer_endpoint)
init!(composed, species)
step!(composed, species, dt)
diagnostic = electromagnetic_diagnostics(composed, species)
save_checkpoint(path, composed, species)
archive_run(archive_path, composed, species; rng_seed)
# Resume into another matching wrapper and its owned species.
load_archive!(destination, destination_species, archive_path)
```

Here `inner`, the ordered populations, positive resolved `dt`, explicit
Xoshiro or MersenneTwister RNG, collision logarithms and normalization are supplied
by the caller. A scalar or symmetric species-by-species matrix supplies
`coulomb_log`; zero entries disable channels. The wrapper deeply copies the RNG
and logarithms. Particle objects, order, counts, charges, masses and field
geometry are fixed. Under the endpoint policy, `dt` is the upper macro interval.
Each positive call may use a different resolved interval up to that bound.
Synchronous and dividing states require resolved `dt_call/n_sub`. Persistent
states apply the existing interval and event-budget rules to the actual
deadline and field partition. For a dividing inner state,
`set_empic_schedule!(composed; species_stride=[...])` updates future strides
and keeps completed per-row intervals. With `species_dt` on the inner state,
the wrapper's schedule setter accepts the persistent proposal keywords
`species_dt`, `species_adaptive`, `species_dt_min`, `schedule_limits` and
`event_budget`. These settings apply to future decisions and preserve pending
deadlines. Initialization requires physical full-time
velocities and seeded physical E/B, resets the physical clock, and preserves the
current RNG stream. Reinitializing a previously advanced inner state requires
the caller to supply physical initial velocities and fields again.

## Normalization and physical scope

Both `epsilon0` and `weight_to_number` are required and must resolve to the same
positive grid-precision value. This is a consistency condition, not a collision
rate fitted to the field step. With reference scales L₀, T₀, M₀, Q₀, the local
collision owner uses εc=εSI M₀L₀³/(Q₀²T₀²) and real count
`w_real=N0*w`, where `N0=weight_to_number`. The force-compatible electric-field
unit is M₀L₀/(Q₀T₀²). Maxwell's source coefficient is then N0/εc, and the field
energy in the stored particle-energy units carries εc/N0. The existing EMPIC
equations and diagnostic use unit coefficients, so this composition requires
εc=N0. Physical-count weights use the pair 1,1; density-normalized weights may
use another matching pair. A `coulomb_normalization(PlasmaUnits(...))` result
cannot be substituted unless its reference units also satisfy this EMPIC
normalization. D<3 retains the collision owner's unit reference transverse extent.

The collision kernel retains its original masses, signed charges, timestep,
widths, count conversion and pair-rate factors. Equal macro-weights inherit its
pairwise momentum/energy conservation to roundoff. Unequal macro-weights inherit
its conservation in expectation. Populations without an active charged pair
channel remain in their carried phase. Finite collision intervals still have sampling
and discretization error. No relativistic collision substitution, bath, fixed
background energy reservoir, source injection, particle growth, or
device/distributed evolution is supplied here.

## Ordering, publication and diagnostics

The canonical field candidate advances positions and E to the next macro
boundary, B to the fast half time and each stored velocity to its own half time.
On the first step it performs the existing physical-state priming. For
`:carried_fast_half`, collisions use the common carried half-time velocities
and new positions.

For `:integer_endpoint`, the candidate centers B at the new integer time with
the canonical half Faraday update from the endpoint E. It gathers both fields
at the new positions. Each mobile row takes a Boris kick of half its just
completed kick interval. For the default split all rows then scatter over the
macro interval at the shared nominal time. The opposite kick with the same gathered fields returns
each changed velocity to its carried phase. Markers with unchanged
scattering output retain their original carried bits. The next field step
uses the scattered velocities and the original field and species phase
history.

With `split=:coulomb_field_coulomb`, scattering takes place in two half
intervals around the full electromagnetic map. The first uses the old
positions and the preceding species and magnetic intervals. At step zero it
uses the supplied physical velocities before canonical leapfrog priming. The
actual drift starts with the first collision's output. The second uses the
new positions and completed intervals. Both calls use the same staged RNG.
Weak stochastic order and convergence under changes in macro intervals or
strides remain to be measured.

### Persistent event endpoint

Select `species_dt` on a generic `EMPIC` collection and use
`collision_velocity_policy=:integer_endpoint` on the wrapper. The event
calendar still sets the field segments and per-species kicks. At a collision
boundary, the carried velocity for population `i` is centered at the exact
calendar midpoint of `last[i]` and `next[i]`. The signed difference from this
midpoint to the common boundary `time` gives the Boris map duration. The
collision uses that exact rational duration with the stored charge, mass and
gathered fields. A velocity centered in the future maps backward, a centered
velocity already at the boundary needs no map, and a velocity centered in
the past maps forward. Boundary E is gathered directly and B is centered
using the preceding actual field segment. The inverse phase map uses the
same fields. These frozen-field maps define the split convention.

The field-first split scatters after the canonical event advance. The
two-sided split also scatters before that advance at the previous boundary,
using full-time velocities for the first step. A pending kick at the
boundary remains due and is executed by the original event calendar when the
following field advance begins. Only changed velocities are mapped back.
The endpoint collision updates the staged velocity shadow. The completed
segments and their charge and current history retain the actual preceding
drift sources. The next trajectory uses the new velocities. Diagnostics
report the exact calendar `source_time` and rounded `collision_public_time`.
The source count tracks the completed inner macro calls in this policy.

Collisions leave positions, charges, masses, weights and provenance unchanged.
The stored current remains the actual preceding drift source, and charge
snapshots retain the same discrete continuity relation. No postcollision current
refresh or second Maxwell update is performed. The canonical Fourier/Nyquist and
range/conditioning limits remain. Diagnostics delegate the canonical stored-time
particle moments and shared field energy, with nominal half-time offsets and the
completed source clock/count. Endpoint diagnostics also report the last and
cumulative signed kinetic-energy changes in the common collision phase and
in the carried phase. Each receipt reduces the actual stored before/after
velocities exactly using the represented macro weights and masses. Their
difference includes the influence of translating the collision impulse
through the force map, including rounding. For the two-sided split the receipts
sum both collisions. Diagnostics also report the initial half alone as
`last_initial_synchronous_collision_work` and `last_initial_carried_collision_work`.
The nonrelativistic momentum
reduction retains its range limits. Diagnostics report stored states without
projecting energy.

The field map, collisions and RNG advance on private candidates before one
prevalidated publication. A failed input, field, arithmetic or sampling stage
leaves public fields, particles, clock, initialization/phase, source ledger and
live RNG unchanged. Private FFT, field/particle/RNG candidates and collision
scratch may change and are reset before use. All-zero logarithms skip collision
and RNG reset/copy; the field candidate/publication owners are the ordinary EMPIC
owners. Zero dt validates and preserves the completed boundary without priming
or RNG draws. The carried policy requires every nonzero call to equal the
configured interval.

Standard Array/Vector storage identities remain. Resource exhaustion,
OS-protected memory, custom setter side effects and concurrent external mutation
are outside the ordinary publication guarantee. Calls require independent
states, grids, populations and RNGs. Directly advancing or changing the borrowed
inner state outside the wrapper invalidates its source/phase contract. External
particle or field edits retain the existing EMPIC requirement for consistent
sources and declared velocity phases; the wrapper adds no injection-current model.

### Fixed sources at the integer endpoint

With `collision_velocity_policy=:integer_endpoint`, the inner collection may
carry a nonzero `background_charge` and populations declared `mobile=false`.
This holds for synchronous, dividing and persistent-event collections and
for both splits. Every Coulomb channel that touches an immobile population,
including its self-channel, needs an exactly zero logarithm. Construction
and every later binding check reject a nonzero incident logarithm.

A fixed row stores `v = 0` at every time level, so it has no carried
velocity phase. Its endpoint lag is zero. It takes no gather, Boris phase
map, impulse or work receipt, and its row is excluded from the endpoint
counts even when its charge is nonzero. The receipts therefore sum over
mobile rows only, for example
`ΔK_sync = Σ_{i mobile} Σ_p m_i w_p (|v_after|² − |v_before|²)/2`.
The background has no energy reservoir and receives no impulse.

Fixed sources add no drift current. A fixed row deposits the same charge
in `rho_n` and `rho_np1`, so the continuity relation of the actual drift
segments is unchanged. The background enters only the exact charge target
of the Gauss solve and the neutrality admission. Diagnostics report it as
`background_charge`, and fixed rows have zero `velocity_time_offsets`.

Scattering must leave every fixed row bit-for-bit unchanged. After each
endpoint collision the wrapper compares the staged fixed velocities with
the owners' stored values. A difference throws an `ArgumentError` before the
RNG copy and publication, so no partial state is committed. The
carried-half policy still rejects every fixed source.

### Full-time coupled endpoint

Use `collision_velocity_policy=:full_time_endpoint` with an `EMPIC` collection
configured with `error_control`, `species_dt` and `event_budget`, and with the
default `split=:field_then_coulomb`. The coupled controller completes its accepted
Euler–Heun intervals on a common clock. The Coulomb kernel then uses the
accepted macro endpoint positions and velocities and the represented duration
passed to the macro call. There is no extra field interval or half-kick. The
controller's subinterval clock and the accumulated represented duration of its
accepted intervals remain available separately.
Use `set_empic_schedule!(state; error_control=proposal)` at a completed
boundary to change future controller settings while preserving the admitted
policy and receipt of the last macro.

The stored E, B, continuity-projected current, raw transverse source and charge
rows come from the accepted field branch. They remain the same after scattering.
The report keeps its original accepted high-stage particles. The live velocity
at this boundary is the post-collision value that supplies the next field solve.
Diagnostics report the exact scheduler `source_time`, represented
`collision_public_time`, `collision_last_duration`, zero velocity offset and
the last and cumulative `endpoint_coulomb` transfer. For original phase-space
values immediately before and after scattering, that signed transfer is
`Δp = sum(m*w*(v_after - v_before))` and
`ΔK = sum(m*w*(|v_after|² - |v_before|²))/2`, evaluated exactly on stored values.
The field error-control ledger excludes this impulse by deducting its cumulative
represented energy change from the measured energy change. Unequal-weight
scattering still conserves energy and momentum in expectation.

The full-time endpoint can also use the collection's prescribed
`background_charge` or immobile populations declared with `mobile=false`
on their rows. These sources contribute their fixed charge to the field
solve. They contribute no trajectory current and do not scatter. Supply
an exactly zero Coulomb logarithm for every channel involving an
immobile population, including its self-channel. A symmetric matrix
can still enable the mobile self- and cross-channels. Their original
population and pair order determine the collision stream. The background
density and mobility mask are fixed. The field's exact charge accounting
and existing neutrality admission include both fixed and mobile sources.

Field adaptation and rejections run before scattering. Fields, source velocity
outputs and the advanced live RNG publish only after both maps and the endpoint
accounting pass. The same explicit owner handles initialization and restart.
This policy is a one-sided stochastic split on the persistent macro
calendar. It does not assign separate collision times to the adaptive
field subintervals, and it has no weak-order guarantee. NGP, planar
polarization, relativity and distributed or device ownership remain separate.

## Restart and remaining work

The first two `:collisional_empic` schemas tag the endpoint as
`collision_position_policy=:new_integer`. Schema 1 uses
`collision_velocity_policy=:carried_fast_half` and `split_policy=1`.
Schema 2 uses `:integer_endpoint` with last and cumulative work in both phases.
Schema 3 uses `:integer_endpoint` with
`collision_position_policy=:persistent_event_endpoint`. It embeds the
canonical persistent payload with proposals, exact pending deadlines,
segment reports and postcollision velocities, plus the collision work
receipts. Schemas 6 and 7 are the fixed-source forms of schemas 2 and 3,
with the same payload inventory and position policies `:new_integer` and
`:persistent_event_endpoint`. They bind a nonzero background or an immobile
population through the nested mobility and background configuration.
Schemas 2 and 3 still load into all-mobile zero-background destinations.
Fixed-source and all-mobile payloads cannot be interchanged.
Schemas 4 and 5 use `:full_time_endpoint` and
`collision_position_policy=:coupled_macro_endpoint`. Schema 4 covers
all-mobile zero-background collections. Schema 5 binds a nonzero fixed
background or an immobile population through the nested mobility and
background configuration. The nested coupled
checkpoint retains the original accepted high-stage particles, post-collision
particles, and exact endpoint transfers. Active steps also save the Xoshiro
state at source opening. The loader replays the cell-local collision from
those original operands to check the stored velocity output and closing RNG
before publication. The inner replay also verifies fixed particle velocities
and fields at the collision boundary. A destination must have the matching
schedule family and fixed sources.
`split_policy=1` stores the field-then-collision composition. `split_policy=2`
stores the two-sided composition and its separate initial-half work.
Each embeds the canonical generic EMPIC collection payload, the complete
advanced RNG/algorithm/runtime, collision settings and completed source ledger.
The endpoint payload also carries the nested dividing schedule and history
when selected. Only initialized ready boundaries save. The original field/current/charge arrays restore without a
projection or recomputation. Full RNG state, not seed provenance, determines
stochastic continuation in the same Julia runtime/platform.

Use `load_checkpoint!` for a raw checkpoint and `load_archive!` to verify
the run checksum and restore its payload. Both validate and detach the complete
incoming graph before publication.
Destinations require matching fixed population counts and ordinary Vector
storage; saved weights, ids/tags, phase space and physical fields replace their
values in place. Field/collision configuration, normalization and RNG algorithm
must match. Fresh matching wrappers can load without `init!` afterward. Old
deterministic EMPIC and CollisionalHybrid payloads cannot substitute for this
schema; the shared checksum/archive container remains version 4.

Source/caller/inverse review is separate from runtime acceptance. Existing tests,
compiler assertions and tolerances remain unchanged. The runtime acceptance gate covers a noncommuting two-stride field/collision
reference with variable intervals, no-change and rejected-step controls,
collision rates and relaxation, weak-order refinement of the two-sided split,
exact work, raw/archive
advanced-RNG continuation and complete-call cost. Persistent coverage also
needs signed-offset oracles, deadline ties, late failure after an initial
scatter, no-collision reduction and same-runtime continuation across pending
events. Full-time endpoint acceptance still needs an active noncommuting
reference, exact represented transfer and current controls, all-zero reduction,
late transactional failure, and bitwise raw and archive continuation through
variable accepted durations. Broader CAP-010 physics and backends remain open.
Hosted runtime acceptance of the fixed-source integer endpoint is pending.

The separate [actual-pencil collisional EM source](DISTRIBUTED_COLLISIONAL_EMPIC.md)
now composes the distributed model with the same local scheduler on admitted
owned cells. It preserves actual drift-current/field history and full per-rank
RNG/physical state in one matching-layout generation. Local counts may change
through migration. Runtime, statistics and restart acceptance remain deferred;
the serial schema above and the distributed schema are distinct.
