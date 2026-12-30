# Electromagnetic PIC with local Coulomb collisions

`CollisionalEMPICStepper` composes the generic `EMPIC` species collection with
cell-local [`collide_coulomb!`](LOCAL_COULOMB.md). Three collision velocity
policies set where in the field cycle the collision acts.

```julia
composed = CollisionalEMPICStepper(inner, species;
    dt, rng, coulomb_log,
    epsilon0=N0, weight_to_number=N0, u_floor=1e-3,
    angle_law=:takizuka_abe,                      # or :exact_mean
    collision_velocity_policy=:integer_endpoint,  # or :carried_fast_half, :full_time_endpoint
    split=:field_then_coulomb)                    # or :coulomb_field_coulomb
init!(composed, species)          # physical full-time velocities and seeded E/B
step!(composed, species, h)
diagnostic = electromagnetic_diagnostics(composed, species)
save_checkpoint(path, composed, species)
archive_run(archive_path, composed, species; rng_seed)
load_archive!(destination, destination_species, archive_path)
```

## Scope

- CPU, Float32/Float64, D = 1–3, three velocity components, ordinary `Vector`
  particle leaves, finite signed charges, positive masses, nonnegative weights.
- The inner `EMPIC` must be nonrelativistic with `neutrality=:require` and an
  NGP, CIC, TSC or PCS shape.
- Nearest rounding and gradual underflow are required.
- `rng` is an explicit `Xoshiro` or `MersenneTwister` (deep-copied);
  `:full_time_endpoint` requires `Xoshiro`.
- `coulomb_log` is a scalar or symmetric species-by-species matrix; zero
  entries disable channels.

Population objects, order, counts, q/m, field geometry and collision settings
are fixed. The wrapper borrows the inner state exclusively; advancing it
directly invalidates the source and phase contract. No relativistic
collisions, bath, injection, particle growth, or device evolution is provided.
The MPI variant is documented in
[distributed collisional EMPIC](DISTRIBUTED_COLLISIONAL_EMPIC.md).

## Normalization

`epsilon0` and `weight_to_number` are required and must resolve to the same
positive grid-precision value. With reference scales L0, T0, M0, Q0 the
collision owner uses

    epsilon_c = epsilon_SI * M0 * L0^3 / (Q0^2 * T0^2),   w_real = N0 * w,

with `N0 = weight_to_number`. Maxwell's source coefficient is then
`N0/epsilon_c`; the EMPIC equations use unit coefficients, so the composition
requires `epsilon_c = N0`. Physical-count weights use `1, 1`;
density-normalized weights may use another matching pair. A
`coulomb_normalization(PlasmaUnits(...))` result may be used only if its
reference units also satisfy this condition. For D < 3 the collision owner
keeps its unit reference transverse extent.

## Collision velocity policies

| Policy | Inner collection | `step!` interval | Fixed sources |
|---|---|---|---|
| `:carried_fast_half` (default) | synchronous; any fixed `n_sub` | must equal `dt` | allowed |
| `:integer_endpoint` | synchronous, dividing-stride or persistent-event; any fixed `n_sub` | any resolved positive `h ≤ dt` | allowed |
| `:full_time_endpoint` | coupled `error_control` schedule, CIC/TSC/PCS, no radiation | macro duration | allowed |

All policies leave positions, charges, masses, weights and provenance
unchanged. The stored current remains the actual drift source of the preceding
field step; there is no post-collision current refresh or second Maxwell
update.

### Carried fast half

The field candidate completes all `n_sub` substeps over the fixed macro
interval. At the new boundary, E and positions are at integer time, while B
and every mobile velocity are at the final fast half-time. One Coulomb
scatter uses those velocities at the new positions for the requested macro
duration `dt`. The scatter leaves the last drift current and charges in
place. Different species kick schedules use the integer endpoint policy.

The fast interval is `dt/n_sub` rounded in grid precision. The public
field and source clocks advance by the represented fast interval at every
substep. Repeated rounded additions may differ from adding `dt` once.
Both carried schemas validate the published clock by replaying rounded fast
intervals from initialization.

### Integer endpoint

The candidate centers B at the new integer time with the canonical half
Faraday update, and gathers E and B at the new positions. Each mobile row is
mapped by a Boris kick of half its last kick interval to the common collision
time, scattered over the macro interval, and mapped back by the opposite kick
with the same fields. Markers left unchanged by scattering keep their original
carried bits. For a dividing schedule, `set_empic_schedule!(composed;
species_stride=[...])` changes future strides.

With `split=:coulomb_field_coulomb` the integer-endpoint scattering is
split into two halves around the full field map. The first half uses the old
positions and previous intervals (the physical velocities on step zero); the
second uses the new positions. Both halves draw from the same staged RNG.

### Persistent event endpoint

Use `species_dt` on the `EMPIC` collection with `:integer_endpoint`. The event
calendar still sets field segments and per-species kicks. At a collision
boundary the carried velocity of population `i` is centered at the calendar
midpoint of `last[i]` and `next[i]`; the signed difference from that midpoint
to the boundary time is the Boris map duration (forward, backward or zero).
Boundary E is gathered directly and B is centered with the preceding field
segment. Pending kicks stay due and are executed by the calendar on the next
field advance. `set_empic_schedule!` also accepts `species_dt`,
`species_adaptive`, `species_dt_min`, `schedule_limits` and `event_budget`
for future decisions; pending deadlines are preserved.

The event midpoint can differ from the endpoint by an exact fraction
that rounds on conversion to grid precision. Each population prepares
that signed duration and the original charge-to-mass ratio once per
direction. The Boris map uses bounded double-double arithmetic when it
certifies the rounding of all three outputs. An ambiguous component
triggers a rational evaluation of the entire kick. Fixed and dividing
schedules retain their original floating-point kicks.

### Fixed charge sources

Every policy admits a nonzero `background_charge` and populations declared
`mobile=false`. Every Coulomb channel touching an immobile population,
including its self-channel, needs an
exactly zero logarithm; construction and every later binding check reject a
nonzero one.

A fixed row stores `v = 0`, takes no gather, phase map, impulse or work
receipt, and adds no drift current. It deposits the same charge in `rho_n` and
`rho_np1`, so the continuity relation is unchanged. The background enters only
the Gauss charge target and neutrality admission. Diagnostics report it as
`background_charge`, and fixed rows have zero `velocity_time_offsets`. If
scattering changes any stored fixed velocity bit, the step throws an
`ArgumentError` before publication in the carried-half and integer-endpoint
paths.

### Full-time coupled endpoint

Use `:full_time_endpoint` with an `EMPIC` collection configured with
`error_control`, `species_dt` and `event_budget` (see
[coupled error control](EMPIC_COUPLED_ERROR_CONTROL.md)). Under the default
split the controller completes its accepted Euler–Heun intervals; the Coulomb
kernel then acts once on the accepted endpoint positions and velocities for
the represented macro duration. There is no extra field interval or half-kick.
Stored E, B, current and charge come from the accepted field branch and are
not changed by scattering. The controller's energy accounting keeps the
collision transfer separate from the field-map defect. Use
`set_empic_schedule!(composed; error_control=proposal)` at a completed
boundary to change future controller settings.

With `split=:coulomb_field_coulomb`, apply one half collision to synchronized
velocities before the first field trial and the other after the accepted macro
endpoint. Both durations are half of the represented request. The controller
uses the same scattered opening state through its adaptive field retries.
Positions and charge stay fixed during both collisions. The source owns both
draw sequences and publishes them only with the completed macro state.
Qualification needs work and RNG replay, rollback after a late rejected macro,
and independent weak-order evidence.

## Diagnostics and work receipts

Diagnostics reuse the inner particle moments and field energy and add
`split_policy` and `source_count`. Synchronous and dividing endpoints report
`source_time`; persistent and full-time endpoints report the exact calendar
`source_time` from the inner state plus `collision_public_time`. Subcycled
or fixed-source carried states also report `collision_last_duration` and
the exact signed nominal half-interval in `collision_velocity_time_offset`.
The full-time policy also reports `collision_last_duration` and the `endpoint_coulomb`
ledger of last and cumulative transfers, for stored values immediately before
and after scattering. The two-sided full-time diagnostic also reports separate
`opening_coulomb` and `closing_coulomb` transfers.

    Δp = Σ m w (v_after − v_before),   ΔK = Σ m w (|v_after|² − |v_before|²) / 2.

The integer endpoint reports exact `Rational{BigInt}` kinetic-energy changes
over mobile rows, in the common collision phase and in the carried phase:
`last_synchronous_collision_work`, `last_carried_collision_work` and their
`cumulative_*` sums. Their difference is the work of the frozen-field phase
maps, including rounding. The two-sided split sums both halves and also
reports `last_initial_synchronous_collision_work` and
`last_initial_carried_collision_work` for the opening half.

## Failures and ownership

The field map, collisions and RNG advance on private candidates and publish
together. A failed input, field, arithmetic or sampling stage leaves public
fields, particles, clock, phase, source ledger and live RNG unchanged. Zero
`dt` validates the boundary without priming or draws. All-zero logarithms skip
collision and RNG copying. Calls need independent states, grids, populations
and RNGs. External particle or field edits keep the EMPIC requirement for
consistent sources and declared velocity phases.

## Restart

`:collisional_empic` schemas:

| Schema | Velocity policy | `collision_position_policy` | Sources |
|---|---|---|---|
| 1 | `:carried_fast_half` | `:new_integer` | all mobile, zero background |
| 2 | `:integer_endpoint` | `:new_integer` | all mobile, zero background |
| 3 | `:integer_endpoint` (persistent) | `:persistent_event_endpoint` | all mobile, zero background |
| 4 | `:full_time_endpoint` | `:coupled_macro_endpoint` | all mobile, zero background |
| 5 | `:full_time_endpoint` | `:coupled_macro_endpoint` | fixed background or immobile rows |
| 6 | `:integer_endpoint` | `:new_integer` | fixed background or immobile rows |
| 7 | `:integer_endpoint` (persistent) | `:persistent_event_endpoint` | fixed background or immobile rows |
| 8 | `:carried_fast_half` with subcycling or fixed sources | `:new_integer` | zero or nonzero background, mobile or immobile rows |
| 9 | `:full_time_endpoint`, two-sided split | `:coupled_macro_opening_and_endpoint` | all mobile, zero background |
| 10 | `:full_time_endpoint`, two-sided split | `:coupled_macro_opening_and_endpoint` | fixed background or immobile rows |

For carried and integer endpoints, `split_policy = 1` is field-then-collision
and `2` is the two-sided split, which also stores the opening-half work.
Each payload embeds the generic EMPIC
collection state (with the dividing schedule or persistent calendar when
selected), the full advanced RNG with its algorithm and runtime, collision
settings, the source ledger and, for endpoint policies, the work receipts.
Each restore requires the same mobility, background, field subdivision and
collision policy.

For synchronous and dividing integer endpoints, the first macro has a known
clock origin. Restore checks its rounded fast-step sum. Later checkpoints
retain only the most recent variable duration. Restore bounds earlier
fast steps by their minimum resolved increment and the configured cap
divided by the field subdivision. It then applies the known final
increments at both bounds using the same rounded clock additions.
With two completed macros and multiple substeps, it also checks that
some admissible first request reaches the final clock after both sets
of rounded additions. For persistent and full-time calendars the
exact sum of earlier requests cannot exceed their count times the
fixed cap. This bound cannot recover every earlier duration.
A saved mobile interval must
equal that duration divided by a valid number of kicks, even if the next
stride has changed. Work must be zero when every nonzero logarithm touches
a neutral species.

The full-time schemas also store the accepted high-stage particles, the
post-collision particles, the exact transfer and the Xoshiro state at source
opening. Schemas 9/10 add the opening particle witness when the source is
active. The loader replays that half before the endpoint half in the same
RNG stream and verifies both resulting velocities and the final RNG.
In schemas 4/5 and 9/10, `split_policy = 3` and `4` respectively identify the
[exact weight comparison](LOCAL_COULOMB.md#unequal-weight-decisions).
Legacy policies 1 and 2 replay the original rounded comparison. A zero
step, refusal or immediate resave retains the recorded policy. A fresh
initialization or the next accepted positive step selects policy 3 or 4.
Older readers refuse these policies.

Use `load_checkpoint!` for a raw file and `load_archive!` to verify the run
checksum first. Both validate the whole payload before publication. The
destination needs matching counts, `Vector` storage, field and collision
configuration, normalization, schedule family, fixed sources and RNG
algorithm. Fields restore verbatim without projection. A fresh matching
wrapper continues without `init!`. Plain EMPIC and collisional hybrid
payloads are rejected; the archive container stays version 4. Bitwise
stochastic continuation requires the same Julia runtime and platform.

## Tests and status

[`test/integrators/collisional_empic.jl`](../test/integrators/collisional_empic.jl)
checks the field and collision stages, signed work, restart and rejected inputs.
It also exhausts the field budget after the opening scatter and compares the
retry with an uninterrupted step.

Run the CPU transfer and restart study on one thread with

```sh
julia --startup-file=no --threads=1 --project=. benchmark/collisional_empic.jl
```

The [script](../benchmark/collisional_empic.jl) uses a fixed charge population
and a uniform background in all nine combinations of schedule and split. Two
mobile beams start with zero net current. Each case checks the first scatter
of 2,560 unequal-weight pairs against the exact-mean angle law. It reports
heavy recoil acceptance, axial slowing, transverse second moments and signed
momentum and energy changes per pair in units of the light marker weight.
The limit is six standard errors for each mean. For two-sided runs the
opening scatter drives a transverse current. A separate opening collision
followed by a field-first step at half the logarithm must reproduce the
fields, particle values and RNG.

A new Julia process restores both checkpoint formats and repeats the next
step after any proposal change. The log records the absolute continuity
defect on the final field segment of each subsequent macro and the time
and allocated bytes for three steps after warmup. These costs describe this
workload. Weak order and device or rank changes need separate evidence.
See P31 and P37 in [package status](OPENCODE_PACKAGE_STATUS.md).

The [nine cases at `625563a9`](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/51892894082/job/160438223979)
passed both forms of restart. The largest absolute continuity defect
was 1.09 × 10⁻¹⁹ or less. The column σ gives the largest departure from
the analytic means in units of its standard error. The limit was six.
Step times and allocations are medians of three samples.

| Schedule | Collision times | σ | Step (ms) | Allocated (MB) |
| --- | --- | ---: | ---: | ---: |
| Carried | Closing | 2.278 | 4.74 | 0.47 |
| Integer | Closing | 1.844 | 6.22 | 0.67 |
| Integer | Both | 2.404 | 8.49 | 0.98 |
| Dividing | Closing | 1.663 | 5.93 | 0.68 |
| Dividing | Both | 1.533 | 8.17 | 1.00 |
| Persistent events | Closing | 2.607 | 340.97 | 168.85 |
| Persistent events | Both | 1.717 | 413.71 | 271.46 |
| Full time | Closing | 2.279 | 71.51 | 39.98 |
| Full time | Both | 2.465 | 95.56 | 32.64 |

### Weak order with fresh collision partners

In an [independent homogeneous plasma study](../benchmark/measurements/source_moments_2026_12_28/README.md#which-moments-converge-at-second-order)
the source changes the current entering the field solve. Conditioning
on each random matching gives second-order convergence of the mean
field and first-order convergence of the velocity anisotropy at
finite population greater than one. At 8,192 markers per species
the measured anisotropy orders were 1.057 ± 0.072 and 1.117 ± 0.050
for equal and alternating intervals. All 160 measured means agreed
with the discrete reference within 2.602 standard errors. Four of
the six original coarse fits missed their order or uncertainty limits.

### Cost of changing the velocity clock

At an event the time offset can have either sign. Revision `9131e93e`
prepares the exact offset and charge-to-mass ratio once per population.
It accepts a Boris kick only when the enclosing bounds agree on the
rounded result. Otherwise it evaluates the kick with exact rationals.

The [paired run](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/51895773342/job/160447473273)
compared `625563a9` and `9131e93e` on one runner. All saved values agreed,
and both versions repeated the next step from the checkpoint and archive.
Each column gives the median of three warmed steps. The integer schedule
checks the path without a rational event offset.

| Collision schedule | Before (ms) | After (ms) | Before (MB) | After (MB) |
| --- | ---: | ---: | ---: | ---: |
| Persistent events, closing | 377.46 | 13.66 | 168.88 | 2.58 |
| Persistent events, both | 536.47 | 18.89 | 271.48 | 2.85 |
| Integer, both | 7.95 | 7.95 | 0.98 | 0.93 |
