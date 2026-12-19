# Electrostatic PIC with local Coulomb collisions

`CollisionalElectrostaticPIC` composes the periodic species-collection
`ElectrostaticPIC` with cell-local [`collide_coulomb!`](LOCAL_COULOMB.md).
It offers two split policies: a fixed-step field-then-collision Lie split
(default) and a variable-step Coulomb–Verlet–Coulomb split.

```julia
composed = CollisionalElectrostaticPIC(inner, species;
    dt, rng, coulomb_log,
    epsilon0=N0, weight_to_number=N0, u_floor=1e-3,
    split=:field_then_coulomb)      # or :coulomb_verlet_coulomb
init!(composed, species)            # physical full-time velocities
step!(composed, species)            # configured dt
step!(composed, species, h)         # h ≠ dt only for :coulomb_verlet_coulomb
diagnostic = electrostatic_diagnostics(composed, species)
save_checkpoint(path, composed, species)
archive_run(archive_path, composed, species; rng_seed)
```

## Scope

- CPU, Float32/Float64, D = 1–3, all three velocity components.
- Ordinary `Vector` particle leaves; finite signed charges, positive masses,
  nonnegative weights. All populations are mobile.
- The inner collection uses NGP, CIC (default), TSC or PCS for all gathers
  and deposits, including both Verlet kicks. The periodic spectral Poisson
  solve requires zero background charge and `neutrality=:require` here.
  Collision bins stay tied to the periodic floor cell. Restart requires
  the same particle shape in the nested electrostatic record.
- Nearest rounding and gradual underflow are required and never changed.
- `rng` must be an explicit `Xoshiro` or `MersenneTwister`; it is deep-copied,
  so the caller's stream is not consumed. `coulomb_log` is a scalar or a
  symmetric species-by-species matrix; zero entries disable channels.

Population objects, order, counts, q/m, field and collision settings, `dt`
and the split policy are fixed for the wrapper's lifetime. Evolution leaves
weights, ids and tags unchanged. This model provides no fixed bath, energy
reservoir, relativistic collisions, injection, particle growth, subcycling, or
device or distributed evolution. The MPI variant is documented in
[distributed collisional ES](DISTRIBUTED_COLLISIONAL_ELECTROSTATIC.md).

## Normalization

`epsilon0` and `weight_to_number` are both required and must resolve to the
same positive grid-precision value. With reference scales L0, T0, M0, Q0 the
collision owner uses

    epsilon_c = epsilon_SI * M0 * L0^3 / (Q0^2 * T0^2),   w_real = N0 * w,

where `N0 = weight_to_number`. Poisson then has source coefficient
`N0/epsilon_c`, and the canonical ES equations use coefficient 1, so the
composition requires `epsilon_c = N0`. Physical-count weights use `1, 1` in a
consistent normalized unit system; density-normalized weights may use another
matching pair. Do not substitute an arbitrary
`coulomb_normalization(PlasmaUnits(...))` pair unless its reference units also
satisfy this condition. For D < 3 the collision owner keeps its unit reference
transverse extent.

Equal macro-weights conserve pairwise momentum and energy to roundoff; unequal
weights conserve them in expectation. Finite collision intervals still carry
sampling and splitting error.

## Split policies

**`:field_then_coulomb` (default, fixed `dt`).** The canonical ES
kick/drift/Poisson candidate puts positions, E and charge density at the new
integer time and velocities at the preceding half level. Coulomb scattering
over `h` then acts at the new positions and keeps the half-time velocity
label. Every nonzero `step!` must use the configured `dt`.

**`:coulomb_verlet_coulomb` (variable `h`).** Every ready boundary has
full-time velocities. One step of length `h`:

1. Scatter over `h/2` in the cells of the old positions.
2. Gather the old E and kick by `(h/2)(q/m)E`; drift over `h` and wrap
   through the periodic coordinate owner.
3. Deposit charge and solve Poisson at the new positions; gather and kick by
   `(h/2)(q/m)E`.
4. Scatter over `h/2` in the cells of the new positions.

The electric map is velocity Verlet with a self-consistent field at each
boundary, so consecutive positive `h` may differ. The stage order is
symmetric, but no weak-order claim is made for the stochastic kernel. The
wrapper records the last accepted interval as `source_last_dt`.

### Accounted synchronous split

Set `source_accounting=true` with `split=:coulomb_verlet_coulomb`. The
`source_accounting` diagnostics contain the exact initial total and signed
changes in represented energy and particle momentum. `last` and `cumulative`
each separate `opening_collision`, `verlet` and `closing_collision`.
The collision terms measure kinetic changes at fixed fields. The Verlet
term includes the electric field energy change and the particles' kinetic
change during the field map. Their sum closes the stored endpoint energy
and momentum balance exactly. Numerical and stochastic changes remain
visible in their respective stages.

The wrapper detaches the latest opening particles, electric field and RNG
state, and compresses successive equal step durations into one clock run.
Accounting expects one continuous simulation. Reinitialize before changing
the system's total energy or momentum outside the wrapper.

## Clock, failures and ownership

`source_time` and `source_count` are the only physical clock and collision
ledger; the inner ES state has no independent clock. Time accumulates by
stored addition, not as `count*h`. `init!` recomputes the self-field, resets
phase and clock, and keeps the current RNG stream. To reinitialize a Lie
state, supply full-time velocities again.

Fields, particles, phase, clock and the advanced RNG are staged privately and
published together. An input, arithmetic or sampling error leaves public state
and the live RNG unchanged, so a retry draws the same numbers. Private scratch
may change. In the symmetric policy both halves draw from one staged RNG,
opening half first. Zero `dt` validates the boundary without priming or
draws. All-zero logarithms skip collisions and RNG copying.

The inner state, grid and populations are borrowed exclusively. Do not
advance or refresh the inner state outside the wrapper: an extra same-`dt`
inner advance after priming **cannot be detected**. Concurrent calls need
independent states, grids and populations.

## Restart

| `:collisional_espic` schema | `split_policy` | `collision_position_policy` | `collision_velocity_policy` | Extra field |
|---|---|---|---|---|
| 1 | 1 | `:new_integer` | `:carried_half` | — |
| 2 | 2 | `:old_and_new_integer` | `:full_time` | `source_last_dt` |
| 3 | 2 | `:old_and_new_integer` | `:full_time` | `source_last_dt`, `source_accounting` |

All three schemas store the generic ES collection payload, the source clock and
count, fixed settings and the full advanced RNG with its algorithm and Julia
runtime. Only initialized, completed boundaries save, and the destination must
use the same split policy, counts, q/m, field and collision configuration,
normalization, `Vector` storage and RNG algorithm. A seed in `archive_run` is
provenance only.

Restore validates the whole payload before publication. Weights, ids, tags,
phase space and E/charge density replace destination values in place; fields
restore verbatim without a Poisson re-solve. A fresh matching wrapper can
continue without another `init!`. Plain ES, collisional hybrid and collisional
EMPIC payloads are rejected; the archive container stays version 4.
Bitwise stochastic continuation requires the same Julia runtime and platform.
Schema 3 replays the complete accepted timestep sequence for clock validation.
It also reruns the latest Coulomb–Verlet–Coulomb step in scratch and checks
stage work, fields, particle records and RNG before publishing.
Earlier steps retain cumulative receipts.

## Tests and status

`test/test_collisional_wrappers.jl` constructs and steps the default policy.
For the accounted synchronous split it checks the exact energy and momentum
balance over unequal intervals, zero collision work at zero logarithm, time
reversal without collisions, restart between unequal intervals and rejection
of an altered opening. These checks [pass](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/50464831955) on Julia 1.13.
Further cases compare the deflection of single pairs under both splits with the
exact mean of the sampled law, and follow two single-speed populations to one
temperature and a Maxwellian fourth moment. A plasma wave carried by fast
electrons over heavy ions follows linear moment equations that include the
speed dependence of the scattering rate, and the synchronous split approaches
their continuous solution at second order. These three
[pass](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/50468673545) on Julia 1.13.5. The same wave now also runs under the Lie split, which must
follow its own moment map and converge at first order. That case also
[passes](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/50470303250).
Progress is tracked under P37 in
[package status](OPENCODE_PACKAGE_STATUS.md).
