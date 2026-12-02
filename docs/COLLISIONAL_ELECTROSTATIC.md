# Electrostatic PIC with local Coulomb collisions

Source implements fixed-step Lie and variable-step symmetric-stage policies.
Runtime acceptance of the symmetric policy is deferred. Numerical, stochastic,
compiler, formatter and resource gates for that policy remain open.

`CollisionalElectrostaticPIC` composes the generic periodic `ElectrostaticPIC`
collection with the existing cell-local `collide_coulomb!`. It supports CPU
Float32/64 in D=1–3, all three velocity components, ordinary Vector particle
leaves, arbitrary finite signed charges, positive masses and nonnegative weights.
All populations are mobile. The inner collection uses its canonical CIC and
periodic spectral Poisson owners, zero stored background and `neutrality=:require`.
Nearest rounding and gradual underflow are required and never changed internally.

```julia
composed = CollisionalElectrostaticPIC(inner, species;
    dt, rng, coulomb_log,
    epsilon0=N0, weight_to_number=N0, u_floor,
    split=:coulomb_verlet_coulomb)
init!(composed, species)
step!(composed, species, dt)
step!(composed, species, next_dt)
diagnostic = electrostatic_diagnostics(composed, species)
save_checkpoint(path, composed, species)
archive_run(archive_path, composed, species; rng_seed)
```

The caller supplies an unprimed generic collection, ordered populations, a
positive resolved default `dt`, explicit Xoshiro or MersenneTwister, scalar or symmetric
species-by-species logarithms, and collision normalization. The wrapper deeply
copies RNG/logs. Population objects/order/counts/q/m, field/collision settings and
the split policy stay fixed. `step!(composed, species)` uses the configured
`dt`. Only `:coulomb_verlet_coulomb` admits a different positive duration.
Evolution leaves weights, ids and tags unchanged. Typed empty
collections and empty populations retain the underlying owners' behavior.

## Normalization and physical scope

Both `epsilon0` and `weight_to_number` are required and must resolve to the same
positive grid-precision value. With reference scales L0,T0,M0,Q0, the collision
owner uses epsilon_c=epsilonSI*M0*L0³/(Q0²*T0²) and real count `w_real=N0*w`,
where N0=weight_to_number. The electric unit required by the particle force is
M0*L0/(Q0*T0²). Poisson then has source coefficient N0/epsilon_c, and field energy
in the stored particle-energy units carries epsilon_c/N0. The canonical ES
equations and energy use coefficient 1, so this composition requires epsilon_c=N0.
Physical-count weights use 1,1 in a consistent normalized unit system; another
matching pair can represent density-normalized weights. An arbitrary
`coulomb_normalization(PlasmaUnits(...))` pair must not be substituted unless its
reference units also satisfy this solver's normalization. D<3 retains the local
collision owner's unit reference transverse extent.

The original charge/mass, density deposition, force, coordinate, Poisson and
collision-rate owners remain canonical. Equal macro-weights inherit pairwise
momentum/energy conservation to roundoff; unequal weights inherit conservation
in expectation. Finite collision intervals still have sampling/discretization
error. No fixed bath, compensating reservoir, relativistic collision replacement,
source injection, particle growth, subcycling, or device/distributed evolution
is supplied by this serial model. A separate
[actual-pencil collisional ES source](DISTRIBUTED_COLLISIONAL_ELECTROSTATIC.md)
provides admitted owned-cell execution and full per-rank RNG/physical persistence,
with runtime acceptance deferred. The periodic zero-mode, neutrality-tolerance,
CIC/spectral and existing range/conditioning limits remain.

## Time levels, failure and ownership

Initialize with physical full-time velocities. `init!` recomputes the self-field,
resets phase/history and the wrapper clock, and preserves the current RNG stream.
The default Lie policy carries half-time velocities after advancement. To
reinitialize a Lie state, supply full-time velocities again.

The default `:field_then_coulomb` policy first forms the canonical ES
kick/drift/Poisson candidate. Positions, E and charge density are at the new
integer boundary and velocities are at the preceding half level. Coulomb
scattering over `h` uses the new positions and keeps the half-time velocity
label. This is the existing field-first Lie split.

For `:coulomb_verlet_coulomb`, every ready boundary has full-time velocities.
With one input interval `h`, form the complete private update in this order:

1. Scatter over `h/2` in the cells of the old positions.
2. Gather the old E at those positions and add the forward electric impulse
   `(h/2)*(q/m)*E`. Drift over `h` with the resulting velocity and wrap the new
   positions through the canonical periodic coordinate owner.
3. Deposit charge and solve Poisson at the new positions. Gather that field and
   add the second forward electric impulse `(h/2)*(q/m)*E`.
4. Scatter over `h/2` in the cells of the new positions, with full-time
   velocities. Keep the new field and density.

ES requires a Poisson update only after the drift. Both collision stages act
on velocities while leaving charge and positions unchanged. The signed kicks
integrate the held electric forces at their own boundary positions. No
velocity conversion from an earlier timestep enters the next interval, so
consecutive positive `h` values can differ. The nested ES records unprimed
storage and zero leapfrog history, which give a diagnostic velocity offset of
zero. The wrapper retains the previous actual `source_last_dt`.

The electric map is velocity Verlet with a self-field at each boundary. The
outer stochastic stage order is symmetric. The finite Takizuka–Abe pair
update and pairing rules are discrete transition kernels. A weak order result
would require independent noncommuting field/source and statistical
refinement, along with range and cell-crossing acceptance.

`source_time` and `source_count` are the wrapper's sole physical clock and
completed collision ledger. The inner ES state has no independent clock. Each
positive operation preflights finite strictly advancing stored time and count
range. Time accumulates with the canonical stored addition; it is not rebuilt as
count*h. Diagnostics reuse canonical particle moments and one field energy,
and report the actual stored velocity offset and wrapper clock. The existing
nonrelativistic momentum reduction's range limitations remain. The discrete
source and field updates have independent conservation and sampling errors.

Fields, particles, priming/history, clock and advanced RNG stage before one
prevalidated publication. An expected input, arithmetic or sampling error leaves
public state and live RNG unchanged. For the symmetric policy, both half
stages consume the same private RNG in order, starting with the old positions.
The live stream advances only after both collision stages and the field update
succeed. Private particle/Poisson/gather/FFT, collision and candidate RNG
scratch may change and resets before reuse. Zero duration validates a completed
boundary without priming or draws. All-zero logarithms skip collisions and both
RNG reset/copy operations. Ordinary fixed-size public array identities remain.

The inner state, grid and populations are borrowed exclusively. A direct extra
same-h inner advance after priming leaves its phase flags unchanged and **cannot
be detected** from current inner metadata. Do not advance or refresh it outside
the wrapper. External phase-space/weight edits retain the underlying ES need for
a consistent old field and correctly labelled velocities; there is no injection
owner. Independent states/grids/populations are required for concurrency.
Readonly Fourier metadata, physical/candidate fields, gathers, collision scratch,
particles and writable RNG buffers must keep their declared independent roles.
Resource exhaustion, OS-protected storage, custom setters and concurrent external
mutation are outside the ordinary publication guarantee.

## Restart

The default `:collisional_espic` schema 1 requires integer `split_policy=1`,
`collision_position_policy=:new_integer` and
`collision_velocity_policy=:carried_half`. Schema 2 uses `split_policy=2`,
`collision_position_policy=:old_and_new_integer` and
`collision_velocity_policy=:full_time`. It also stores `source_last_dt`, the
last actual accepted interval, and requires no nested leapfrog history.
Both schemas store the canonical generic ES payload, sole source clock/count,
fixed settings and complete advanced RNG/algorithm/runtime. Only initialized
ready boundaries save, and the destination must use the same split policy.
A seed provenance record does not replace advanced stochastic state.

Restore validates and detaches the entire incoming graph before publication.
Destinations require matching fixed counts/q/m, field/collision configuration,
normalization, ordinary Vector storage and RNG algorithm/runtime. Saved weights,
ids/tags, phase space and physical E/ne replace values in place. Old destination
physical/clock/inner-phase values may be replaced; source metadata must pass all
clock/phase/history checks. Fresh matching wrappers can load without another
`init!`. Fields restore verbatim, without a Poisson projection or density refresh.
Derived collision/FFT/candidate RNG scratch resets before use. Deterministic ES,
CollisionalHybrid and CollisionalEMPIC payloads cannot substitute; the checksum/
archive container remains version 4.

The symmetric path needs independent coupled convergence, collision relaxation,
rollback/retry, advanced-RNG restart, formatting/JET and full-call cost checks.
