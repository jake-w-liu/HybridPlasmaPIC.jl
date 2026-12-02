# Rank-owned periodic electrostatic PIC

The source implements a 3D CPU Float32/64 electrostatic collection on actual
physical PencilFFTs pencils with owned density/E, rank-local particles, complete
CIC or TSC stencils, direct migration and a common leapfrog phase. The checksummed
[checkpoint](DISTRIBUTED_ELECTROSTATIC_CHECKPOINT.md) retains complete particles,
density/E and variable-step phase. It defaults to matching layouts and supports
opt-in repartition. The [audit tracker](DEEP_DEBUG_TRACKER.md#current-progress)
records actual-rank verification and outstanding resource gates.

Load PencilArrays/PencilFFTs with HybridPlasmaPIC, construct a
`distributed_fourier_grid`, then call
`distributed_electrostatic_pic(g, species; grid_dc=:project, shape=TSC())` on every
rank for triangular-shaped cloud coupling. Omit `shape` for `CIC()`.
The species collection itself is an ordinary Vector. Every rank supplies the same
number/order of species, with the same q/m; each local population may be empty. Particle leaves must be independent ordinary Vectors of
the matching precision with finite positions/velocities, nonnegative finite
weights, finite signed charge and positive finite mass. The mover retains original
q/m factors. Weights denote particle number; epsilon0 is normalized to one.

## State, phase and ownership

Call `init_espic!(model,species)` with physical full-time velocities. It wraps and
redistributes private copies, forms density/E, then publishes together, resetting
time/step and priming history. The factory alone does not initialize a field.
`step_espic!(model,species,dt)` gathers old E, calls the shared electrostatic Boris
prime/kick/drift owner, migrates to the new owner and solves the new source.
After stepping, velocities are stored at the half level; diagnostics reports its
negative last_dt/2 offset. Variable steps retain the preceding interval convention
of the serial owner. This is not an exact discrete energy conservation law or an
unconditional timestep stability guarantee.

Owner tables come from actual logical pencil ranges and topology rank mappings,
with identical/congruent communicator ordering. A particle belongs to the rank
owning its wrapped lower-cell node for either shape. Each of the eight CIC or
twenty-seven TSC tensor terms uses the canonical periodic stencil. Repeated nodes
on short axes retain every weight term. The transport deduplicates only field-node
requests. Remote field values and exact charge contributions are routed to their
actual node owners, including across periodic seams. Each rank accesses its
fields through global logical views.

Migration can cross any number of domains in one step. It retains every position,
velocity, weight, ID and tag; no particle is created/deleted. Population owner
objects remain stable, but their component arrays can be replaced. Retained
references to old component arrays do not follow migration. Caller-provided IDs
are not silently renumbered or certified globally unique.

After manually changing positions, weights or factors, call `poisson_E!(model)`
to wrap/redistribute and refresh density/E without changing the existing clock or
velocity half level. Added particles must already have velocities at that level.
Use initialization to replace/reorder owners and reset phase. The constructor
species count is fixed. Ordinary stepping requires canonical periodic positions,
correct local ownership and the bound factors used for its carried field.

## Source and neutrality policy

The three existing canonical owners are shared with serial code: periodic cell
coordinates, original-factor exact moment contributions and one vector gather
stencil row. The selected shape supplies both deposition and gather, including
initialization and `poisson_E!` refresh. Charge contributions cross ranks
exactly before normalization by the product of original stored dx values.
Each complete cell density, including the
uniform background, rounds once. This deliberately defines a new density map;
serial normal-path density bits are not promised. Exact arithmetic and byte
serialization have unmeasured cost. Native gather and the canonical pusher retain
their existing operation order given equal inputs. Finite materialized gathers
are required; no complete original-field gather range recovery is claimed.

`neutrality=:require` applies the serial physical-charge check and declared
`charge_rtol` (default 64eps(T)) to original particle/background charges.
`:neutralize` instead declares a uniform physical-policy compensator. Neither
changes weights. The required **explicit** `grid_dc=:project` independently chooses
the canonical Poisson `:neutralize` policy for the represented deposited density.
Standalone Poisson's strict exact-zero `:require` admission is unchanged.

The exact diagnostic ledgers separately report particle charge, physical
background charge and neutrality residual/compensator; deposited-grid charge and
its DC compensator; declared box volume and stored grid volume; background volume
discrepancy and particle-deposition discrepancy. These explain why physical
neutrality does not imply an exactly zero rounded grid sum. Physical-policy and
grid compensators describe the same projection at different representations;
they are not two added backgrounds. No hidden exact charge equality is asserted.

The [canonical Poisson field](DISTRIBUTED_POISSON_FIELD.md) sets derivative-null
DC/Nyquist combinations to zero. Uniform DC projection does not solve every
unresolved Nyquist charge mode. Existing FFT scale, coefficient, finite-output,
conditioning and range boundaries remain; no full Gauss guarantee for such modes.

## Collective publication and diagnostics

Nearest rounding and gradual underflow are required. Converted dt is nonnegative
and either true stored zero or at least 2floatmin(T). A zero step validates then
leaves physical state and scratch unchanged. Nonzero steps require finite clock
advancement. All ranks must invoke model APIs in the same order. The grid and
communicator remain caller/dependency owned; concurrent use is unsupported.

Private particle copies, gathered fields, migrated complete replacements and all
four density/E fields are prepared before publication. Every fallible local
transport preparation/assembly and arithmetic stage agrees before the next
communication. Final publication only rebinds complete same-type particle leaves,
copies fixed ordinary field arrays and assigns typed phase/clocks. Recoverable
prepublication failure preserves physical state on every rank; private work may
change. MPI loss and fatal resource failures retain existing exclusions. Aliases
must be exposed by the supplied ordinary storage and Base.mightalias contracts.

`electrostatic_diagnostics(model,species)` exchanges exact scalar charge, count,
particle momentum, kinetic and field-energy contributions. Momentum retains
original mass, weight and velocity factors before three exact scalar reductions,
then each component rounds once globally; energies also round once and the field
is counted once. Unrepresentable final values return signed Inf. Momentum is at
the stored common velocity half level, with the reported offset, and carries no
exact discrete conservation guarantee. Three additional scalar reductions have
unmeasured cost. No field or population is gathered.
Subcycling, GPU and measured cluster scaling remain open.
A separate [distributed EM source](DISTRIBUTED_EMPIC_IMPLEMENTATION.md) shares this
transport with its canonical mover/current/field owners; its runtime acceptance
and restart acceptance remain open. Its [checkpoint guide](DISTRIBUTED_EMPIC_CHECKPOINT.md)
documents the complete carried current, density endpoints and phase.

A separate [distributed collisional ES source](DISTRIBUTED_COLLISIONAL_ELECTROSTATIC.md)
now composes this private candidate with canonical local Coulomb scheduling on
admitted complete owned cells. That composition requires `CIC()`. It adds fixed
normalization and interval, per-rank RNG staging, a source ledger and complete
physical/RNG persistence. Actual-rank statistical, restart and resource acceptance
remains deferred.

TSC still needs actual-rank checks for independent tensor weights and gathers,
periodic seams, repeated nodes on short axes, failed collective admission and
matching/repartitioned schema-2 continuation. Default CIC comparison and
TSC communication and resource measurements also remain open.
