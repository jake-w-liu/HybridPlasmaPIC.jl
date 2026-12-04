# Actual-pencil electromagnetic PIC with local Coulomb collisions

This source candidate composes rank-owned periodic electromagnetic PIC with
canonical local nonrelativistic Coulomb scattering. No tests were added or run;
runtime, statistics, multi-rank rollback/restart, compiler, format and cost/scaling
acceptance remain unverified. It is a bounded CAP-010 family, not completion of
general source/collision, schedule or backend composition.

Load HybridPlasmaPIC, MPI and PencilFFTs. Every rank calls
`distributed_collisional_empic(inner, species; dt, rng, coulomb_log, epsilon0,
weight_to_number, u_floor=1e-3, step_policy=:fixed)` on its actual
`distributed_empic` model. The returned
extension-owned `DistributedCollisionalEMPIC` supports collective
`init!(state,species)`, `step!(state,species,dt)`,
`electromagnetic_diagnostics(state,species)`, `save_mpi_checkpoint(dir,state)` and
`load_mpi_checkpoint!(state,dir)`. For the optional `collision_seed` and its
rank-independent collision draw keys, see the [global-cell stream](DISTRIBUTED_COLLISION_GLOBAL_STREAM.md).

The scope is fully periodic 3D CPU Float32/64 and all-mobile nonrelativistic
CIC or TSC. In the default fixed policy, every positive step uses exactly
`dt`. With `step_policy=:variable`, each positive resolved step can use an
interval up to `dt`. The constructor bound is strictly below the inner
spectral Maxwell CFL in both policies. Choose `shape=TSC()` on the inner
`distributed_empic` to use triangular-shaped cloud gather, charge deposition
and drift-midpoint current deposition. The default is `CIC()`.
Use zero background, `neutrality=:require`, explicit
`grid_dc=:project`, ordinary independent Vector particle leaves, finite signed q,
positive m and finite x/v/nonnegative weights. There is no |v|<c admission in this
nonrelativistic model. Ordered species owners and q/m are fixed; local counts and
component leaves can change under migration. Locally empty species are valid.
No fixed population, source injection, species schedule, relativity or device
collision substitution is supplied.

Both normalization keywords are required, finite positive and exactly equal after
canonical grid-precision conversion. With stored macro weights and force-compatible
E units, Maxwell's source coefficient is `weight_to_number/epsilon0`, and field
energy in stored particle units carries its inverse. Equality retains the existing
unit coefficients. Canonical collisions use the original resolved factors and
global cell widths; arbitrary PlasmaUnits collision normalization need not satisfy
this electromagnetic solver's admitted units. The scalar/symmetric matrix Coulomb
logs, u_floor, c/grid/source configuration, step policy and `dt` bound are
fixed. Nearest rounding and
gradual underflow are required without changing the caller's mode.

## Carried histories and collision ownership

Initialize with physical full-time velocities and seeded E/B. Canonical init
privately wraps/migrates, forms charge, corrects resolved longitudinal Gauss modes,
retains seeded transverse/null E and B, zeros J and copies the density endpoints.
It resets clock/phase and count bindings while preserving the live RNG stream.
Reinit permits new local counts but requires caller-supplied full-time fields and
velocities; it does not undo an old half phase or supply an injection current.

Every positive step first completes the canonical private EM prime/Boris/drift,
raw midpoint current, represented continuity correction and Maxwell candidate.
The first step primes B and velocity from full time using the current interval
`h`. After priming, the magnetic gather is centered using the previous interval
`h_prev/2`. The particle kick and the carried magnetic update span
`h_prev/2 + h/2`. The drift, matched midpoint-current construction,
continuity correction and electric update use `h`. Both CIC and TSC retain
their existing gather and deposition shapes through these stages.
E and positions reach the new integer time. B and velocities retain the
nominal offset `-h/2` from that boundary. Local Coulomb scatters these
carried-half velocities at the **new positions** over `h`. This declared field-then-collision
first-order Lie split is not synchronized full-time scattering or a symmetric
split, and supplies no general temporal-accuracy or exact discrete energy theorem.

Scattering changes no x, charge, mass, weight, provenance or field. The eleven
E/B/J/rho_n/rho_np1 arrays retain the completed EM candidate. J is the actual
preceding drift source, rather than a moment redeposited from scattered velocities.
The density endpoints and their represented continuity residual retain that source
history. No postcollision current correction, Gauss repair or second Maxwell solve
runs. The next field step consumes the scattered carried half directly.
Diagnostics report postcollision kinetic/momentum, actual carried E/B energy,
phase offsets and original/grid charge/volume/resolved residual ledgers, with split
and source-clock metadata. They neither synchronize velocities nor imply exact
energy, momentum, continuity or Gauss storage. Unequal macro-weights inherit
conservation in expectation; equal-weight pair conservation is limited by rounding.

Variable stepping sums accepted represented intervals exactly and rounds
the sum once for the field and public source clock at each completed
boundary. Each accepted call must advance that clock. Diagnostics include
the exact sum as `exact_source_time` and the latest interval as
`collision_last_duration`.

Bins cover each rank's actual owned logical cell ranges, independent of parent
array permutation. The canonical periodic collision floor and original global dx
control bins and physical rates. Both shapes migrate on the wrapped lower-cell
anchor, even when the centered TSC stencil reaches other ranks. Each positive step
checks every positive-weight particle's canonical collision cell on its current
rank and again after private migration. An ownership disagreement rejects
collectively before scattering or publication. Tiny grids and seams retain
their existing collision cells. Fields, populations and bins remain rank-owned.

Each rank supplies an explicit stock Xoshiro or MersenneTwister. Both live and
candidate streams are deeply owned; algorithms/runtime agree, states need not.
The caller chooses rank streams, with no implicit rank seed or independence claim.
Active scattering uses the private stream. All-zero logs skip collision and both
RNG copies/draws; the common-admitted field map is the ordinary EM map. True zero
dt validates without priming, draws or copies. Nonzero dt that converts to zero
rejects; every positive converted interval must equal the configured h.

The inner time/step Refs are the sole physical clock. Wrapper source_time/count
must equal those actual values, not count*h. Ready operations enforce current
published count/qm/owner bindings. The wrapper exclusively borrows inner/grid/
particles/communicator; bare-inner advance is detected by its source ledger,
while same-count/same-clock external edits cannot all be detected and are unsupported.
All ranks must call in the same order. Concurrent/rank-divergent use is excluded.

## Publication and complete restart

All ranks prepare collision/EM fields, complete particle replacements/count rows,
RNG and metadata before the final gate. Only prevalidated stock copies, ordinary
physical/cache/phase stores and typed source-ledger assignments then publish.
Recoverable local failures preserve physical particles/fields/clock/history/counts
and live RNG. Private FFT/candidate/midpoint/collision/RNG work may change and resets
before reuse. Busy flags release only when acquired by that call. Fatal resource
exhaustion, MPI loss, protected memory, custom setters and concurrent mutation are
outside the ordinary-store contract.

With a stock RNG, `pencil_collisional_empic_manifest.ser` uses payload schema 1 and requires fixed split,
new-position/carried-half and canonical-owned-cell policies. One checksummed
generation stores complete nested EM physical state (eleven fields, full ordered
particle leaves/provenance/qm and actual initialized/primed/last_dt/time/step), fixed
configuration/normalization/logs/source ledger and the **full per-rank live RNG**.
Fixed stepping with a global-cell stream uses payload schema 2. Variable
stepping uses schema 3 with stock RNGs and schema 4 with the global stream.
These schemas retain the exact elapsed sum and the last interval. Restore
checks the dyadic sum, interval cap, count bounds, public clock and preceding
boundary progress. The nested physical record binds the shape and
nonrelativistic mover using EM schema 1 for CIC or schema 3 for TSC.
It is not an independent EM checkpoint plus an RNG sidecar. Candidate RNG, derived
count caches, collision/midpoint/FFT work, plans and communicator are omitted.

Restore requires matching ranks, actual logical ranges/permutation/parent shapes,
precision, fixed q/m/c/configuration, RNG algorithm and Julia runtime/platform.
Counts may change, including empty local species. Old destination physical values,
particle q/m, count-cache entries, clock/phase and RNG values/metadata can be stale;
valid ordinary storage and immutable cached configuration remain required.
Incoming full fields/phase/current constraints, particles, original source/RNG/
metadata links and physical neutrality validate before detachment/publication.
Both stream objects receive saved full state; public owner/field/cache/Ref identities
persist, and particle leaves rebind as in migration. No current redeposit, field
projection, B recentering, priming, migration or Maxwell solve occurs on load.

Use shared filesystem, trusted Serialization and exclusive directory access.
Closed rank files precede atomic checksummed manifest publication. Earlier failures
preserve the prior manifest; superseded-cleanup failure can accompany a usable new
checkpoint. Both stream policies support an explicit `repartition=true`
restore; a stock RNG also needs `rng_redistribution=:sha256_destination_rank_reseed_v1`
([rank-stream policy](DISTRIBUTED_COLLISION_GLOBAL_STREAM.md#stock-rank-streams-on-a-changed-layout)).
Both restores require
the saved shape and complete canonical collision cells on the restored owners. Crash durability,
serial-layout bit identity and cross-runtime continuation remain outside this
scope. Variable-interval field/current references, rollback and both restart
layouts still require MPI execution. [Global-cell restore](DISTRIBUTED_COLLISION_GLOBAL_STREAM.md#restore-onto-a-different-pencil-layout)

Shared collision/RNG/
generation owners also serve the [collisional ES family](DISTRIBUTED_COLLISIONAL_ELECTROSTATIC.md);
see the [EM model](DISTRIBUTED_EMPIC_IMPLEMENTATION.md) and
[EM checkpoint](DISTRIBUTED_EMPIC_CHECKPOINT.md) for its underlying map and limits.
