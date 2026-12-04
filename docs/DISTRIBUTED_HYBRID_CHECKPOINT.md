# Actual-pencil hybrid checkpoint

Matching-layout persistence is the default for `DistributedHybrid`. The opt-in changed-layout path below restores the same
carried boundary on another process grid.

Every rank calls `save_mpi_checkpoint(dir, model)` on the same shared directory,
or `load_mpi_checkpoint!(model, dir)` into a matching configured model. Calls must
follow the same collective order and exclude concurrent grid/model/directory use.
The caller owns the communicator, FFT plan and filesystem lifetime. Serialization
inputs must be trusted; this format is not an untrusted-data decoder.

`pencil_hybrid_manifest.ser` is a checksummed manifest with explicit model,
integrator, moment, represented derivative, source-risk, layout and field-phase
policies. Isothermal CIC uses schema 1 with `:distributed_isothermal_hybrid`
model identity. The loader rejects electrostatic, electromagnetic and serial
hybrid checkpoints.
Physics and configuration retain their exact stored scalar types/values, including
isothermal Te, original and converted nfloor, original η/ηH/de2, q/m,
global n/L/dx, rank count and logical ownership ranges. Evolving pressure
uses schema 2 with `:distributed_evolving_pressure_hybrid`, the fixed
adiabatic index and exact completed thermal history. Every rank's history
must match the manifest. Conducting pressure uses schema 3 with
`:distributed_conducting_pressure_hybrid`, its fixed conductivity (including
zero), the exact-quotient/full-Nyquist/global-mean policy, and the complete
thermal history. Its extra history terms cover projected conduction work,
the signed removed mean contribution and pressure-rate rounding. Schemas 1
and 2 retain their existing fields and policy tags. Schema 3 describes
conduction with `η=0`. Schema 4 uses `:distributed_transport_pressure_hybrid`
for `TransportElectrons` or a conducting closure with positive η. It records
the grid-precision resistivity, the split force policy, and the work ledger's
Joule heating, magnetic Joule work and induction defect.
CIC schema 7 uses `:distributed_gyrotropic_hybrid` and retains the exact
magnetic floor, both gyrotropic pressures, three carried pressure-force
components and the exact strain, stress, force, pressure-rate and RK work receipts.

CIC schema 5 adds the [prescribed magnetic antenna](DISTRIBUTED_HYBRID_ANTENNA.md)
to any of those base closures. It records the global mode and envelope, the
source interval and exact work, and three owned curl components in each rank
file. The same intersection reader transfers the stored curl on a changed
layout. The restored magnetic endpoint energy must match the source history
after an advanced step. Without an antenna, CIC uses base schemas 1–4 and 7.

Schema 6 binds `TSC()`, the canonical periodic tensor stencil and its routed
moment policy. It retains the base closure schema, thermal work history
when present, any antenna source configuration and its cached curl. Both restore
modes require the configured destination shape to match the saved shape.
Particle ownership and rank-shard indexing still follow the wrapped lower-cell
node.

Opt-in finite-reservoir antenna configurations use schema 8 with either shape.
The fixed configuration binds initial reservoir energy, polarity and the
reciprocal midpoint policy. The manifest and rank records carry the same
global phase, exact work and midpoint receipt. Each rank also stores the
three owned pre-source magnetic components. Both restore modes replay the
last source map from the saved original fields and curl. Global exact scalar
sums verify its polarity and represented energy guard, and each rank checks
its carried magnetic values before publication.
Positive constant power uses schema 9 and exact piecewise-linear power
uses schema 11. Both layouts derive the integrated supply from the saved
accepted source clock and replay the midpoint with the resulting available
energy. Scalar zero uses schema 8.

The [collisional wrapper](DISTRIBUTED_COLLISIONAL_HYBRID.md#restart)
uses schema 10 with `base_schema` set to the closure schema. The manifest
and each rank record bind the fixed source interval, seed, initialization
epoch and accepted source count. Compositions other than the ideal
isothermal model without an antenna add `collision_schema = 2` and the
replaced `composed_model`, `composed_schema` and
`composed_integrator_policy`.
The stored source clock must agree with the completed field clock and
the replayed sequence of represented fixed intervals.

Each rank stores the eighteen common physical scalar arrays:

- B and E, three components each;
- density n and reciprocal density ninv;
- ion velocity ui, current J and pressure gradient gradp, three components each;
- electron pressure pe.

The split-force closure policy also stores the three carried `E_force`
components used by the ion mover. The saved full `E` follows the canonical
scalar `E_force+ηJ` completion on each row. Save and restore verify those stored values and
retain both fields. Every rank's signed Joule and thermal receipts agree with
the manifest and pass the exact work and pressure-energy checks. For evolving
gyrotropic pressure, `pe` is perpendicular pressure and `cgl_dp` is parallel
pressure. Save and both restore modes check positive pressures, the magnetic
floor, finite carried `pforce` and the global pressure-energy ledger.

Complete ordered local particle x/v/weight/id/tag/q/m leaves and
`initialized`, `primed`, `last_dt`, `time`, `step` accompany those fields. Positions
and fields are at the nominal integer boundary, while advanced particle velocities
retain the saved `-last_dt/2` offset. Exposed endpoint-predictor moments and carried
E are saved directly. Restore does not derive them from stored half-time velocities.
At initialized step0, supplied velocities and phase remain full time. Time is not
reconstructed as step*dt, and magnetic RK subcycle NB is not persistent history.

Save requires initialized ready state, actual owner/count/qm bindings, valid
phase, finite fields and density at least nfloor. No density clipping, neutrality
condition, Poisson solve, field projection or exact-divB condition is introduced.
The physical hybrid charge/volume/divB diagnostics remain separate from checkpoint
integrity; the manifest does not imply exact Gauss, continuity or energy conservation.

The format omits derived count caches, floor-count scratch, RK stages,
conduction and gyrotropic scratch, candidate fields, particle/midpoint/predictor/gather
buffers, layout lookup, FFT plans and
communicator. It owns no RNG or stochastic continuation state. The saved particle
leaves determine local counts when restoring; a species can become empty locally
and counts can differ from destination counts. The nonempty ordered species-slot
list and exact cached q/m still match the destination.

Restore requires matching precision, shape, immutable physics and grid
configuration.
The default also requires matching rank count, owned logical ranges, parent
dimensions and pencil permutation. Destination
physical values, particle q/m, clock/phase, local counts and count-cache entries may
be stale. Valid ordinary storage, cache lengths, field/particle/metadata/FFT
independence and cached configuration remain required. Current ready-state/count
admission is not called to validate incoming replacements.

Before publication every rank checks manifest/rank checksums, strict keys and
types, fixed policies, full incoming phase, independent finite field
storage, density bounds, complete positive-ion particles and actual lower-cell
ownership.
The checksummed file decodes into private rank data. Incoming fields cannot alias
particles, other fields, or destination physical/private/metadata/particle/FFT
storage. All alias checks precede the complete same-type particle replacement
copies. The source field arrays are used directly during the final copy into
existing public storage. Same-type replacement leaves, q/m/count rows and all
source/destination references prepare before the final all-rank gate.
Ordinary leaf/scalar/field/cache/Ref stores then publish the boundary. Model
owners, public field arrays, cache Vectors and clock/phase Ref identities persist;
particle component arrays can rebind as in normal migration.

No deposit, curl, Ohm, predictor, recentering, priming, migration, Poisson or field
repair runs on restore. Old state is preserved on recoverable preparation failure;
private scratch may change during later normal operations and is not a snapshot.
The supplied file values define the carried boundary rather than a reconstructed
minimum field state.

Each save uses a unique owned generation directory. Closed rank files are hashed
before an atomic checksummed manifest publishes that generation. Existing matching
configuration and old rank checksums validate before replacement. Earlier failures
preserve the prior manifest and clean only canonical owned generation entries;
superseded-cleanup failure reports that the new checkpoint is already usable.
Symlink/path rules and error composition reuse the seven shared pencil checkpoint
mechanics. MPI loss, fatal resource exhaustion, protected memory, concurrent
mutation/use and crash durability are outside this ordinary-store contract.

See the [model implementation guide](DISTRIBUTED_HYBRID_IMPLEMENTATION.md) for the
physical map, original-product Faraday admission boundary and excluded physics.


The native diagonal heat configuration adds 11 to its corresponding
scalar layout schema and also binds the three exact represented
conductivity factors and the spectral gain. Restore compares the
original pressure and source policy and reconstructs local multiplier
storage on the destination layout.
[Directional heat](DISTRIBUTED_HYBRID_IMPLEMENTATION.md#constant-directional-conduction).

## Restore with a different physical pencil layout

Create the destination FFT plans on the new communicator. Construct the
destination hybrid with the saved closure and shape. All destination ranks call
`load_mpi_checkpoint!(model, directory; repartition=true)`. The destination
can start with empty slots for the same ordered species. Grid, precision,
physics and stored species factors must match. The rank count, ownership and
parent order may differ. Save to a new
directory on the new layout.

The old rank ranges in the verified manifest must form an exact Cartesian
cover. Each destination reads the old rank files intersecting its new box,
checks each raw payload against its original rank and typed phase, and copies
its owned field intersections using the saved memory permutation. It
keeps complete original particle records on their unique destination lower-cell
anchor owners. Source-rank and within-source order are retained within each local
species. Global multiplicity is preserved, and existing IDs are not renumbered.

The reassembled fields and particle ownership pass the canonical finite,
positive-ion and strict `n >= nfloor` rules. The carried endpoint predictor
moments, pressure, current, reciprocal density and electric field restore along
with B, including their exact stored bits, without rebuilding them from the
particles. Positive-ion quasineutral hybrid uses its existing density and
configuration gates. The changed layout adds no Poisson neutrality policy.
Local counts and q/m update before the same trusted boundary resumes with the
saved half-time velocities, `last_dt` and clock. Later steps use the new FFT
layout and are compared numerically.

Each destination processes one old rank payload at a time alongside its own
prepared fields and particles. A saved file of size `B` read by `m` destinations
costs about `2mB` filesystem bytes for checksum and decoding. Metadata and
validation status cross MPI. Evolving pressure closures also sum one exact
internal-energy partial per rank to check the carried thermal ledger. The restore avoids
assembling a global field or particle collection. Full restore time, peak memory and multi-node filesystem
behavior remain unmeasured. This path is for deterministic hybrid.
Stochastic rank-stream repartition and backend conversion are separate work.

The actual-rank test saves on half of the destination ranks, changes one file's
parent memory order, verifies strict density rejection with rollback, then
checks bitwise restored fields and particles plus variable-duration continuation.
The existing control covers isothermal hybrid. Evolving and conducting pressure
still require actual-rank stage, restart, repartition and resource qualification.
The conducting controls must also exercise policy and conductivity mismatches,
thermal receipt rejection, and continuation just below the actual subcycle bound.
Schema 4 also needs actual-rank controls for resistivity and force-policy
mismatches, invalid carried force or Joule receipts, and matching and
repartitioned transport continuation. TSC still requires actual-rank science
and restart qualification, including remote stencil taps, tiny periodic axes,
cross-shape rejection, and the active antenna and Ohmic combinations.
Schema 7 also needs actual-rank controls for gyrotropic floor and receipt
rejection, stored pressure-force bits, and matching and repartitioned
continuation with both pressures and an active antenna.
