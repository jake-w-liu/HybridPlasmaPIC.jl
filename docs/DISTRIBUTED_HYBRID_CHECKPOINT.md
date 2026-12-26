# Actual-pencil hybrid checkpoint

`DistributedHybrid` (see the [model guide](DISTRIBUTED_HYBRID_IMPLEMENTATION.md))
saves and restores its full carried state with

```julia
save_mpi_checkpoint(dir, model)
load_mpi_checkpoint!(model, dir)                       # same layout (default)
load_mpi_checkpoint!(model, dir; repartition = true)   # different layout
```

Every rank calls the same operation, in the same collective order, on one
shared directory. The caller owns the communicator, FFT plans and filesystem.
Code: `ext/pencil_hybrid_checkpoint.jl`, with publication, checksum and cover
helpers in `ext/pencil_checkpoint.jl`.

## Schemas

The manifest is `pencil_hybrid_manifest.ser`. Its `schema` and `model` tag
identify the configuration:

| Schema | Model tag | Configuration |
|---|---|---|
| 1 | `:distributed_isothermal_hybrid` | isothermal electrons |
| 2 | `:distributed_evolving_pressure_hybrid` | evolving scalar pressure; binds the adiabatic index and thermal history |
| 3 | `:distributed_conducting_pressure_hybrid` | `ConductingElectrons` with `η = 0`; binds conductivity and conduction history |
| 4 | `:distributed_transport_pressure_hybrid` | `TransportElectrons`, or conducting with `η > 0`; stores `E_force` and the Joule/induction ledger |
| 5 | `:distributed_antenna_hybrid` | any CIC closure plus a [prescribed antenna](DISTRIBUTED_HYBRID_ANTENNA.md); stores the cached curl |
| 6 | closure or antenna tag | `TSC()` with any closure and optional prescribed antenna |
| 7 | `:distributed_gyrotropic_hybrid` | `EvolvingCGLElectrons`; stores both pressures, `pforce` and the work receipts |
| 8 | `:distributed_finite_reservoir_antenna_hybrid` | finite-reservoir antenna (or zero power), either shape |
| 9 | `:distributed_powered_reservoir_antenna_hybrid` | reservoir with constant positive power |
| 10 | `:distributed_collisional_hybrid` | [collisional wrapper](DISTRIBUTED_COLLISIONAL_HYBRID.md#restart) around any of the above |
| 11 | `:distributed_scheduled_reservoir_antenna_hybrid` | reservoir with piecewise-linear power |

- Antenna, TSC, PCS, reservoir, diagonal-conduction and collisional records also
  store the underlying closure schema (1–4 or 7) as `base_schema`.
- Diagonal conduction (`electron_conductivity_axes`) adds 11 to the schema it
  would otherwise have (14–17, 19, 20, 22) and binds the three conductivity
  factors and spectral gain.
- Full fixed tensor conduction (`electron_conductivity_tensor`) adds 22 and
  binds the represented tensor and the pure/mixed Fourier convention.
- Stage-dependent `FieldAlignedConductingElectrons` adds 33, binds both
  conductivities and the paired odd/Nyquist policy, and reconstructs derived
  scratch on the destination layout.
- `FieldAlignedFluxLimitedConductingElectrons` adds 88 before any PCS offset.
  It binds the constant conductivities, electron mass, cap factor, normalized
  thermal symbol policy and exact conductive entropy history. Restore checks
  the global pressure domain and ledger identities. The thermal scratch is
  allocated on the destination layout.
- PCS adds 44 to the matching CIC schema after the conduction offset. The
  collisional wrapper records that identity as `composed_schema`.
- Schema 10 binds the collision seed, interval, epoch and accepted count. Fixed
  SHA compositions except CIC/TSC isothermal without an antenna also record
  `collision_schema = 2`, `composed_model`, `composed_schema` and
  `composed_integrator_policy`. Variable intervals use `collision_schema = 3`
  with the native identity, the interval cap, and the latest opening clock.
  Philox uses `collision_schema = 4` (fixed) or `5` (variable), with the same
  phase layout and its own bound stream policy. Synchronized two-sided
  scattering adds four to each sub-schema (6–9) and stores both stream
  domains and the latest and cumulative kinetic work in both frames.
- Electrostatic, electromagnetic and serial hybrid checkpoints are rejected.

## Saved state

Each rank file stores, for the cells of its rank:

- 18 field arrays: B, E, ion velocity `ui`, current `J` and `gradp` (three
  components each), density `n`, reciprocal density `ninv` and electron
  pressure `pe`;
- `E_force` (schema 4), or `cgl_dp` (parallel pressure; `pe` is then
  perpendicular) and `pforce` (schema 7);
- antenna curl and, for reservoirs, the pre-source magnetic triple;
- every local x/v/weight/ID/tag/q/m particle record;
- `initialized`, `primed`, `last_dt`, `time`, `step` and any thermal, antenna
  or collision history.

Positions and fields are at the integer boundary; advanced velocities keep
their `-last_dt/2` offset. Carried E and the endpoint predictor moments are
restored verbatim, never rebuilt from particles. The first advance from zero
must give `time == last_dt`, independent of magnetic subcycling. Later clocks
must allow the last addition and enough elapsed time for resolved earlier
steps. These checks apply to live calls and saved states. They cannot
reconstruct the earlier variable intervals. The checkpoint omits count
caches, RK stages, scratch, candidate fields, layout lookups, FFT plans,
the communicator and any RNG state.

## Save and restore contract

- Save requires an initialized model with finite fields and density at least
  `nfloor`. It adds no neutrality, Poisson, projection or div B condition.
- Restore requires matching precision, shape, physics (including Te, `nfloor`,
  η, conductivity, adiabatic index), grid, ordered species and q/m. The default
  mode also requires the same rank count and owned ranges. Local particle
  counts may change, including to zero.
- Restore checks checksums, strict keys and types, phase, finite fields,
  `n >= nfloor`, positive-ion particles, lower-cell ownership, and the thermal,
  Joule, gyrotropic or antenna ledgers before anything is published. A failed
  restore leaves the model unchanged on every rank.
- No deposit, curl, Ohm solve, predictor, recentering, priming or migration
  runs on restore.
- Each save writes a new generation directory; rank files are hashed before the
  manifest is atomically replaced, so a failed save keeps the previous
  checkpoint. An existing manifest with a different configuration is rejected.
- Files use trusted Julia `Serialization`; checksums detect corruption, not
  malicious payloads. MPI loss, fatal resource errors, concurrent use and crash
  durability are outside the contract.

## Restore on a different layout

The bare model also supports [live repartition](DISTRIBUTED_HYBRID_IMPLEMENTATION.md#live-repartition)
on identical or congruent communicators.

Build the destination grid, FFT plans and hybrid model (same closure and
shape) on the new communicator; species slots may start empty. Then call
`load_mpi_checkpoint!(model, dir; repartition = true)` on every rank.

Saved rank boxes must form an exact Cartesian cover. Each destination reads
the overlapping rank files, copies its field overlap and keeps the particles
whose lower-cell anchor it now owns, in saved rank order. IDs are not renumbered. The restored state is bitwise
identical; later steps use the new FFT layout and differ by roundoff. A file of
size `B` read by `m` destinations costs about `2mB` filesystem bytes; only
metadata, status and (for evolving pressure) one exact energy partial per rank
cross MPI. Save to a new directory on the new layout.

## Tests

In `test/mpi/pencil_hybrid.jl`, another process grid continues the run of every
closure from its files and from the live model. `test/mpi/pencil_hybrid_state.jl`
restarts a run with limited heat and a driven antenna bit for bit, and changes
single entries of its files. `test/mpi/pencil_collisional_hybrid.jl` covers the
collisional wrapper, and `test/mpi/pencil_checkpoint.jl` damaged files and
interrupted saves.
