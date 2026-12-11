# Distributed collisional hybrid

`distributed_collisional_hybrid` adds cell-local ion–ion
[Coulomb scattering](LOCAL_COULOMB.md) to the native periodic 3D pencil
hybrid. The inner `DistributedHybrid` may use CIC or TSC and any configuration
the [native hybrid](DISTRIBUTED_HYBRID_IMPLEMENTATION.md) admits: isothermal,
evolving adiabatic, transport, scalar or diagonal conducting and gyrotropic
electrons, constant resistivity, and every
[antenna](DISTRIBUTED_HYBRID_ANTENNA.md) variant (prescribed, finite
reservoir, constant power and scheduled power).

```julia
H = distributed_hybrid(grid, species, HybridModel(EvolvingElectrons{Float64}(5 / 3)))
# Seed H.fields.B and the stored H.fields.pe collectively before initialization.
C = distributed_collisional_hybrid(H, species;
    dt = h, collision_seed = 0x71, coulomb_log = Λ,
    epsilon0 = 1, weight_to_number = 1)   # u_floor = 1e-3 by default
init!(C, species)
step!(C, species, h; NB = 2)
report = hybrid_diagnostics(C, species)
```

Requirements:

- `collision_seed` is required (an integer in the UInt64 range); the hybrid
  has no stock-RNG option. Draws use the
  [global-cell stream](DISTRIBUTED_COLLISION_GLOBAL_STREAM.md) with family
  word 3.
- Set `collision_stream=:philox4x32_10_cell_channel_counter_v1` for the
  host adapter of the Philox generator. Its address admits up to `2^32-1`
  global cells and accepted steps per epoch and 65535 species. The default
  stream is SHA-256. [Philox counter](DEVICE_COUNTER_STREAM.md)
- With `step_policy=:fixed`, every positive step uses exactly `dt`. Set
  `step_policy=:variable` to accept resolved positive intervals up to `dt`.
  A zero step validates ownership and leaves the clock and stream unchanged.
- `epsilon0` and `weight_to_number` must be positive and equal after
  conversion. `coulomb_log` is a scalar or a symmetric species matrix.
- Construct the wrapper before the inner model steps, then call `init!`,
  `step!`, diagnostics and checkpoints only on the wrapper. Species owners,
  ion charges and masses, shape, geometry and the source policy are fixed.
- Positive-weight marker IDs must be distinct within each species and
  collision cell.

With all Coulomb logs zero, a step follows the bare native hybrid arithmetic
and still advances the source clock.

## Coupling and phase

1. The native Boris kick and midpoint ion deposit run.
2. After the resistive and conduction subcycle bounds are checked, `NB` RK4
   subcycles advance B and any stored electron pressure and accumulate the
   thermal work. The antenna source then acts on B.
3. Particles migrate to the owners of their endpoint cells, and Coulomb
   scattering acts over the full interval on their carried half-step
   velocities.
4. Integer endpoint moments, Ohm's law (current, gyrotropic pressure force
   and, for transport or resistive closures, the separate ion force `E_force`)
   and the forward velocity predictor are rebuilt from the scattered ions.

For a step of length `h`, the Boris kick uses half the preceding interval
plus `h/2` after priming. Coulomb scattering uses `h` and the carried velocity
keeps the nominal `-h/2` offset. Published positions, B and moments sit at the
integer time. Scattering does not change positions, markers, B,
electron pressure or antenna state. The `electron_thermal` ledger and the
antenna work and reservoir records are formed before scattering, so they
exclude the ion-only collision substep.

This is a first-order Lie composition with no exact discrete energy law.
`hybrid_diagnostics` reports the bare-hybrid quantities plus `split_policy`,
`source_time`, `source_count` and `collision_stream` (policy, seed, epoch).
The variable policy also reports `collision_time_before` and
`collision_last_duration`. The source and field share the sequentially rounded
native clock, including for pulsed or powered antenna runs.
Re-initializing an initialized wrapper increments the epoch. A failure in
collision, migration, predictor or publication preparation leaves the
published state and stream address unchanged for retry.

## Restart

Call `save_mpi_checkpoint(dir, C)` and
`load_mpi_checkpoint!(C, dir; repartition = false)` on every rank. The
collisional record is hybrid checkpoint schema 10 (see
[hybrid checkpoints](DISTRIBUTED_HYBRID_CHECKPOINT.md)). It adds the source
policy, seed, phase, source time and count, and epoch to the native
checksummed generation, which already stores the carried pressure history,
separate ion force, gyrotropic pressures and antenna history.

`base_schema` records the inner closure: 1 isothermal, 2 evolving,
3 conducting without a separate ion force, 4 transport or resistive
conducting, 7 gyrotropic. The ideal isothermal model without an antenna
keeps the original fixed-step schema-10 record. Other fixed compositions add
`collision_schema = 2` and the native identity as `composed_model`,
`composed_schema` and `composed_integrator_policy`.

The variable policy uses `collision_schema = 3`, binds `dt` as the interval
cap, and saves the latest opening time alongside the carried interval.
Philox uses `collision_schema = 4` with fixed intervals and `5` with variable
intervals. Restore binds the selected stream algorithm as well as its seed.
Restore verifies the represented opening-to-closing advance and checks the
opening against the antenna history when one is present. It then publishes
the saved state directly.
With `repartition = true`, build the destination with the same physical grid
and source configuration; fields and markers are routed onto the new pencils
before publication, and the seed, epoch and next source count keep the same
cell stream. FFT results may still depend on the layout. Save a repartitioned
run into a new checkpoint directory.

## Tests

`test/test_distributed_collisional_hybrid.jl`, run by
`test/test_distributed_models_extended.jl` at 2 MPI ranks, checks the
schema-10 identity for the isothermal record; for the evolving closure, its
composed identity, one collisional step and a same-layout restore; and for the
resistive transport closure, zero-log bitwise parity with the bare hybrid, an
active step whose positions, B, pressure and thermal ledger match the bare
step bitwise while per-cell ion momentum and energy are conserved, same-layout
restart continuation, and duplicate-ID rollback and retry.

The variable policy still needs focused mixed-interval MPI execution, including
zero-step and over-cap calls, pulse and reservoir composition, and continuation
on matching and changed layouts.
