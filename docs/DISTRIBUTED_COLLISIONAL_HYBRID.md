# Distributed collisional hybrid

`distributed_collisional_hybrid` composes the native periodic 3D pencil hybrid
mover with [cell-local ion–ion Coulomb scattering](LOCAL_COULOMB.md). Supply an
ideal isothermal `DistributedHybrid` built with CIC or TSC and no antenna. Species
are ordinary vectors of nonrelativistic, mobile, positive-ion particle sets
at the shared grid precision, Float32 or Float64. The source uses a fixed
positive resolved interval, with equal resolved `epsilon0` and
`weight_to_number` in the normalized hybrid equations. `coulomb_log` can be
a scalar or a symmetric species matrix.

```julia
H = distributed_hybrid(grid, species, HybridModel(IsothermalElectrons(Te)); shape=CIC())
# Seed H.fields.B collectively before initialization.
C = distributed_collisional_hybrid(
    H, species;
    dt=h, collision_seed=0x71, coulomb_log=Λ,
    epsilon0=1, weight_to_number=1,
)
init!(C, species)
step!(C, species, h; NB=2)
report = hybrid_diagnostics(C, species)
```

Construct the wrapper before advancing the inner stepper. During its use,
call initialization, advancement, diagnostics and persistence on the wrapper.
Its ordered population owners, ion charges and masses, shape, geometry and
source policy are fixed. A zero-duration step validates ownership and has no
clock or stream effect. With zero Coulomb logs, a nonzero step follows the
unmodified native hybrid arithmetic and still advances the source clock.

## Coupling and phase

The native Boris kick, midpoint ion deposit and `NB` magnetic RK4 subcycles
operate on the opening carried fields and produce the integer endpoint.
The candidate particles migrate to the physical owners of their endpoint
cells. The existing Coulomb kernel scatters their carried-half velocities
for the full accepted interval. Integer endpoint moments, Ohm's law and
the forward velocity predictor use the scattered candidate. The predictor
builds the carried electric force for the next kick. Published particle
positions and magnetic and moment fields are at the integer time. Stored
velocities retain the nominal `-h/2` offset. The collision calculation
leaves positions, marker inventory and the preceding magnetic subcycles
as produced by the field step.

This is a first-order Lie composition. The physical collision operator
acts within cells and the hybrid field evolution uses the original
time staggering. The composition gives no exact discrete energy law.
`hybrid_diagnostics` reports the same energy, charge and phase quantities
as the bare hybrid, together with accepted source time and count, seed
and reset epoch.

Positive-weight marker IDs must be distinct within each species and
physical collision cell when that cell is binned for scattering. The
[global stream](DISTRIBUTED_COLLISION_GLOBAL_STREAM.md) orders by ID and
addresses each draw by seed, hybrid family, initialization epoch,
accepted source count, global cell and species channel. An explicit
reinitialization increments the epoch after the first initialization.
A collision, migration, predictor or publication-preparation failure
leaves the previously published state and stream address available for
retry. MPI faults that prevent collective completion are subject to the
MPI execution environment.

## Restart

Use `save_mpi_checkpoint(dir, C)` and
`load_mpi_checkpoint!(C, dir; repartition=false)` on every rank. Schema 10
adds the source policy and seed, completed phase, source time and count,
and epoch to the native checksummed hybrid generation. It stores the full
carried state. Load validates the fixed-interval clock and publishes that
state directly. With `repartition=true`, use the same physical grid and
source configuration on the new layout. Field and marker records route
onto the new physical pencils before publication. The seed, epoch and
next source count retain the same cell stream for matching represented
input. Both shapes use the periodic lower-cell ownership for collision draws.
The checkpoint binds the field stencil selected at construction.
Floating-point FFT results may depend on the pencil layout. After
repartition, save the new layout into a separate checkpoint directory.

Hosted MPI acceptance is pending. It covers zero-log parity with the
bare hybrid for both shapes, wrapped TSC support with a migrating
collision cell, active same-layout restart, same represented input and
global-cell draws across layouts, a load onto changed rank counts,
cell-collision rollback and retry, and controlled momentum, energy and
relaxation measurements. Local stock RNGs, evolving or resistive electron
closures, adaptive cadence, devices and higher-order source composition
remain outside this implementation.
