# Distributed collisional hybrid

`distributed_collisional_hybrid` composes the native periodic 3D pencil hybrid
mover with [cell-local ion–ion Coulomb scattering](LOCAL_COULOMB.md). Supply a
`DistributedHybrid` built with CIC or TSC. Any configuration the
[native hybrid](DISTRIBUTED_HYBRID_IMPLEMENTATION.md) admits composes:
isothermal, evolving adiabatic, Ohmic transport, scalar or diagonal conducting
and evolving gyrotropic electrons, constant resistivity on the transport and
conducting closures, and every [antenna](DISTRIBUTED_HYBRID_ANTENNA.md) variant
(prescribed, finite reservoir, constant power and scheduled power). Species
are ordinary vectors of nonrelativistic, mobile, positive-ion particle sets
at the shared grid precision, Float32 or Float64. The source uses a fixed
positive resolved interval, with equal resolved `epsilon0` and
`weight_to_number` in the normalized hybrid equations. `coulomb_log` can be
a scalar or a symmetric species matrix.

```julia
H = distributed_hybrid(grid, species, HybridModel(EvolvingElectrons{Float64}(5 / 3)))
# Seed H.fields.B and the stored H.fields.pe collectively before initialization.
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

The native Boris kick and midpoint ion deposit run first. After the strict
resistive and conduction subcycle bounds are checked, `NB` RK4 subcycles
advance the magnetic field and any stored electron pressure from the opening
carried fields and accumulate the thermal work quadrature. The antenna source
then acts on the magnetic field. The candidate particles migrate to the
physical owners of their endpoint cells. The existing Coulomb kernel scatters
their carried-half velocities for the full accepted interval. Integer endpoint
moments, Ohm's law and the forward velocity predictor use the scattered
candidate. Ohm's law recomputes the current, the gyrotropic pressure force
and, for transport or resistive closures, the separately carried ideal ion
force `E_force`. The predictor builds the carried electric force for the next
kick. Published particle positions and magnetic and moment fields are at the
integer time. Stored velocities retain the nominal `-h/2` offset.

The collision calculation leaves positions, marker inventory, the magnetic
field, the stored electron pressure and the antenna state as produced by the
field step. The `electron_thermal` ledger (compression, Joule and conduction
work) and the antenna work and reservoir receipts are formed from those
pre-collision fields, so they exclude the ion-only collision substep.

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
carried state, including the pressure history, separate ion force,
gyrotropic pressures and antenna history through the native checkpoint
fields and checks. `base_schema` records the inner closure schema:
1 isothermal, 2 evolving, 3 conducting without a separate ion force,
4 transport or resistive conducting, and 7 gyrotropic. The ideal isothermal
model without an antenna keeps the original schema-10 record. Every other
composition adds `collision_schema = 2` and the replaced native identity as
`composed_model`, `composed_schema` and `composed_integrator_policy`.

Load validates the fixed-interval clock and publishes that
state directly. With `repartition=true`, use the same physical grid and
source configuration on the new layout. Field and marker records route
onto the new physical pencils before publication. The seed, epoch and
next source count retain the same cell stream for matching represented
input. Both shapes use the periodic lower-cell ownership for collision draws.
The checkpoint binds the field stencil selected at construction.
Floating-point FFT results may depend on the pencil layout. After
repartition, save the new layout into a separate checkpoint directory.

`test/test_distributed_collisional_hybrid.jl` checks evolving and
resistive transport compositions at 2, 4 and 8 ranks: zero-log bitwise
parity with the bare hybrid, an active step whose positions, magnetic field,
pressure and thermal ledger match the bare step bitwise while per-cell ion
momentum and energy are conserved, same-layout restart continuation, and
duplicate-ID rollback and retry. Hosted acceptance is pending. Local stock
RNGs, adaptive cadence, devices and higher-order source composition remain
outside this implementation.
