# Periodic electrostatic species collections

`ElectrostaticPIC` accepts an ordered collection of particle populations, each
with its own signed charge, positive mass and weights, sharing one periodic
spectral Poisson field. It runs on CPU in Float32/Float64, in 1–3D, with matched
deposition and gather. Related guides: [local Coulomb collisions](COLLISIONAL_ELECTROSTATIC.md),
the [distributed pencil solver](DISTRIBUTED_ELECTROSTATIC_IMPLEMENTATION.md) and
[its collisions](DISTRIBUTED_COLLISIONAL_ELECTROSTATIC.md), and
[EM species](EMPIC_SPECIES_IMPLEMENTATION.md).

## API

Choose `NGP()`, `CIC()` (default), `TSC()` or `PCS()` for `shape`. They touch
one, two, three or four nodes per axis. Repeated terms wrap to the same
node on short axes. The scalar `Electrostatic1D` and integer-count
`ElectrostaticPIC` constructors accept the same keyword.

```julia
es = ElectrostaticPIC(g, species; background_charge=0,
                      neutrality=:require, charge_rtol=64eps(T), shape=CIC(),
                      particle_coordinates=nothing)
init_espic!(es, species)
step_espic!(es, species, dt)
poisson_E!(es)                         # refresh the field, keep the phase
d = electrostatic_diagnostics(es, species)
```

- `background_charge` is a fixed uniform charge density (`ε0 = 1`).
- `neutrality=:require` rejects a total physical charge larger than
  `charge_rtol` times the sum of absolute particle and background charges.
  The check uses the exact represented weights, charges and box lengths.
- `neutrality=:neutralize` adds a uniform compensating charge, reported as
  `neutralizing_charge` in the diagnostics. Neither policy changes weights.
- `es.ne` stores the electron-equivalent density `-sum(q_s n_s)`, so
  `n0 - ne` is the Poisson source. The spectral zero mode is set to zero, which
  removes the small grid residual left by deposition rounding.
- The integer-count electron constructor keeps its uniform neutralizing
  background and scalar behaviour.

## Phase and population rules

All populations see the same field gathered at the old positions and share one
velocity half-level. `dt` may change between steps; there is no subcycling or
per-species timestep. A zero step is a no-op.

`init_espic!` binds the ordered populations and resets the phase without
converting velocities, so supply full-time velocities. Replacing or reordering
populations requires `init_espic!` again, and replacements must fit the
constructor's collection element type (build a new state to change storage
types). Added particles must come with velocities at the current half level.
After changing positions, weights or charges by hand, call `poisson_E!`.

## Small drifts on Float32 grids

A displacement smaller than half a spacing between successive Float32
positions can disappear on every step. For a CPU species collection, pass
`particle_coordinates=:compensated` to carry the rounding remainder of
each accepted drift into the next. Each component uses a Float64 product
of the stored Float32 velocity and interval. Long flights reduce the product
modulo the box length before adding the starting position. A marker just
below the upper boundary may round to zero with a negative remainder.
Deposition and gather both use the public Float32 positions.

The default keeps the original arithmetic. Compensation requires nearest
rounding and gradual underflow. It applies only to the standalone Float32
collection. Scalar and collisional solvers keep their existing drift. The
same unwrapped position and velocity range checks apply.

`init_espic!` clears the remainders. A zero step and a failed step preserve
them. On field refresh, a slot retains its remainder when the marker ID and
all coordinates match. Added slots and changed rows start at zero. Keep
markers in their slots when IDs and positions can coincide. Reinitialize
with full-time velocities to replace an indistinguishable marker.
The [D1–3 comparison](../benchmark/measurements/cuda_cic_crossings_2026_12_28/sheets/cpu/README.md)
reports the accuracy, added storage, step times and file compatibility.

## Storage and failure behaviour

Particle arrays must be ordinary writable, injective CPU strided storage with
independent populations. `Base.Experimental.Const` and `AtomicMemory` storage,
including through views, reshapes or reinterprets, is rejected. Invalid input
leaves fields, particles and phase unchanged, and steps are staged so an
arithmetic failure does not partially publish particles. Deposited charge and
fields must fit `T`. Charge and mass are used as given even when `q/m`
overflows or underflows.

## Diagnostics and checkpoint

`electrostatic_diagnostics` returns exact particle, background, neutralizing,
net and deposited charge, plus momentum, kinetic, field (counted once) and
total energy. Energies use the stored half-time velocities and full-time `E`;
`velocity_time_offset` is `-last_dt/2` after stepping.

With the default drift, `save_checkpoint` and `archive_run` write `integrator = :espic_collection`,
with `schema_version = 1` for CIC. Scalar CIC payloads retain the unversioned
`:espic` or `:espic1d` layout. The other shapes use schema 2 and store the
selected shape. Restore requires a matching solver, layout and shape. It checks
the whole payload and the storage of the destination first. Then it copies the
saved fields and particles without a new Poisson solve.

Compensated collections use schema 3 for every shape. The record stores
the shape, `particle_coordinates=:compensated` and the accepted Float64
`offsets` in population and marker order. Each offset must keep the marker
in its rounding interval and must be zero before the first step. Both raw
and archived restarts require the same coordinate policy.

## Physics and limits

The cold collective mode satisfies `ω² = Σ_s n_s q_s²/(ε0 m_s)` with `ε0 = 1`
([Fitzpatrick](https://farside.ph.utexas.edu/teaching/plasma/Plasmahtml/node6.html)).
Charge summation and time levels follow the
[Smilei PIC conventions](https://smileipic.github.io/Smilei/Understand/algorithms.html).
The integrator is explicit leapfrog: energy converges with `dt`, but exact
discrete energy conservation is not claimed.

[One step](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/51374506378)
of 32768 particles of two species on 32 × 32 cells took 5.6 ms, 0.17 µs per
particle, and allocated 9 kB (`benchmark/model_steps.jl electrostatic_species`).

Tests: `test/models/electrostatic.jl` compares the field with sums of exact waves
and the scalar and collection models with a second leapfrog, for steps of
different length. It also checks charge, momentum and energy, pushes with numbers
of every size, restarts, and that a refused step changes nothing.
`test/models/electrostatic_coordinates.jl` checks small displacements,
periodic crossings, marker edits, restart and the two Float32
[sheet cases](../benchmark/measurements/cuda_cic_crossings_2026_12_28/sheets/README.md)
against a direct Fourier sum. Case
[37](../validation/37_production_electrostatic_kinetic_damping/README.md) measures the
damping of Langmuir and ion-acoustic waves with this model.
