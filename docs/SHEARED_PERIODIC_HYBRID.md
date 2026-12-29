# Coupled periodic shear hybrid

`ShearedPeriodicHybridPIC` evolves full-f kinetic ions with massless isothermal
electrons and a self-consistent magnetic field on a fixed nonorthogonal periodic
mesh. It is serial CPU only. It has no toroidal axis or wall, variable-Jacobian
or imported map, AMR, MPI or device support.

```julia
logical = FourierGrid((5, 5, 5), (4.0, 4.0, 4.0))
mesh = PeriodicShearGrid(logical; amplitude=0.15)
ions = ParticleSet{3,Float64}(5^3; q=1, m=1)
load_sheared_uniform!(ions, mesh; number_density=1, velocity=(0,0,0))
species = [ions]
simulation = ShearedPeriodicHybridPIC(mesh, species; Te=0.1, B0=(0,0,1))
init!(simulation, species)
step!(simulation, species, 0.001)
report = sheared_hybrid_diagnostics(simulation)
save_checkpoint("shear.bin", simulation, species)
load_checkpoint!(simulation, species, "shear.bin")
archive_run("shear-run.bin", simulation, species; rng_seed=0)
load_archive!(simulation, species, "shear-run.bin")
```

This illustrates the API only. Choose timestep, marker count and resolution
from convergence studies; the Cartesian whistler timestep recommendation does
not apply to this mapped RK4 method.

## Geometry

`PeriodicShearGrid(logical; amplitude=A)` defines the map

```
x = (xi1 + A*sin(2pi*xi2/L2), xi2, xi3)
s(xi2) = (2pi*A/L2)*cos(2pi*xi2/L2)
F = [1 s 0; 0 1 0; 0 0 1],   J = 1
```

`A = 0` is the Cartesian limit. The logical `FourierGrid` must be Float32 or
Float64 with odd sizes of at least three per axis; a nonzero amplitude must
survive conversion. `to_cartesian(mesh, xi)` and `to_logical(mesh, x)` convert
3-tuples and return periodic representatives. The slope `s` is cached along axis 2.
For a translation that crosses a periodic face, the map reduces the sum
of the stored coordinate and the product of amplitude and represented sine
before rounding. This preserves the residue even when the shift spans many
periods. The map is fixed and does not accept a mapping callback.

## Particles and units

- `ParticleSet.x` holds **logical** positions; `v` holds **physical Cartesian**
  velocities.
- Particle arrays must have independent storage, including from the metric
  cache and Fourier grid. Operations check the fixed metric and Fourier
  coefficients before touching the plasma.
- Ions need finite positive q and m and finite nonnegative number weights.
  Empty populations and zero-weight tracers are allowed, but the collection
  must deposit positive density at every grid point (no density floor).
- `load_sheared_uniform!(p, mesh; number_density, velocity=(0,0,0),
  particles_per_axis=M)` places a cold deterministic lattice. It needs exactly
  `Ng*M^3` particles and assigns weights `n0*dV/M^3`. Call it before binding.
- Units are the package's Omega_ci hybrid normalization with e = mu0 = 1. `Te`
  is the normalized electron temperature (energy).

Constructor keywords: `Te` (required, nonnegative), `B0` (uniform physical
initial field, default `(0,0,1)`), `div_rtol`, `div_atol`, `refresh_rtol`.

## State

`simulation.beta` is the primary state: contravariant magnetic flux density
`F^-1 B`. Edit `beta` to set initial magnetic data. `simulation.fields` holds
derived snapshots `n, Ji, ui, B, E, J, pe, gradp, ninv`; vector fields use
physical Cartesian components (`n` is electron density, `Ji` the charge-weighted
ion current, `ui = Ji/n`). The constructor's `B0` sets the initial `beta`.
Call `init!` after editing positions, velocities or `beta`. Changing geometry,
`Te`, q/m, weights or counts needs a new simulation.

Area covectors per logical face area are `(1,-s,0)`, `(0,1,0)`, `(0,0,1)`. Fields
are collocated, with no staggered face values.

## Field equations

TSC deposits `n` and all Cartesian `Ji` components; the same weights gather
Cartesian E and B. The model is ideal, collisionless, nonrelativistic, with
isothermal `pe = Te*n` and `eta = etaH = de2 = 0`.

```
Bphys    = F*beta
Bcov     = transpose(F)*Bphys
Jphys    = F*curl_logical(Bcov)
gradp    = (D1pe, D2pe - s*D1pe, D3pe)
Ephys    = -ui × Bphys + (Jphys × Bphys - gradp)/n
beta_dot = -curl_logical(transpose(F)*Ephys)
```

Logical derivatives are spectral. Particles follow
`xidot = (vx - s(xi2)*vy, vy, vz)` and `vdot = (q/m)*(E + v × B)`.

## Time step

If the maximum absolute stage rate times the step can reach half
a period, the [particle update](../benchmark/measurements/mapped_hybrid_replay_2026_12_29/precision/README.md) wraps the full RK displacement
before rounding the coordinate. This preserves the initial position
under large whole-period translations, including opposite signs
and cancellation across stages.

Each step is classical RK4. All four stages re-deposit every population and
recompute the fields; a fifth endpoint refresh synchronizes `beta`, particles
and every public field. Positions and velocities share the integer time (no
leapfrog). `dt = 0` is a validated no-op; negative, nonfinite or vanishing
nonzero `dt` rejects.

Every initialization, stage, endpoint and restart rejects if:

- the whole Ohm field underflows (a single underflowing product is recomputed exactly),
- density, pressure, fields or rates fail to materialize in range, or positive
  pressure rounds to zero with `Te > 0`,
- fresh magnetic data fail the modal divergence gate (`div_rtol`, `div_atol`).
  No projection or filtering repairs failed data.

A rejected call leaves particles, fields, clock and the previous report
unchanged. One call at a time.

For the divergence measurement each derivative ignores a constant along
its axis. The code subtracts a common value from each nearly uniform line
before its FFT. This subtraction is exact for the selected lines. It keeps
a constant guide field from producing a false longitudinal mode on odd
grids. The curls similarly remove a constant from each nearly uniform
transverse plane. The pressure gradient removes a common offset from a
nearly uniform scalar field. Only FFT inputs change. The original pressure,
magnetic flux and divergence limits stay intact.

## Diagnostics

`sheared_hybrid_diagnostics` returns exact number and charge inventories,
Cartesian momentum, kinetic and magnetic energy, the isothermal free energy
`electron_free_energy = Te*dV*sum(n*log(n))` (reference density 1) and their
total. It also reports signed particle/grid ion-work and magnetic curl-work
defects, minimum density, shear, divergence receipts, volume and deposition
defects, and cross-section fluxes. Saturated values carry a range flag.

These are measured defects. No exact total energy or momentum conservation,
Fourier-grid continuity, or toroidal angular momentum is claimed. The
conservative implicit schemes of
[Stanier and Chacón, sections 2 and 3.2–3.5](https://arxiv.org/html/2110.03886v1)
use a different method; their conservation results do not transfer here.

## Checkpoint and archive

Checkpoints use schema 3 of the `:sheared_periodic_hybrid` family. They store
the metric cache, fixed policies, all ion leaves and provenance, `beta`, every
public field, clock and last report. Configuration and inventory must match the
destination. The first step must end at its own duration. Later clocks
must admit an earlier representable time that advances to the saved one.
Restore re-deposits density and current and checks the other fields
against a refresh. Each pressure must be positive for positive `Te` and zero
for zero `Te`, even in a cell far below the peak of the block. The divergence
receipt must match a fresh calculation from `beta`, including the tolerance
and source norm. A different FFT environment that changes this receipt
will fail this check. When an Ohm product needs exact completion, both
the fresh and saved electric fields must retain a normal component.
Restore of schema 3 then copies the saved fields verbatim. A failed restore leaves
the destination unchanged.

Schema 2 records use unshifted FFTs. Restore checks the saved fields
and report with that method, then recomputes the derived fields and
divergence report from the same ions and flux under the current policy.
The current gate must pass. Saving then writes schema 3.

`load_archive!` verifies the run container checksum and then applies the same
restore; `load_archive(path)` is a read-only reader. `load_checkpoint!` and
`load_archive!` also accept the path alone and use the bound owners. The archive
`rng_seed` is provenance only; this model is deterministic.

## Circular Hall mode

Run `julia --startup-file=no --threads=1 --project=. benchmark/sheared_hall_wave.jl`
or run it in the [benchmark workflow](CI.md#benchmarks). The cold ions
start at logical nodes with unit charge, mass and number density. Each z
plane moves by a common Cartesian translation. The y shift is uniform on
that plane and the logical x shift is uniform along every row. Thus each
transverse TSC sum remains one. Along z, deposition and gathering each
multiply the fundamental by α = (3 + cos(2π/Nz))/4.

Take a unit axial guide field and let w = exp(i(kz + ωt)) with k = 2π/5.
Write the transverse magnetic field as b w and the marker velocity as u w
with b = 1/8. The current is −k b w. Faraday and the Lorentz equations give

```text
ω b = k² b + k α u
ω u = k α b + (α² − 1) u
```

The campaign uses the positive eigenfrequency and integrates the velocity
analytically to check Cartesian trajectories across periodic faces. On
five axial nodes it requires fourth-order convergence of the magnetic
field, velocity and orbit over 4, 8 and 16 RK4 steps. On 9, 13 and 17
nodes it compares the magnetic field with the continuum frequency
(α = 1) at fixed final time 1/4 and checks second-order convergence.
All longitudinal Fourier terms vanish separately, so the run uses an
absolute divergence tolerance of 1024 machine epsilons.

A second initial condition rotates the ion velocity by a quarter cycle.
Now the volume averages of Ji·E and J·E both equal k b α u. The campaign
checks this nonzero work and both work defects in Float32 and Float64.

[The hosted sweep](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/49451078714/job/152224420470)
measured temporal orders of 3.9998–4.0017 and axial orders of 1.888 and
1.941. The two work defects were below 10⁻⁸ in Float32 and 4 × 10⁻¹⁷
in Float64 for the rotated mode.

## Tests

[`test/models/sheared_hybrid.jl`](../test/models/sheared_hybrid.jl) compares one
step of the circular mode with its exact RK4 solution on five axial nodes.
The [1,611 checks at `d204befb`](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/51923573291/job/160536330980)
cover the map, rounding, divergence, diagnostics and rejection of
damaged restarts. These include an impossible first interval, loss of
positive pressure away from the peak and an electric peak one rounding
unit below the normal range. The [independent wave run](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/51923151409/job/160534969770)
at `54ffcea9` reproduced the time and space orders above.
