# Rank-owned periodic electrostatic PIC

`distributed_electrostatic_pic` runs 3D periodic CPU Float32/Float64
electrostatic PIC on PencilFFTs physical pencils. Each rank owns its slab of
density and E plus the particles whose lower cell it owns. CIC, TSC or PCS coupling,
particle migration, the leapfrog step and diagnostics are all collective; no
rank holds a global field or population. This page also documents the
standalone Poisson solve, the distributed FFT primitives it is built on, and
checkpoint/restart.

The code lives in `ext/pencil_electrostatic.jl`, `ext/pencil_poisson.jl`,
`ext/pencil_electrostatic_repartition.jl` and `ext/pencil_electrostatic_checkpoint.jl`.
The spectral operators on the same grid are described in
[distributed Fourier operators](DISTRIBUTED_FOURIER_OPERATORS.md).

## Distributed FFT primitives

The MPI path is the optional extension `HybridPlasmaPICPencilFFTSExt`. It loads
when `PencilFFTs` (0.15) and `PencilArrays` (0.19) are imported alongside
HybridPlasmaPIC; without them these functions raise an extension-missing error.

```julia
plan = distributed_fft_plan((nx, ny, nz); comm = MPI.COMM_WORLD,
                            transform = Transforms.FFT(), real_type = Float64)
u, uhat = distributed_fft_input(plan), distributed_fft_output(plan)
distributed_fft_forward!(uhat, plan, u)
distributed_fft_inverse!(u, plan, uhat)
err = distributed_fft_roundtrip_error(plan, u)   # max |u - inv(fwd(u))| over all ranks
```

- Fully periodic 3D only; `real_type` is Float32 or Float64.
- Construction is collective: every rank passes the same sizes, `real_type` and
  transforms. Local validation and planning errors are reported on all ranks.
  Process grids that would leave a pencil empty are rejected.
- Plans and arrays stay owned by PencilFFTs/PencilArrays; nothing is gathered.
- The round-trip diagnostic also supports in-place `FFT!`, `RFFT!` and `R2R!`
  plans (the output must then be the input object).
- No GPU-distributed FFT. Nonperiodic shock-normal physics does not use this path.

## Standalone Poisson field

```julia
report = distributed_poisson_field!(E, rho, grid; neutrality = :require)
```

`grid` comes from `distributed_fourier_grid`; `rho` and the three components of
`E` are allocated with `distributed_field(grid)` and filled through
`PencilArrays.global_view`. Call it on every rank in the same order.

- Convention: `div(E) = rho` on derivative-resolved modes,
  `Ehat = -im*k*rhohat/k²`. Every derivative-null DC/Nyquist combination gives
  zero field, matching the serial solver.
- `neutrality=:require` demands an exactly zero sum of the stored densities;
  `:neutralize` accepts any sum with an explicit uniform compensator. No other
  value is accepted.
- Returns `(E, source_charge, neutralizing_charge)` with exact
  `Rational{BigInt}` charges: `source_charge = exact_sum(rho) * prod(dx)` and
  `neutralizing_charge = -source_charge` under `:neutralize`, else zero.
- One E component may alias `rho`. The components must be independent and use
  the grid's pencil, precision and CPU storage. All three publish together; a
  rejected call leaves them unchanged (private FFT scratch may change).
- Requires nearest rounding and gradual underflow. The FFT scale and
  finite-range limits apply; an unrepresentable `1/k_min` bound is rejected.

## Construction

```julia
model = distributed_electrostatic_pic(grid, species; grid_dc = :project,
            background_charge = 0, neutrality = :require,
            charge_rtol = 64eps(T), shape = CIC())   # or TSC(), PCS()
```

- `species` is an ordinary `Vector` of Vector-backed 3D `ParticleSet`s. Every
  rank passes the same number and order of species with the same q/m; local
  populations may be empty.
- Particles need finite positions and velocities, nonnegative finite weights,
  finite signed charge and positive finite mass. Weights count physical
  particles and `epsilon0 = 1`.
- `grid_dc = :project` must be given explicitly.

## Stepping and phase

- `init_espic!(model, species)` takes full-time velocities, wraps and
  redistributes particles, deposits density, solves E, and resets time, step
  and leapfrog phase. The constructor alone does not form a field.
- `step_espic!(model, species, dt)` gathers E, applies the shared serial Boris
  prime/kick/drift, migrates particles to their new owners and solves the new
  field. Afterwards velocities sit at the half step; diagnostics report the
  offset `-last_dt/2`. Variable steps follow the serial convention. There is no
  exact discrete energy conservation and no unconditional stability guarantee.
- `poisson_E!(model)` refreshes density and E after manual edits to positions,
  weights or q/m without touching the clock or velocity phase. Added particles
  must already carry half-step velocities. Use `init_espic!` to reset phase.
- `dt` is either stored zero (validates, then changes nothing) or at least
  `2floatmin(T)`, and the clock must advance.

## Ownership, migration and deposition

A particle belongs to the rank that owns its wrapped lower-cell node.
The periodic stencil has 8 CIC, 27 TSC or 64 PCS terms. Repeated
nodes on short axes keep every weight term. Remote gathers and charge
contributions go to the owning rank, across periodic seams if needed.
Migration may cross any number of domains in one step and preserves every
position, velocity, weight, ID and tag. `ParticleSet` objects stay the same, but
their component arrays may be replaced, so do not hold references to them. IDs
are never renumbered.

`PCS()` uses a cubic B-spline on each axis. For fractional cell position
`f` and `r = 1 - f`, offsets −1 through 2 from the lower node carry
`(r^3, 4 - 6f^2 + 3f^3, 4 - 6r^2 + 3r^3, f^3) / 6`.
Deposit and gather use the same weights, including across rank boundaries.

Charge contributions keep their original q, weight and stencil factors, are
summed exactly on the owning rank, and each cell density (including the uniform
background) rounds once. This map can differ bitwise from the serial deposit.

## Neutrality policy and diagnostics

- `neutrality=:require` checks the physical particle plus background charge
  against `charge_rtol`; `:neutralize` declares a uniform physical compensator.
  Neither changes weights.
- `grid_dc=:project` independently removes the DC of the rounded deposited
  density (the Poisson `:neutralize` policy). Physical neutrality does not imply
  an exactly zero rounded grid sum.
- Uniform DC projection does not solve unresolved Nyquist charge modes, so Gauss's
  law holds only on derivative-resolved modes.

`electrostatic_diagnostics(model, species)` returns, from exact scalar
reductions: `time`, `step`, `particle_count`, `particle_charge`,
`background_charge`, `physical_neutrality_residual`,
`physical_policy_compensator`, `deposited_grid_charge`, `grid_dc_compensator`,
`declared_volume`, `stored_grid_volume`, `background_volume_discrepancy`,
`deposition_discrepancy`, `kinetic`, `field`, `total`, `momentum` and
`velocity_time_offset`. Charges and volumes are exact rationals; energies and
momentum round once (overflow gives signed Inf). The two compensators describe
the same projection at different representations, not two backgrounds.

## Collective contract

All ranks call the model APIs in the same order. Nearest rounding and gradual
underflow are required. The grid and communicator are owned by the caller;
concurrent use is unsupported. Every step, init and refresh prepares particles
and fields privately and publishes only after all ranks succeed, so a
recoverable failure leaves the physical state unchanged on every rank. MPI loss
and fatal resource errors are excluded.

## Live repartition

`repartition_espic!(destination, source)` copies an initialized bare
electrostatic model to a new physical pencil layout with the same rank
count and order. Construct the destination on the desired `process_grid`
with the same precision, geometry, shape, species factors and charge
policies. Its local populations can start empty.

Particles route to the destination's lower-cell owners with their original
records, and the three electric field components use their global logical
indices. Physical neutrality is checked collectively. The transferred
density must agree bitwise with the exact
charge deposition of the routed particles, including the configured
background. This verifies the relationship between the carried density
and the particles before publication. The carried electric field stays
bitwise unchanged.

The destination keeps its `ParticleSet` objects, field arrays and clock
references. Local particle ordering can change when ownership changes.
The source stays usable and the destination takes its initialized and
primed flags, last step size, time and step count. The transfer tests
[passed on 2, 4 and 8 ranks](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/50485318274) at `682e983b`.

## Checkpoint and restart

```julia
save_mpi_checkpoint(dir, model)
load_mpi_checkpoint!(model, dir)                       # same layout
load_mpi_checkpoint!(model, dir; repartition = true)   # different layout
```

Both are collective. Save requires an initialized model; do not call
`init_espic!` after loading, because it resets the clock and phase.

- Manifest `pencil_electrostatic_manifest.ser`, generation directories
  `_pencil_electrostatic_*`, one SHA-256-checked rank file per rank. Schema 1 is
  CIC, schema 2 is TSC and schema 3 is PCS.
- Must match exactly: precision, shape, global n/L/dx, background charge,
  neutrality policy and tolerance, `grid_dc=:project`, ordered species q/m. The
  default mode also requires the same rank count and owned ranges. Local
  particle counts may change.
- Saved: initialized/primed flags, `last_dt`, time and step; the three E
  components and `rho` on the cells of the rank; every local
  x/v/weight/ID/tag/q/m record. Plans, caches and scratch are not saved.
- Loading copies fields and particles verbatim: no Poisson solve, recentering,
  migration or ID renumbering. Time is not reconstructed from step count.
- After `poisson_E!` rebinds q/m, save into a new directory; an existing
  manifest with a different configuration is rejected and left intact.
- A failure before the manifest is written keeps the previous checkpoint.
  Restore validates everything on all ranks before publishing, so a failed
  restore leaves the model unchanged.
- Requires a shared filesystem and exclusive access. Files use trusted Julia
  `Serialization`; checksums detect corruption, not malicious payloads. There
  is no power-loss durability and no cross-version or cross-model portability.

With `repartition=true` the destination may have a different rank count and
pencil layout for the same global grid. Saved rank boxes must form an exact
Cartesian cover. Each destination rank reads the saved files that overlap its
box, copies the field overlap and keeps the particles whose lower-cell anchor it
now owns, in saved rank order. The restored state is bitwise identical; later
steps differ by roundoff because the FFT layout changed. A file of size `B` read
by `m` destinations costs about `2mB` filesystem bytes (checksum plus decode);
no fields or particles move over MPI. Save to a new directory on the new layout.

## Tests and limits

Actual-rank tests are in `test/test_distributed_models_core.jl` (CIC lifecycle,
periodic-corner migration, checkpoint corruption/retry and restart onto more
ranks) and `test/test_distributed_fft*.jl`; CI runs them through
`tools/ci_distributed_fft.jl` (see [CI](CI.md)). TSC and PCS await
actual-rank qualification. Subcycling, GPU and measured scaling are not supported.
The [collisional composition](DISTRIBUTED_COLLISIONAL_ELECTROSTATIC.md) adds
Coulomb collisions on top of this model with all three shapes; the
[distributed EM model](DISTRIBUTED_EMPIC_IMPLEMENTATION.md) shares its
ownership and transport.
