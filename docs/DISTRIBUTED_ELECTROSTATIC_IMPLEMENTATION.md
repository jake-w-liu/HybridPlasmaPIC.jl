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
primed flags, last step size, time and step count.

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

`test/mpi/pencil_electrostatic.jl` compares runs on 4 ranks with the serial
model, for each shape and neutrality policy. Another process grid continues each
run from its files and from the live model. Further tests check that the density is
rounded once and that a refused call changes nothing on any rank.
`test/mpi/pencil_checkpoint.jl` tests damaged files and interrupted saves.

This model takes no substeps and does not run on GPUs.
The [collisional composition](DISTRIBUTED_COLLISIONAL_ELECTROSTATIC.md) adds
Coulomb collisions on top of this model with all three shapes; the
[distributed EM model](DISTRIBUTED_EMPIC_IMPLEMENTATION.md) shares its
ownership and transport.

## Cost and agreement

`benchmark/pencil_pic_steps.jl` measures this model and the
[electromagnetic one](DISTRIBUTED_EMPIC_IMPLEMENTATION.md), and `benchmark/pencil_hybrid_step.jl`
the [hybrid model](DISTRIBUTED_HYBRID_IMPLEMENTATION.md). All ranks share one machine. The first
script used 32³ cells with 8 markers each ([run](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/51488024983)), the second one 16³ cells with 4
ions each ([run](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/51484887693)). The slowest rank took these times in milliseconds:

| Operation | Serial | 1 rank | 2 ranks | 4 ranks |
|---|---:|---:|---:|---:|
| Electrostatic step | 128 | 271 | 149 | 105 |
| Electrostatic checkpoint, saved / loaded | 101 / 13 | 450 / 263 | 256 / 136 | 129 / 84 |
| Electrostatic report | 4 | 33 | 17 | 18 |
| Electromagnetic step | 540 | 620 | 384 | 206 |
| Electromagnetic checkpoint, saved / loaded | 102 / 26 | 491 / 280 | 275 / 152 | 142 / 89 |
| Electromagnetic report | 5 | 83 | 49 | 52 |
| Hybrid step, isothermal electrons | 33 | 55 | 37 | 24 |
| Hybrid step, evolving pressure | 39 | 73 | 46 | 25 |
| Hybrid step, gyrotropic electrons | 149 | 153 | 111 | 84 |

The distributed models also find the owner of each particle, work on a copy of the state and compare
the outcome of every stage between the ranks. Their checkpoints also hash the files. The share of each
of these in the times was not measured. The distributed electromagnetic report contains the residuals of Gauss's law and of
the continuity equation, which the serial one leaves out.

On 1, 2, 4 and 8 ranks the fields differed from the serial ones by at most 2.0e-15 of their largest
value in the electrostatic model, 3.4e-15 in the electromagnetic one and 5.4e-15 in the hybrid model
with seven electron closures ([run](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/51475805083)). On 8 ranks the fullest rank held 1.3% more
particles than the mean.

## Package gates

Record of P09 for the [gates of every package](OPENCODE_IMPLEMENTATION_HANDOFF.md#acceptance-contract-for-every-package).
It covers the solvers on periodic pencils: vacuum waves, electrostatic and electromagnetic particles
and the hybrid model with its electron closures. Collisions, walls and reservoirs belong to P10, and
runs on several nodes to P11.

| Gate | Result | Evidence |
| --- | --- | --- |
| G1 model | pass | The guides of the [vacuum](DISTRIBUTED_MAXWELL_IMPLEMENTATION.md), electrostatic, [electromagnetic](DISTRIBUTED_EMPIC_IMPLEMENTATION.md) and [hybrid](DISTRIBUTED_HYBRID_IMPLEMENTATION.md) models state their equations, time levels, ownership and limits. |
| G2 architecture | pass | All models share one grid, one particle route and one way to publish checkpoints. |
| G3 discriminators | pass | Seeded faults change one operation at a time. The tests noticed 43 of 60 in the [electrostatic](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/51474122976), 41 of 60 in the [electromagnetic](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/51474127247) and 49 of 60 in the [hybrid](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/51474131685) model, and 56 of 60 in the [checkpoints and the vacuum model](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/51474136429). All others were read. Untested checks of saved files, the clock of a saved hybrid model and capped heat at one temperature now have tests. The rest keep the result, change roundings or labels, or remove a check that another one repeats. |
| G4 independent result | pass | The tests repeat runs on 4 ranks with the serial models. The densities are nonuniform, the species have different charges, and particles cross the seams of ranks and of the box. Some ranks start without particles. Densities are compared with exact sums, and vacuum waves with their exact solution. |
| G5 failure | pass | An argument, a particle or a file that one rank refuses is reported by all ranks and changes no rank. A substep that fails undoes the earlier ones. |
| G6 persistence | pass | Restarts continue on the same and on other pencils, also from a live model, with steps of different lengths. Interrupted saves keep the old checkpoint, and damaged or inconsistent files are refused. |
| G7 compiler and CI | pass | [Full CI](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/51498032466) passed at `ebe701de`. |
| G8 backends | pass | The tests run on 4 ranks with square and thin process grids. The comparison above ran on 1, 2, 4 and 8 ranks. |
| G9 resources and review | pass | The table above gives the times of steps, reports and checkpoints. In the first record the electromagnetic report took [274 ms](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/51484887693) on one rank, because it formed five fractions per cell. |
| G10 documentation | pass | The guides, [package status](OPENCODE_PACKAGE_STATUS.md) and [support matrix](OPENCODE_SUPPORT_MATRIX.md). |
