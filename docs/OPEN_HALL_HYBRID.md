# Synchronous open Hall hybrid

`OpenHallHybrid` is a serial CPU hybrid PIC model in D2 or D3 with Float32 or
Float64 state. It carries mobile positive ions with CIC or TSC shapes and
massless electrons. The two x faces are open numerical reservoirs, and the
transverse axes are periodic. Fields use the mixed SBP/Fourier operators of
[`MixedShockOperators`](MIXED_HALL_OPERATORS.md) with the restrictive
perpendicular face space `Bx = Jx = 0`. Bx is stored as zero. The differentiated
Jx and divergence pass configured residual gates; they are not exact operator
identities. The model supplies full nonlinear Hall and pressure induction and
is separate from the reduced `PerpShock`.

Electrons are isothermal by default. With `EvolvingElectrons`, the model
advances a scalar pressure with optional interior conduction and Robin or
prescribed heat at each face; see
[evolving electron pressure](OPEN_HALL_EVOLVING_PRESSURE.md). The MPI pencil
counterpart is [live ions on mixed Hall pencils](DISTRIBUTED_MIXED_HALL_PIC.md).

Scope limits: this is a numerical reservoir boundary. It is not transparent
Hall outflow, a well-posedness or stability theorem, material or sheath
physics, or complete open-boundary energy conservation.

## Construction and phase

```julia
model = OpenHallHybrid(op, physics, species, sources;
    rng, max_levels, max_births, max_particles, max_draws,
    targets, sat_speeds, shape = CIC())
```

- `op`: a `MixedShockOperators(n, L)` of the grid precision `T`.
- `physics`: `HybridModel` with `IsothermalElectrons` or `EvolvingElectrons`
  (γ > 1), original `η = ηH = de2 = 0` and a positive `nfloor`.
- `species`: 1 to 65536 ordinary `Vector`-backed `ParticleSet`s of precision `T`.
  Charges, masses and population order stay fixed.
- `sources[s] = (left, right)`: a pair of `OpenHallReservoir{T}` records. Each
  binds density, inward normal drift and spread, two tangential drifts and
  spreads, a positive macro weight and a `UInt32` tag.
- `targets`: two constant tangential B targets; `sat_speeds`: nonnegative SAT
  face coefficients. The default B seed is the exact convex interpolation
  between the targets with Bx = 0. A supplied `B` is copied and must pass the
  direct constraints at `init!`; it is never silently projected.
- `shape`: `CIC()` (default) or `TSC()`; any other shape is rejected. Moments
  and the Boris gather use the same tensor-product stencil. Normal weights that
  fall beyond the first or last node fold onto that endpoint (a TSC marker at
  normal coordinate zero gives 7/8 and 1/8 to the first two nodes). The shape is
  fixed for the model's lifetime and is bound in restart.
- `namespaces`: distinct 16-bit species namespaces, default `0, 1, ...`.
  Particle IDs must be nonzero and unique within the 48-bit index; prepare them
  with `assign_global_particle_ids!`. The model never rewrites IDs.
- `rng`: a `Xoshiro` or `MersenneTwister`. It becomes model-owned; do not draw
  from it externally.
- Required limits `max_levels`, `max_births`, `max_particles`, `max_draws`.
  Birth and particle limits count every predicted birth before exits. No limit
  grows or truncates a batch; exceeding one rejects the step.
- Tolerances: `field_rtol = sqrt(eps(T))`, `field_atol = 0`, projection, state
  and work relative tolerances `100eps(T)` with absolute ones 0,
  `maxiter = 200`, and `log_bits = precision(T) + 16` (at most 4096).

Fill positions, velocities, weights and IDs, then call `init!(model, species)`
once. Initialization draws nothing and does not prime velocities. To reset,
construct a new model. Advance with `step!(model, species, dt)` or
`step!(model, dt)`. A nonnegative finite `dt` must survive conversion to `T`.
`dt = 0` leaves all physical, source, RNG and report state unchanged. External
mutation of a ready model is unsupported.

## Completed external interval

All of x, v, B, E and the moments are synchronous integer-time values. One step
is a first-order Lie map:

1. Hold the old moments n and ui fixed and advance B with the nonlinear mixed
   Hall right-hand side, tangential SAT and a projected RK4 controller.
   The default evolving closure advances pressure in the same stages
   with electron enthalpy inflow and outflow. The
   [planar donor option](OPEN_HALL_EVOLVING_PRESSURE.md#coupled-planar-warmcold-pressure)
   uses donor SSP stages with the accepted longitudinal velocity and
   density held fixed over the field macro step. It supports scalar diffusion
   and finite-capacity Robin face heat at nonnegative pressure.
2. Complete E from the accepted B and the same frozen moments. Gather at the
   old positions and apply the Boris velocity map for the whole duration.
3. Transport at the post-kick velocity. The first x-face crossing is absorbed
   (exact equality counts as an exit); transverse motion wraps. Reservoir births
   created during transport drift only for their remaining age and do not
   receive the kick.
4. Deposit endpoint moments and complete pressure, current and Ohm fields.
   Particles, fields, source state and clocks publish together only after every
   check passes.

Surviving particles keep their order and newborns follow in species, left,
right and birth order. A particle that is born and exits in the same step
counts as both and consumes its ID; IDs are never reused.

Moments divide the exact shape-weighted charge and momentum by
`H[ix] * prod(dx_transverse)`. Every node needs finite n, momentum and ui and
`n >= nfloor`; there is no clipping.

## Field controller, work and limits

Each RK stage uses the exact original-duration expression with one final
rounding (`:exact_original_duration_rk4_v1`). Intermediate and final magnetic
candidates are projected. Each segment compares one full map with two half maps
using the exact infinity-norm difference and accepts the two-half result, with
no extrapolation or global error bound. A failed trial restarts the whole
duration at the next dyadic level, so a level budget `L` allows at most
`2^(L+1) - 1` segments and 12 field projections per segment. Each half map must
pass `_require_resolved_dt` (a nonzero half of at least `2floatmin(T)`). Only
the controller's own error, nonfinite and projection failures trigger a retry;
other errors propagate. Faraday differentiation of source-risk inputs remains
unsupported; see [mixed operator qualifications](MIXED_HALL_OPERATORS.md).

`max_draws` bounds the stock uniform requests, including normal and
negative-drift rejection draws. Exhaustion rejects the step; the distribution is
never truncated and the stream is never reseeded.

`open_hall_diagnostics(model)` returns detached exact particle and source
totals, represented-grid versus particle charge, stored-norm versus declared
geometry, kick energy minus work, per-species and per-face birth and exit
exchanges, and fixed-`log_bits` energy intervals. The isothermal boundary
enthalpy is an endpoint trapezoid estimate; the evolving closure reports its
stage quadrature. The total energy residual includes reservoir, coupling,
spatial and time terms and is not identified with numerical error alone.

## Restart

Save only an initialized model at a completed step boundary:

```julia
save_checkpoint("hall.chk", model, species)
load_checkpoint!(model, species, "hall.chk")

archive_run("hall.run", model, species; rng_seed = provenance_seed)
load_archive!(model, species, "hall.run")
archive = load_archive("hall.run")  # inspect without restoring
```

The raw checkpoint is written atomically without a checksum. The archive uses
run container schema 4 with a SHA-256 checksum; `load_archive!` verifies it and
then runs the same restore as `load_checkpoint!`. `rng_seed` is provenance only:
continuation uses the saved RNG state.

The payload schema depends on the shape and thermal policy
(`src/io/open_hall_checkpoint.jl`):

| Thermal policy | CIC | TSC |
| --- | --- | --- |
| Isothermal | 1 | 8 |
| Evolving pressure, no conduction | 2 | 9 |
| Scalar conduction, insulated faces | 3 | 10 |
| Robin bath | 4 | 11 |
| Constant prescribed face heat | 5 | 12 |
| Fixed-axis (diagonal) conduction | 6 | 13 |
| Capped field-aligned conduction | 7 | 14 |
| Affine prescribed face heat | 15 | 16 |
| Relaxing Robin bath | 17 | 18 |
| Flux-limited field-aligned conduction (`electron_mass`, `alpha`) | 19 | 20 |
| Finite-capacity Robin bath | 21 | 22 |
| Planar adiabatic donor pressure | 66 | 73 |
| Planar donor pressure with scalar diffusion | 67 | 74 |
| Planar donor pressure with finite-capacity Robin faces | 85 | 86 |

When policies combine, a finite-capacity bath takes precedence, followed by
flux-limited conduction, relaxing Robin, affine heat, aligned conduction,
directional conduction, and a constant bath.

The payload holds the fixed configuration, the ordered particles (positions,
three velocities, weights, IDs, tags, q and m), every `HybridFields` role, the
clock and last report, the exact source and energy ledgers, any thermal,
conduction and bath histories, and the full RNG state with a runtime stamp.
Private plans, trial solutions and buffers are not saved.

Restore requires the same configuration, shape, thermal policy, species order,
namespaces, q/m, RNG algorithm and Julia runtime. Other model families and
configurations are rejected; there is no migration. Restore validates the
loaded fields, density floor, Bx = 0, direct constraints, pressure
admission and heat histories before preparing replacements. The planar
donor policy also replays the latest pressure step from its saved opening
witness, including scalar diffusion and finite-capacity face work
when those policies are active. Restore publishes fields, particles, source state and clocks
together. A rejected restore leaves public state unchanged.

## Tests

`test/test_open_hall_hybrid.jl` covers the isothermal CIC model (including
save, load and archive round trips), the mixed operator identities, projection
and SAT control. `test/test_open_hall_limited_heat.jl` covers flux-limited
aligned heat with CIC and TSC, including restart.
