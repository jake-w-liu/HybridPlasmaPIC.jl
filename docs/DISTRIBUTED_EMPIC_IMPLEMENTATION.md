# Rank-owned periodic electromagnetic PIC

`distributed_empic` runs coupled 3D periodic CPU Float32/Float64
electromagnetic PIC on PencilFFTs physical pencils. It advances
nonrelativistic or relativistic species with CIC, TSC or PCS coupling on
common particle and field substeps. Any species may be a fixed charge-only row. It
reuses the serial Boris, midpoint-drift, current-projection and spectral
Maxwell expressions, and shares particle ownership and transport with the
[distributed electrostatic model](DISTRIBUTED_ELECTROSTATIC_IMPLEMENTATION.md).
No rank holds a global field or population. The implementation is in
`ext/pencil_empic.jl`, `ext/pencil_empic_repartition.jl` and
`ext/pencil_empic_checkpoint.jl`.

## Construction

```julia
model = distributed_empic(grid, species; grid_dc = :project, c = 5,
            background_charge = 0, neutrality = :require, charge_rtol = 64eps(T),
            shape = CIC(), relativistic = false, mobile = nothing, n_sub = 1)
```

- `grid` comes from `distributed_fourier_grid`. `species` is an ordinary
  `Vector` of Vector-backed 3D `ParticleSet`s; every rank passes the same
  species order and q/m, and local populations may be empty or of any length.
- Particles need finite x/v, nonnegative finite weights, finite signed q and
  positive finite m. `grid_dc = :project` must be given explicitly.
- Choose `CIC()` (default), `TSC()` or the cubic spline `PCS()` for `shape`.
- `relativistic = true` selects the relativistic Boris mover on `u = gamma*v`,
  storing physical `v`. The same `c` is used for Maxwell and particles, and every
  population must stay in the supported subluminal range.
- All populations share the mover, shape and common fast interval. Choose
  a fixed positive `n_sub` when constructing the model.

## Fixed charge-only populations

`mobile = [true, false, ...]` gives one Bool per species (default all `true`),
identical on every rank. A fixed row matches serial `EMPIC(...; mobile)`:

- every admission (construction, init, step, diagnostics, save, restore, live repartition)
  requires stored zero velocity on every fixed marker;
- fixed rows keep their positions, stored velocities and owners during
  ordinary time steps;
- they enter both density endpoints and physical neutrality, but their current
  is exactly zero.

A fixed row therefore acts as a nonuniform immobile background:

```text
rho(node) = background + sum_mobile q*w*S/dV + sum_fixed q*w*S/dV
```

Fixed rows add no kinetic energy or momentum. They absorb field force without
moving, so total particle momentum is not conserved (as in serial EMPIC). The
[collisional composition](DISTRIBUTED_COLLISIONAL_EMPIC.md) requires every
Coulomb logarithm incident on a fixed row to vanish.

## Initialization and stepping

Seed the owned E and B cells through `PencilArrays.global_view`, then call
`init_empic!(model, species)` with full-time velocities. Init wraps and
migrates particles, deposits rho, corrects only the resolved longitudinal E
(seed transverse and derivative-null E and seed B are kept), zeros J, copies
rho into both endpoints and resets time and phase. div B is not projected.

`step_empic!(model, species, dt)` advances one macro interval. A stored
zero duration validates the completed state and leaves it intact. For a
positive duration every fast interval `h=dt/n_sub` must be at least
`2floatmin(T)` and strictly below `maxwell_cfl(model)`, the rounded-down
vacuum spectral bound. The requested macro duration may vary between calls.

E and positions are full-time. After a positive step, velocity and B lag by
half the last fast interval. The first fast interval primes velocity with a
backward half kick and B with a backward magnetic half step. With preceding
fast interval `p` and new fast interval `h` the update is

```text
Bc        = Bcarried - (p/2)*curl(Eold)
vnew      = Boris(vcarried, gather(Eold), gather(Bc), p/2 + h/2)
xnew, mid = midpoint_drift(xold, vnew, h)
Jraw      = sum(q*w*vnew*S(mid)) / cell_volume
J         = Jraw with its longitudinal part corrected to match rho_n -> rho_np1
Bnew      = Bcarried - ((p+h)/2)*curl(Eold)
Enew      = Eold + h*(c²*curl(Bnew) - J)
```

In relativistic mode the kick works in `u = gamma*v`; drift and current use the
stored physical `v`. A velocity that fails the subluminal check rejects the step
before drift.

Every fast interval deposits the midpoint current, corrects its resolved
longitudinal part and migrates the detached particle candidate. The next
interval reuses its exact closing charge as the opening density. The clock
advances by `n_sub` separately rounded additions of `h`, as in the serial
collection, and the public step count advances by one. The model publishes
the final child only after all ranks complete the whole macro. `J`,
`rho_n` and `rho_np1` describe the last fast interval. The
[collisional wrapper](DISTRIBUTED_COLLISIONAL_EMPIC.md) admits common substeps
when their exact represented sum equals the collision macro interval.

## Ownership, deposition and spectral limits

- A particle belongs to the rank owning its wrapped lower-cell node.
  The 8 CIC, 27 TSC or 64 PCS terms keep repeated nodes on short axes. Remote
  gathers and moment contributions go to the owning rank. Migration may cross
  any number of domains and preserves x/v/weight/ID/tag/q/m. Component arrays
  may be replaced, so do not hold references to them. IDs are never renumbered.
- The model caches each species' local count. Ready operations reject changed
  counts, species order or q/m. Edits that keep the count cannot be detected and
  are unsupported; call `init_empic!` after editing populations.
- Charge and current keep original q, weight, velocity and stencil factors, sum
  exactly on the owning rank and round once. The result can differ bitwise from
  the serial deposit.
- The odd-Nyquist-zeroed wavevector is used for every shape. Current keeps its
  raw DC and zeros every other fully derivative-null DC/Nyquist combination.
  Seed null E is kept, so Gauss's law holds only on resolved modes.
- `neutrality = :require` checks physical particle plus background charge
  against `charge_rtol`; `:neutralize` declares a uniform compensator.
  `grid_dc = :project` separately handles the DC of the rounded grid density.
- The FFT magnitude reduction carries the raw current peak and largest
  charge change. The [shared correction](DISTRIBUTED_IMPLICIT_EM.md#how-a-trial-crosses-a-rank-boundary)
  scales the change and fast interval by the same power of two when
  needed to retain weak rates. The explicit model still requires a
  finite multiplier bound for the original interval.
- Range overflow in a curl, FFT scaling or source normalization rejects the
  step. No exact continuity, Gauss or discrete energy identity is claimed.

## Diagnostics

`electromagnetic_diagnostics(model, species)` reduces charge, count, kinetic
energy, three momentum components and field energy (with `c²` and the stored
cell volume) exactly across ranks before one rounding. It reports the physical
and grid charge ledgers, the grid-DC change between endpoints, the velocity and
magnetic half-time offsets, and absolute Gauss and continuity residuals
(`gauss_residual_max`, `continuity_residual_max`; continuity is `nothing` at
step 0). The staggered energy is not a conserved total.

With `n_sub>1` the report includes `n_sub`, the last macro duration `last_dt`
and the last represented fast interval `last_sub_dt`. Continuity uses that
fast interval and the two saved density endpoints.

In relativistic mode the particle terms are `Σ w*m*c²*(gamma-1)` and
`Σ w*m*gamma*v`. Exact lower and upper bounds are reduced across ranks first. If
a value still straddles a rounding boundary, one rank combines the coefficient
tables and broadcasts the result; that fallback can use memory proportional to
the number of distinct global speeds.

## Collective contract and cost

All ranks call every API in the same order, including ranks with empty
populations. Nearest rounding and gradual underflow are required; the grid and
communicator are caller-owned and concurrent use is unsupported. Every
operation prepares its result privately and publishes only after all ranks
succeed, so a recoverable failure leaves public state unchanged. MPI loss and
fatal resource errors are excluded.

The model holds 11 physical and 20 private real arrays plus one complex
spectrum. Each fast interval costs ten forward and nine inverse FFTs, a closing
charge deposit, a joint deposit of three current components, gathers and
migration. The first interval of a macro also routes its opening charge.
When ordinary moment arithmetic cannot certify rounding, an exact pass
resolves the remaining nodes.

The opening owner can deposit midpoint current and endpoint charge on
distant pencils. The dense temporary block spans at most the owned length
plus three cells per axis for CIC, or five for TSC and PCS. Its interior
also receives incoming moment rows. The rank accumulates each node hit
outside this block separately. Gather maps cover the local pencil and
its halo. The [long-drift comparison](../benchmark/measurements/pencil_owned_2026_12_27/README.md)
and [local storage measurements](../benchmark/measurements/pencil_local_2026_12_27/README.md)
exercise these shared kernels through the hybrid solver. The electromagnetic
update and its FFT costs need separate measurements.

## Live repartition

`repartition_empic!(destination, source)` copies a completed native EMPIC
state to a compatible physical pencil layout. Construct the destination
with the desired `process_grid`, the same precision, geometry, speed, shape,
mover, mobility flags, common substep count, ordered species factors and charge policies, on
identical or congruent communicators. An uninitialized destination can
start with empty local populations.

All particle records move to their new lower-cell owners. Fixed rows keep
their exact positions and stored zero velocity while rank ownership can
change. The transfer carries E, B, J and both density endpoints by global
index. Exact deposition at the carried positions verifies `rho_np1`,
which is the current density. `rho_n` retains the preceding density once
time has advanced. At step zero the accepted phase requires matching
density endpoints and zero current.

After collective validation, the destination takes the source's initialized
and primed flags, last macro duration, time and step count. The common
substep count determines the carried fast interval from that duration.
Existing destination owners, field
arrays and clock references persist, and the local particle counts reflect
the new ownership. Source state is preserved.

## Checkpoint and restart

```julia
save_mpi_checkpoint(dir, model)
load_mpi_checkpoint!(model, dir)                       # same layout
load_mpi_checkpoint!(model, dir; repartition = true)   # different layout
```

Both are collective. Save requires an initialized model; loading restores that
state without another `init_empic!`.

| Schema | Model |
|---|---|
| 1 | nonrelativistic CIC |
| 2 | relativistic CIC |
| 3 | TSC, either mover |
| 4 | any of 1–3 with at least one fixed row; records `base_schema` and the `mobile` tuple |
| 5 | PCS, either mover |
| 6 | PCS with fixed rows, base schema 5 and the `mobile` tuple |
| 17–22 | corresponding schemas 1–6 with fixed common subcycles and a fast carried phase |

- Manifest `pencil_empic_manifest.ser`, generations `_pencil_empic_*`, one
  SHA-256-checked rank file per rank.
- Must match exactly: precision, global n/L/dx, `c`, mover, shape, mobility,
  common substep count, background charge, neutrality policy and tolerance, `grid_dc = :project`,
  ordered species q/m. The default mode also requires the same rank count and owned
  ranges. Local particle counts may change.
- Saved per rank: eleven arrays (E, B, J components, `rho_n`, `rho_np1`) in
  parent order, every x/v/weight/ID/tag/q/m record, and initialized/primed,
  `last_dt`, time and step. At step 0, J must be zero and the two rho endpoints
  identical. An advanced state needs a positive macro duration and a resolved
  sub-CFL interval `last_dt/n_sub`.
- Loading copies everything verbatim: no redeposit, projection, recentering,
  priming or migration. The count cache is rebuilt from the loaded particles.
  Relativistic loads check that all velocities are subluminal; fixed rows must
  have stored zero velocity. Serial EM, ES and Maxwell payloads are rejected.
- A failed save keeps the previous checkpoint. Restore validates everything on
  all ranks before publishing, so a failed restore leaves the model unchanged.
- Requires a shared filesystem and exclusive access. Files use trusted Julia
  `Serialization`; checksums detect corruption, not malicious payloads. No
  schema migration or cross-version portability.

With `repartition = true` the destination may use a different rank count and
pencil layout. Saved rank boxes must form an exact Cartesian cover. Each
destination reads the overlapping files, copies the field overlap and keeps the
markers whose lower-cell anchor it now owns, in saved rank order. The restored
state is bitwise identical; later steps differ by roundoff. A file of size `B`
read by `m` destinations costs about `2mB` filesystem bytes; no fields or
particles move over MPI. Save to a new directory on the new layout.

## Tests and limits

`test/mpi/pencil_empic.jl` compares runs on 4 ranks with the serial model. They
cover each shape, both movers, fixed populations and common substeps. Another
process grid continues each run from its files and from the live model. Further
tests check that momenta of different ranks cancel exactly, that a substep which
fails undoes the earlier ones, and that a refused call changes nothing on any
rank. `test/mpi/pencil_checkpoint.jl` tests damaged files and interrupted saves.

Per-species schedules, relativistic collisions, nonperiodic fields
and GPU execution remain outside this model.
