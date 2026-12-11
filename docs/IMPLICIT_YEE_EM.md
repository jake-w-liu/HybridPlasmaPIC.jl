# Compatible periodic Yee implicit electromagnetic PIC

`ImplicitYeeEMPICStepper` is a synchronous, serial CPU midpoint PIC on a
periodic Yee grid in 1D3V, 2D3V or 3D3V. The orbit-averaged current and the
electric gather use the same exact rational cloud coefficients, so the
particle work and the grid-current work pair term by term. Kinematics are
nonrelativistic by default; an optional relativistic mode stores proper
velocity.

## Supported model and use

```julia
g = YeeGrid((32,), (1.0,); boundaries = (:periodic,))
state = ImplicitYeeEMPICStepper(g, species;
    shape = YeeTriangularCloud(physical_half_width), c = light_speed)
# Set finite state.fields.E/B and synchronous particles, then:
init!(state, species)
step!(state, species, dt)
diag = implicit_yee_em_diagnostics(state, species)
save_checkpoint("state.chk", state, species)
load_checkpoint!(state, species, "state.chk")
archive_run("state.run", state, species; rng_seed = provenance_seed)
load_archive!(state, species, "state.run")
```

Keywords: `shape` (required), `c = 1`,
`kinematics = :nonrelativistic | :relativistic`, `background_charge = 0`,
`max_orbit_segments` (2D/3D only, default 4096), `constraint_rtol = 256eps(T)`,
`constraint_atol = 0`, `preconditioner = :identity | :vacuum_maxwell`, and
the shared solver controls listed [below](#actual-coupled-equations).

Requirements, all geometries:

- An all-periodic grid, Float32/64 with nearest rounding and gradual underflow.
- Ordinary Vector-backed, ordered mobile populations; finite signed `q`,
  positive `m`, nonnegative weights. Empty populations are allowed (vacuum).
- Exact neutrality, including any fixed background (below).
- Positions in `[0, P)` and cloud half-width `0 < a <= P` on every axis, where
  `P = n*Q(dx)` is the exact cell period. One `YeeTriangularCloud` applies
  the same physical half-width to all axes. In 2D and 3D, a tuple of
  clouds can set each half-width independently in grid-axis order.
  Each width retains its own Float32 or Float64 precision.
- In 1D, `Bx` must be exactly constant (it may be nonzero). Both transverse
  polarizations evolve.

Normalization is `epsilon0 = 1`, `mu0 = 1/c²`. Even grids are supported; the
staggered derivative has only a DC nullspace. There is no Nyquist suppression
or current projection.

**Cell period.** Every operator uses the stored spacing, so the represented
period is `P = n*Q(dx)`, which can differ from the stored length `L`. `P`
replaces `L` in position admission, the lift, the periodized cloud, the
uniform background integral and the path-error bound. A lifted endpoint is
`ideal - k*P` with `k = floor(ideal/P)`, rounded once. For example, a Float32
grid with `L=1`, `n=3` has `P = 1 + 2^-25`, so stored `x = 1f0` is admitted.

**Wide clouds.** Half-widths up to one period are admitted (a support and
cost policy, not a physical limit). The 1D basis sums images `x + k*P` for
`|k| <= ceil((a+dx)/P)`; the 2D/3D tensor stencils fold each axis's support
indices modulo its cell count. Grids with `Q(L) == P` and `a <= P/2`
on every axis keep their original geometry tags. Extended grids record
`:periodic_folded_cloud_cell_tiling_v1`,
`:periodic_planar_tensor_cell_tiling_v1` or
`:periodic_3d_tensor_cell_tiling_v1`.

**Fixed background charge.** `background_charge` is a fixed signed charge
density: either a uniform finite scalar (integer, rational or float) or an
ordinary grid-precision array with one density per nodal dual cell. With
`ΔV = prod(dx)`, its exact integral is `ΔV*sum(background_charge)` (array) or
`prod(P)*background_charge` (scalar), and neutrality requires it to cancel the
exact sum of mobile `q*w`. Gauss uses the full source; continuity cancels the
fixed term exactly; only mobile markers carry current and electric work.

Population identity, order and `q/m` bind at construction; `init!` and
restore bind counts, weights and provenance. One caller at a time per
instance; reentry is rejected.

All `x`, `v`, `E`, `B` are synchronized at integer time. `dt = 0` is a
validated no-op; positive `dt` must advance the stored clock. Variable later
steps need no recentering, but no variable-step accuracy is implied. The
stored current is interval data with a nominal half-step offset.

## Actual coupled equations

Every nonlinear trial rebuilds the endpoint-average velocity, lifted and
wrapped positions, periodized charge, and orbit-averaged current and gather
from the same particle and field unknowns. In 1D the path keeps its signed
winding: each complete period contributes an exact uniform term, and the
remaining sub-period segment uses the cloud primitives normalized by the full
signed displacement. A zero path uses the stationary basis. Curved-orbit
integration and particle subcycling are not implemented; choose `dt` to
resolve the particle and field motion.

The longitudinal electric basis is the path average of `dx*g_e`; transverse
components use the nodal cloud average. The same coefficients deposit current
with each particle's charge, weight and endpoint-average velocity. Charges are
exact `Rational{BigInt}` nodal values. The Lorentz midpoint residual and Yee
curls stay rational until the residual completes; there is no rounded
predictor or post-solve projection.

In 1D the published endpoint `Ex` is rebuilt inside every residual from the
exact endpoint charge and the solved mean by a cyclic prefix, enforcing
endpoint Gauss up to `Ex` storage rounding. The published longitudinal Ampère
residual is, in exact arithmetic,

```text
r = P*a + S*(C - G0) + eta
```

where `a` is the unknown-field Ampère row, `P` its DC projection, `S` the
zero-mean cyclic primitive, `C` the continuity defect, `G0` the old Gauss
defect and `eta` the final `Ex` storage error. Solver tolerance controls only
the first term. The report's `exact_residuals` gate the solver rows;
`exact_electric_residual` and `field_residual_work` use the published field.

The shared bounded Newton / forward-difference Jv / restarted GMRES /
backtracking solver uses `nonlinear_rtol = sqrt(eps(T))`,
`nonlinear_atol = 64eps(T)`, `max_newton = 20`, `max_linear = 200`,
`memory = 20`, `max_backtrack = 12` and `max_jv_shrink = 8`. Three block
scales stay fixed per solve, and the exact solver-row norms are also gated so
a residual that rounds to zero cannot pass. Exhaustion rejects the step
without a smaller-step retry.

### Vacuum Maxwell right preconditioning

Choose `preconditioner=:vacuum_maxwell` to invert the frozen-source field
block in the normalized Newton correction. The particle correction keeps
its original identity action. For a Fourier bin `θ_d = 2πm_d/n_d`, the
forward/backward difference symbols are
`d⁺_d = (exp(iθ_d)-1)/dx_d` and `d⁻_d = -conj(d⁺_d)`. All even-axis
Nyquist rows retain their staggered difference.

At a nonzero bin the successive-axis prefix conditions the electric and
magnetic corrections through the first nonzero axis. The resulting
projections enforce backward electric and forward magnetic divergence at
fixed endpoint charge. Curl maps land in those respective ranges. The
transverse vacuum solve uses `1/(1 + (dt*c/2)^2*sum(abs2,d⁺))`; the two
curl couplings use the stored electric and magnetic scales from the
Newton normalization. The zero bin passes through. In 1D the longitudinal
electric direction passes through and the solve handles both transverse
polarizations.

Single-threaded FFT plans and per-mode coefficients are private workspace.
Setup uses the step duration and scales before the first GMRES call. The
original nonlinear residual, exact residual gates, linear acceptance
and iteration budgets still decide publication. The identity policy is
the default.

Qualification should compare the inverse against a direct conditioned
vacuum block on unequal-spaced 2D/3D grids, and against both 1D Nyquist
polarizations. Compare setup and solve costs at the same accepted residual,
including rejections and raw/archive continuation.

## Planar periodic geometry

```julia
g = YeeGrid((16, 8), (1.0, 4.0); boundaries = (:periodic, :periodic))
state = ImplicitYeeEMPICStepper(g, species;
    shape = (YeeTriangularCloud(0.125), YeeTriangularCloud(2.0)),
    c = light_speed,
    max_orbit_segments = 4096)
```

Per axis, `S` is the convolved nodal hat and `G` the edge integral of the
triangular density. Endpoint charge uses `Sx*Sy`; the electric orbit bases
for x, y, z are `Gx*Sy`, `Sx*Gy`, `Sx*Sy`; the magnetic bases are `Sx*Gy`,
`Gx*Sy`, `Gx*Gy`. Current scatters `q*w*V/area` times the gather
coefficients, and differentiating the charge basis along the path gives the
backward incidence of the edge basis (discrete continuity).

The orbit integrator splits the straight lifted path at both axes' cloud
knots using each axis's own half-width. It integrates each polynomial segment
exactly using the same factors in endpoint charge, current and gather.
`max_orbit_segments` bounds segments per particle per residual. Exceeding
it rejects the trial. The bound is part of the restart configuration.

The tensor solver reuses its per-axis stencil vectors, exact geometry and
knot workspace across residual evaluations and restart charge checks. Each
moving axis contributes up to three ordered crossing streams. Their merge
coalesces exact ties before counting segments and retains at most
`max_orbit_segments + 1` distinct knot values, including both endpoints.

Initialization conditions `E` on the deposited charge and checks the seeded
magnetic forward divergence. Each trial conditions the electric and magnetic
endpoint cochains (exact prefix construction, rounded once) before the
midpoint curl and force. Acceptance gates both the unknown rows and the
represented Ampère and Faraday rows; source constraints and magnetic
divergence (`magnetic_gauss` in diagnostics) use the constraint tolerance.

## Three-dimensional periodic geometry

```julia
g = YeeGrid((16, 8, 8), (1.0, 1.0, 2.0);
    boundaries = (:periodic, :periodic, :periodic))
state = ImplicitYeeEMPICStepper(g, species;
    shape = YeeTriangularCloud(physical_half_width), c = light_speed,
    max_orbit_segments = 4096)
```

Endpoint charge uses `Sx*Sy*Sz`; the x electric edge uses `Gx*Sy*Sz` and the
x magnetic face `Sx*Gy*Gz`, with y and z by rotation. The orbit quadrature
splits at the union of all three axes' knots. On each segment the electric
and magnetic products have degree at most eight and seven; a nine-point
rational Newton–Cotes rule integrates them exactly. The field conditioning
decomposes the divergence correction into zero-mean line remainders and
successive axis means, as in 2D. Publication uses the same Gauss, continuity
and work checks.

## Charge, work and diagnostics

In 1D, initialization deposits exact neutral charge and sets `Ex` by a cyclic
prefix, keeping its seeded mean and the transverse seeds. Continuity error is
the coordinate-rounding contribution plus final-current rounding. Continuity
and Gauss are gated by `constraint_rtol`/`constraint_atol`.

`CompatibleYeeSolveReport` keeps exact residuals, constraints, path/current
bounds, counts and four signed work terms that sum to the endpoint energy
change:

- `ΔK` minus particle electric work (Lorentz residual work);
- particle minus unrounded grid-current work;
- unrounded minus stored grid-current work (current rounding);
- `ΔU` plus stored grid-current work (field residual and curl-adjoint work).

The exact midpoint/compatible-basis algebra conserves energy and charge when
solved exactly; the stored residuals stay visible. The design follows the
same-current/electric-shape requirement of
[Angus et al. (2023), eqs. 9–11, 18–24](https://debog.github.io/Files/2023_Angus_EtAl_JCP.pdf),
with a physical-width cloud instead of that paper's CC1.

`implicit_yee_em_diagnostics` returns kinetic, field and total energy,
particle momentum, exact source and Gauss values, and the last report. With a
background it adds `background_charge` and `mobile_charge`; in 2D/3D it adds
`magnetic_gauss`. There is no exact momentum theorem and no claim of
large-step stability or time accuracy.

## Relativistic discrete-gradient motion

```julia
state = ImplicitYeeEMPICStepper(g, species;
    shape = YeeTriangularCloud(physical_half_width),
    c = light_speed, kinematics = :relativistic)
```

Each `ParticleSet.v` slot holds proper velocity `u = p/m`. Initialize with
`u = v/sqrt(1 - |v|²/c²)` and recover `v = u/sqrt(1 + |u|²/c²)`.

With `γᵢ = sqrt(1 + |uᵢ|²/c²)` at the two endpoints, the discrete work
gradient is

```text
V = (u₀ + u₁)/(γ₀ + γ₁),   m V·(u₁ - u₀) = m c² (γ₁ - γ₀)
```

and proper velocity advances with `q(Ē + V×B̄)/m`. Path, current and both
gathers use the same `V`. The square roots are enclosed by exact dyadic
bounds (integer square root, twice the significand width); the executed
velocity is `Rlo*(u₀+u₁)` with `Rlo` the downward reciprocal bound, so its
speed stays below `c`. The report wraps the common solve in
`last_report.solve` and adds `kinetic_change_error_bound`, the sum over
particles of `|m*w*(|u₁|²-|u₀|²)|*(Rhi-Rlo)`. Diagnostics add exact
`kinetic_bounds` and `total_bounds`.

## Publication and persistence

Each operation validates storage, sources and boundaries, solves and gates in
private scratch, and publishes once. An expected rejection preserves fields,
particles, sources, clock and report.

Integrator `:implicit_periodic_yee_cloud_midpoint`:

| Geometry and kinematics | Base | With background | Cell-tiled or wide cloud (without / with background) |
|---|---:|---:|---:|
| 1D nonrelativistic | 2 | 6 | 10 / 14 |
| 1D relativistic | 3 | 7 | 11 / 15 |
| 2D, either kinematics | 4 | 8 | 12 / 16 |
| 3D, either kinematics | 5 | 9 | 13 / 17 |
| 2D, per-axis clouds | 20 | 24 | 28 / 32 |
| 3D, per-axis clouds | 21 | 25 | 29 / 33 |

A nonzero background adds 4 to the schema. A grid with `Q(L) != P` or
`a > P/2` on any axis adds 8.
Restore accepts legacy schema 1 for the matching 1D nonrelativistic base
configuration with the original short-path policy. Its next checkpoint
uses schema 2.

An explicit cloud tuple adds 16 to the corresponding 2D or 3D schema. Restore
requires the same tuple of original half-width types and values in axis order.
A scalar cloud keeps its original schema and configuration, including when an
explicit tuple would give it the same physical widths.

The vacuum Maxwell policy adds 32 to the corresponding schema and saves
the solver policy in configuration. Reconstructed plans and symbols
belong to the destination workspace, and each positive step builds its
own normalized coefficients.

The payload stores all six fields, the three interval currents, the exact old
and new charges, ordered particles, the original width types and values, fixed
geometry/physics/solver policies, clock, history and report. Background
schemas store the uniform density as exact numerator/denominator strings or
the nodal profile as little-endian IEEE bytes; the destination must match
exactly. Restore redeposits charge in scratch (with the background) and runs
the continuity and Gauss checks, then publishes the recorded fields verbatim
without a solve. Relativistic restore also checks the kinetic interval and
requires the matching kinematics. There is no RNG; the archive seed is
provenance. Raw checkpoints are written atomically; archives carry the run
container checksum.

Not supported: bounded walls, collisions, schedules, distributed or device
execution.

## Tests

- `test/test_implicit_yee_em.jl` (1D): analytic DC response, nonuniform
  published `Ex` on odd and even grids, constraint and work receipts,
  persistence, failure preservation, constructor guards, diagnostics.
- `test/test_implicit_yee_transverse.jl` (1D): an independent four-cell vacuum
  Maxwell Cayley map with both polarizations and the Yee Nyquist mode, and a
  magnetized two-population cold-plasma midpoint map with unequal `q/m`.
- `test/test_implicit_yee_cell_tiling.jl`: seam lifts against `P`, a vacuum
  Cayley map on an inexactly tiled grid, wide-cloud partition of unity and
  deposits against an independent image sum, a uniform background, planar
  persistence, and exact tilings keeping schema 2.

No regression exercises relativistic kinematics or 3D, and 2D appears only in
the cell-tiling persistence case. Order, dispersion, nonuniform transverse
transport and resource use are unmeasured.
