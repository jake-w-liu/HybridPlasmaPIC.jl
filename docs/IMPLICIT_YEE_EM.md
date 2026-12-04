# Compatible periodic Yee implicit electromagnetic PIC

`ImplicitYeeEMPICStepper` implements synchronous CPU midpoint PIC in 1D3V, 2D3V, and 3D3V.
Its orbit-averaged current and electric gather consume the same original
rational cloud coefficients. The default uses nonrelativistic kinematics.
An optional relativistic mode stores synchronized proper velocity. Numerical,
compiler and restart regressions registered at main `9b4d363` passed the
[26-job CI run](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/41813949753).
The independent transverse references subsequently passed on minimum/latest
Julia at `62f985f` in [run 42552199520](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/42552199520),
with 366 assertions per job, including 38 new transverse checks. The 2D and 3D
extensions await separate numerical, restart, compiler, and resource acceptance.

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

All geometries require Float32/64 nearest rounding with gradual underflow,
ordinary Vector-backed ordered mobile populations, finite signed q, positive m,
nonnegative weights and exact physical neutrality. Empty populations and typed
empty collections support vacuum. Normalization is epsilon0=1, mu0=1/c².

Set `background_charge` to a fixed signed charge density. A uniform scalar
uses its original finite integer, rational or floating value. An ordinary
array of the grid's precision and shape supplies one density per periodic
nodal dual cell in the same order as the charge array. The stepper owns
the supplied profile independently of the input array.

Let `ΔV = prod(dx)`. The extensive background charge at node `i` is
`ΔV * background_charge[i]`, with the same density at every node in the
uniform case. The exact integral is `ΔV * sum(background_charge)` for the
profile and `prod(P) * background_charge` for the scalar, with the cell
period `P` defined below. Admission
requires that integral and the exact sum of mobile `q*w` cancel. Both
charge snapshots include the same background loads, so the fixed term
cancels exactly in continuity. Gauss uses the full source. Only mobile
markers enter the trajectory current and paired electric work.
For an active background, diagnostics give `background_charge` and
`mobile_charge` as separate exact totals.
In 1D, both transverse polarizations evolve. Bx must be exactly constant and may be
nonzero. Its stored entries, including signed zeros, copy unchanged.

Every exact operator uses the stored spacing, so the represented periodic
system has the exact cell period `P = n*Q(dx)` on each axis. `P` replaces the
rounded label `L` in position admission, the lift, the periodized cloud, the
uniform background integral and the path-error bound. Positions must lie in
`[0,P)`. When `Q(L)==P`, `P` equals `L` and the lift is the canonical periodic
lift. Otherwise each represented endpoint is `ideal - k*P` for `k = floor(ideal/P)`,
rounded once. A rounded value at or above `P` stores zero on the next winding.
For example, a Float32 grid with `L=1` and `n=3` has `P=1+2^-25`, so a stored
`x=1f0` is admitted. The Float64 grid has `P=1-2^-54`.

The original cloud half-width must satisfy `0<a<=P` on each axis. This bound
is a cost and support policy, not a physical limit: the support covers at most
two periods. The 1D basis sums images `x+k*P` for `|k| <= ceil((a+dx)/P)`.
This is one image on each side when `a<=P/2`, and at most two otherwise.
The tensor stencils of 2D and 3D fold every support index modulo `n`, so
repeated nodes accumulate. Exactly tiled grids with `a<=P/2` keep their
original geometry symbols. Other grids record
`:periodic_folded_cloud_cell_tiling_v1`, `:periodic_planar_tensor_cell_tiling_v1`
or `:periodic_3d_tensor_cell_tiling_v1`. The stored `n`, `L`, `dx` and width
determine `P` and the image count.
The closed PEC shape and coupling APIs own the separate plate-tail policy.
Even grids are supported: the staggered derivative has only a DC nullspace.
There is no spectral Nyquist suppression or current projection.

Population identity/order and original q/m bind at construction; init/restore
bind counts, weights and provenance. External source changes require a
consistent initialized field/source boundary; no injection-current or external
work owner is supplied. One instance/population/grid permits one nonreentrant
caller. Custom setter failures, OS protection changes and concurrent mutation
are outside the ordinary-storage publication contract.

All physical x/v/E/B are synchronized at integer time. Original zero dt is a
validated no-op; positive dt uses the canonical resolved floor, must survive
conversion and must advance the stored clock. Different later positive steps
need no leapfrog recentering, without implying arbitrary variable-step accuracy
or stability. Actual current is interval data with a nominal half-step offset.
No timestamp is reconstructed by subtracting dt from rounded time.

## Actual coupled equations

Every nonlinear trial rebuilds exact endpoint-average velocity, lifted and wrapped
positions, periodized charge, and orbit-averaged current and gather from the same
particle and field unknowns. The rest of this section details the 1D rows. The represented path retains its signed winding.
Each complete period contributes an exact uniform term, using the period
integrals `dx` for a nodal basis and 1 for an edge basis. A remaining segment
shorter than one period uses the same cloud primitives and is normalized by
the entire signed displacement. The complete-period contribution also
applies to both transverse currents and gathers. The number of windings
does not set the number of quadrature segments. A zero represented path
uses the analytic stationary basis, and unresolved displacement remains in
the recorded path residual. Curved-orbit integration and subcycling remain open.
Full windings leave the nonlinear, range and constraint admission gates in
force. Choose a timestep that resolves the intended particle and field motion.

The longitudinal electric basis is the path average of `dx*g_e`; transverse
components use the nodal cloud average. Those identical coefficients deposit
current with original charge/weight and endpoint-average velocity. The complete
signed current rounds once per public entry. Charge snapshots are exact
`Rational{BigInt}` extensive nodal charges. Required final current must fit grid
precision; a more general cancellation with a field update is outside this
stored-current contract. Required normalized residuals must also round finite;
a different algebraic solver reformulation could admit a wider range.

The full Lorentz midpoint residual reuses canonical original-Q Lorentz increment
parts; this is not an Euler advance. Mean fields, factors and canonical forward/
backward Yee curl expressions remain rational through residual completion. Bx
has no 1D Maxwell update. No separately rounded gather/mean/curl or frozen field
predictor supplies the force, and no post-solve correction projects fields.

Inside every residual the published endpoint Ex is rebuilt from the exact
endpoint charge and the trial's solved mean by the same cyclic prefix used at
initialization. Its actual midpoint follows from the old and published values.
The electric Newton rows still use the unknown field. The report's
`exact_residuals` gate those solver rows; the stored per-node
`exact_electric_residual` and report `field_residual_work` use the published field.
Reconstruction separately enforces endpoint Gauss up to Ex-storage rounding.

The published longitudinal Ampere residual need not fit the nonlinear tolerance.
In exact stored-operand arithmetic it is `r = P*a + S*(C-G0) + eta`: `a` is the
unknown-field Ampere row, `P` its constant/DC projection, `S` the zero-mean cyclic
primitive, `C` the continuity defect, `G0` the old Gauss defect, and `eta` the final
Ex-storage error. After fixed electric normalization, solver-row tolerance controls only the first
term; the separately admitted source and storage terms also contribute. The final store
need not preserve the intended Ex mean exactly. Physical constraint gates and
actual residual-work receipts remain separate; no stronger published-row norm
or exact physical-equation guarantee is implied by solver convergence.

The shared bounded Newton/forward-Jv/restarted-GMRES/Armijo owner retains its
actual action and fresh-final gates. Defaults are nonlinear_rtol=sqrt(eps(T)),
nonlinear_atol=64eps(T), max_newton=20, max_linear=200, memory=20,
max_backtrack=12 and max_jv_shrink=8. Three scales stay fixed during the solve.
The family also gates the original exact solver-row norms; a residual rounded
to zero cannot certify an out-of-budget equation. Only owned trial-domain errors
allow existing bounded shrink; other errors rethrow. Exhaustion rejects the
whole operation, without a smaller-step retry.

## Planar periodic geometry

Use a two-axis grid and ordinary `ParticleSet{2,T}` populations. Both velocity
kinematics support all three velocity and field components.

```julia
g = YeeGrid((16, 8), (1.0, 1.0); boundaries = (:periodic, :periodic))
state = ImplicitYeeEMPICStepper(g, species;
    shape = YeeTriangularCloud(physical_half_width), c = light_speed,
    max_orbit_segments = 4096)
```

For each axis, `S` is the convolved nodal hat and `G` is the integral of the
triangular density over an edge interval. The endpoint charge uses `Sx*Sy`.
The electric orbit bases for x, y and z are respectively `Gx*Sy`, `Sx*Gy`,
and `Sx*Sy`. The magnetic bases are `Sx*Gy`, `Gx*Sy`, and `Gx*Gy`.
The source scatters `q*w*V/area` times the same coefficients used for the electric
gather. Differentiating the endpoint charge basis along each lifted path gives
the negative backward incidence of the corresponding edge basis. The cell area
weights current work, and the same path-rounding and stored-current error bounds
add the two incident axis contributions per node.

The orbit integrator splits the straight lifted path at both axes' cloud knots.
It exactly integrates each polynomial segment with rational weights. Wrapped
support images fold into the same periodic coefficients. A stationary path
uses one sample. The integer `max_orbit_segments` bounds the number of distinct
segments per particle per residual, including diagonal paths and windings.
Trials beyond the bound follow the existing bounded shrink and rejection rules.
The bound is part of the fixed restart configuration.

Initialization conditions the electric field on deposited charge and checks the
seeded magnetic field's forward divergence. During every nonlinear trial, the
electric and magnetic endpoint cochains are conditioned before midpoint curl
and force evaluation. The periodic prefix construction retains the x-row means
of each first component and the global mean and zero-x-mean row parts of each
second component in exact arithmetic. The third components pass through.
Each complete reconstructed entry rounds to storage precision. The projection
leaves any exact Gauss-compatible field unchanged before rounding. The solve
retains all six unknown field rows. Final acceptance gates both the unknown
rows and the actual represented Ampère and Faraday rows against the same
nonlinear tolerance. The source constraints and magnetic divergence have a
separate tolerance. Diagnostics expose the latter as `magnetic_gauss` and use
it to check stored boundary data on ready use and restore.

## Three-dimensional periodic geometry

Use a three-axis grid and ordinary `ParticleSet{3,T}` populations with either
kinematics policy.

```julia
g = YeeGrid((16, 8, 8), (1.0, 1.0, 2.0);
    boundaries = (:periodic, :periodic, :periodic))
state = ImplicitYeeEMPICStepper(g, species;
    shape = YeeTriangularCloud(physical_half_width), c = light_speed,
    max_orbit_segments = 4096)
```

The endpoint charge uses the three nodal factors `Sx*Sy*Sz`. The x electric
edge uses `Gx*Sy*Sz`, and the x magnetic face uses `Sx*Gy*Gz`. The y and z
bases follow by rotating the axes. The current and electric gather use each
same orbit coefficient, with current scaled by `q*w*V` divided by cell volume.
Continuity uses backward differences with each edge's face area. Evaluating
the endpoint cloud change on the lifted path gives the same incidence term
with the represented displacement. The report bounds the difference from
`dt*V` and the error from rounding the stored current.

The orbit quadrature splits at the union of all three axes' knots, including
crossings after periodic wrapping. On each segment a nodal factor has degree
at most three and an edge factor at most two. With three moving axes the
electric and magnetic products have degrees at most eight and seven. The
nine-point rational Newton–Cotes rule integrates through degree nine. Its
signed weights remain in current and gather. The coordinate-rounding bound
uses their absolute contributions. Paths with fewer moving axes use the
same quadrature rules as in 2D, including the single stationary sample.
The segment limit applies across the combined knot sequence.

For both 2D and 3D, project the trial field by decomposing the required
divergence correction into zero-mean line remainders and successive axis
means. A centered cyclic prefix solves each remainder, and its correction
broadcasts across the earlier axes. In 3D the final prefix consumes the xy
plane averages along z. Each correction preserves the corresponding
component's mean along its active axis. Electric backward and magnetic
forward divergence use their own prefix orientation. The projected endpoint
cochains supply the midpoint fields during the solve. Publication retains the
same original-row, Gauss, continuity and work checks as in 2D.

## Charge, work and diagnostics

In 1D, initialization deposits exact neutral charge and initializes Ex by a cyclic
prefix while retaining its seeded mean. It preserves transverse seeds and
rejects inadmissible Bx. There are no free plates or imposed longitudinal voltage.
For the actual represented path, continuity error is the sum of the explicit
coordinate-rounding contribution and final-current rounding. Actual continuity
and Gauss are separately gated; defaults are constraint_rtol=256eps(T),
constraint_atol=0. The derived bound does not relax this physical constraint gate.

`CompatibleYeeSolveReport` retains exact residuals, constraints, path/current
bounds, counts and signed work. Its four work terms sum to the complete physical
endpoint energy change:

- DeltaK minus particle electric work, equal to actual Lorentz residual work.
- Particle minus unrounded grid-current work, computed from the paired owners.
- Unrounded minus stored grid-current work, exposing current rounding.
- DeltaU plus stored grid-current work, exposing field residual work and the
  computed periodic curl-adjoint contribution.

No term is filled with a fake zero. Exact midpoint/compatible-basis algebra has
an energy/charge law when its equations and kinematics are solved exactly;
actual stored residuals remain visible. This family removes the spectral
current-correction work mismatch of `ImplicitEMPICStepper`; it does not relabel
that earlier method or inherit its payload meaning. The design follows the
same-current/electric-shape requirement in
[Angus et al. (2023), equations9–11/18–24](https://debog.github.io/Files/2023_Angus_EtAl_JCP.pdf),
with a separately specified physical-width cloud rather than that paper's CC1.

Diagnostics expose physical K/U/H and particle momentum, exact source/Gauss and
the detached last report. Complete signed energies use original stored operands;
true displayed overflow is Inf. There is no exact momentum theorem, universal
large-step stability, time-accuracy or measured efficiency claim.

## Relativistic discrete-gradient motion

Select `kinematics=:relativistic` when creating the model:

```julia
state = ImplicitYeeEMPICStepper(g, species;
    shape = YeeTriangularCloud(physical_half_width),
    c = light_speed, kinematics = :relativistic)
```

In this mode each `ParticleSet.v` slot holds the corresponding component of
proper velocity `u = p/m` at the same stored time as position and the fields.
For a particle with coordinate velocity `v`, initialize
`u = v/sqrt(1 - dot(v,v)/c^2)`. Recover coordinate velocity as
`u/sqrt(1 + dot(u,u)/c^2)`. Momentum diagnostics use the original mass,
weight and stored `u`.

Let `γᵢ = sqrt(1 + |uᵢ|²/c²)` at the two endpoints. The physical
discrete work gradient is `V = (u₀+u₁)/(γ₀+γ₁)`. It satisfies
`m V·(u₁-u₀) = m c²(γ₁-γ₀)`. The coupled equation advances proper
velocity with `q(Ē + V×B̄)/m`. Each nonlinear trial recomputes the
represented straight path, current and both gathers with the same `V`
and then rebuilds the full particle and field residuals.

For the executed map the solver encloses each square root with exact rational
dyadic bounds via integer square root. The local lattice uses twice the
floating significand width and has no dependence on an ambient BigFloat
precision. Let `Rlo` be the downward dyadic bound on the reciprocal of
the sum of the upper gamma bounds. The executed velocity is
`Rlo*(u₀+u₁)`. Its speed remains strictly below `c`, since each physical
`γᵢ` exceeds `|uᵢ|/c`. The same multiplier gives the complete signed
kinetic-change estimate and preserves the particle residual-work identity.
Using a dyadic reciprocal avoids introducing unrelated gamma denominators
across the marker sums.

The relativistic report wraps the common solve in `last_report.solve`.
Let `Rhi` be the corresponding upward dyadic reciprocal bound from the sum
of the lower gamma bounds. For `D=m*w*(|u₁|²-|u₀|²)`, the per-particle
kinetic-change error is bounded by `abs(D)*(Rhi-Rlo)`.
`kinetic_change_error_bound` sums these terms. It also bounds the error
from the root enclosure in the signed total energy change, because field
energy is evaluated exactly on the stored cochains. The separately
computed `kinetic_before` and `kinetic_after` intervals use the stable
endpoint energy `m*w*|u|²/(1+γ)` with both reciprocals rounded outward
on dyadic lattices. Diagnostics expose exact
`kinetic_bounds` and `total_bounds`; the displayed values round the
midpoints of their enclosures. Nonlinear, charge, path, and stored-current
work defects remain visible in the common solve report.

## Publication and persistence

Every operation validates storage/source/boundary, resets private scratch,
solves/rebuilds/gates all physical data and prepares report, replacements and
capacity before one public commit. Expected rejection preserves physical fields,
particles, source snapshots/bindings, clock and report. Field/current/charge
array and ParticleSet identities remain; particle leaves may be replaced.

Schema 2 of `:implicit_periodic_yee_cloud_midpoint` stores all six fields,
three interval currents, exact old/new charges, ordered particles/provenance,
original width TYPE/value, fixed geometry/physics/solver policies, actual
synchronous clock/history and report. Count0 requires zero current/equal sources,
zero history and no report. Advanced history requires `0<last_dt<=time`.
There is no RNG, and the archive seed is provenance. Raw checkpoints
are atomic without a separate checksum; run-container4 verifies archive checksum.

Restore validates original links before whole-graph detachment and revalidates
all incoming source/field/phase/report data. It prepares resized replacements,
bindings and solver capacity before publication. Old destination physical,
count/qm/source/history/report values may be stale; storage, owners and fixed
configuration still match. Fields/current/exact sources copy verbatim, with no
public redeposition, projection, priming or nonlinear solve. Valid schema 1
records require their original short-path policy and restore verbatim.
Subsequent steps use the expanded path rule, and subsequent saves write
schema 2. Existing sub-period trajectories use the original path integral.
Past report checks do not replay particle trajectories.

Relativistic checkpoints use schema 3. Their fixed policy binds the proper
velocity coordinate and its work gradient. Restore checks the final kinetic
interval against the saved proper momenta, the scoped report identities, and
the existing charge and field boundary. The destination must use the matching
kinematic policy. Schemas 1 and 2 retain their nonrelativistic phase.

Planar checkpoints use schema 4. The configuration binds the planar basis and
segment policy. Fields, currents and charges retain both dimensions. Both
kinematics use schema 4, and restore requires the matching kinematic policy.

Three-dimensional checkpoints use schema 5 with a distinct tensor geometry and
orbit policy. They store three-dimensional fields, currents, and exact charges.
Schemas 1 through 4 retain their original dimensional and kinematic contracts.
Without a background or with zero density everywhere, the original schemas
1–5 apply. A nonzero fixed background uses schema 6 for nonrelativistic 1D,
7 for relativistic 1D, 8 for 2D and 9 for 3D. The fixed policy stores the
uniform density as exact numerator and denominator strings or the full
nodal profile as original little-endian IEEE bytes in grid order. The
destination must match that configuration exactly. Restore redeposits
incoming endpoint charge in scratch with the fixed load, then runs the
existing continuity, electric Gauss and magnetic Gauss checks before
publishing the recorded fields and source snapshots.

An inexactly tiled grid or a width above `P/2` adds 8 to these schemas,
giving schemas 10–17. No further state is stored. Schemas 1–9 keep their
configurations and remain readable unchanged.

Bounded walls, collisions, schedules and
distributed or device execution remain open. Relativistic numerical, restart,
compiler and complete-step resource acceptance is pending.

## Acceptance scope

The registered `test/test_implicit_yee_em.jl` regressions cover an analytic
longitudinal DC response, nonuniform published Ex on odd/even Float32/64 grids,
constraint/work receipts, persistence, failure preservation, constructor guards
and diagnostics. The green run above does not establish transverse physics:
those cases seed longitudinal electric fields and velocities.

`test/test_implicit_yee_transverse.jl` adds two independent Float32/64 references:
a four-cell vacuum Maxwell Cayley map assembled from cyclic Yee incidence,
including both polarizations and the true Yee Nyquist mode; and a magnetized,
exact-neutral two-population cold-plasma DC midpoint map with unequal original
q/m and stationary x. Their exact rational matrices use no production
residual/curl/current helper. They compare every physical endpoint, preserve
constant Bx and absent channels, and check the actual constraints/work receipts.
Both references are registered in full test group1 and the `implicit-yee-em`
focused GitHub selector. The recorded two-job run above passed both references
on Julia 1.12.7 and 1.13.3; every raw job log was checked against that revision.
Full exact-head CI remains required before later integrated main publication.

The 2D and 3D implementations require independent oblique Maxwell and particle
references, stationary and axis-aligned limits, signed wraps on every active
axis, continuity and both Gauss gates, complete work, rejection preservation,
and raw/archive split restarts in Float32 and Float64. The 3D references should
exercise a moving path with signed quadrature weights and all six field rows.

`test/test_implicit_yee_cell_tiling.jl` checks Float32/64 seam lifts against
the exact period, a vacuum Cayley map on an inexactly tiled three-cell grid,
exact uniform charge for a cloud wider than half a period, two-particle
deposits against an independent image-sum integral, and schemas 10, 12 and 14
through raw and archive restarts. Hosted acceptance of this file is pending.

Actual order/dispersion, nonuniform transverse transport, nonlinear conditioning
and complete-step resource acceptance remain open. Compiler/format and all
registered regression acceptance must be repeated on each integrated head;
past green CI is evidence only for its recorded revision and scope.
