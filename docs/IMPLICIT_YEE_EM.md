# Compatible implicit Yee electromagnetic PIC

`ImplicitYeeEMPICStepper` is a synchronous CPU midpoint PIC for periodic
Yee grids in 1D3V, 2D3V and 3D3V and homogeneous 1D3V PEC cavities,
including nonuniform axial spacing. The orbit-averaged current and the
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
For a 1D PEC cavity, select `particle_boundary=:reject` or
`:specular`. Periodic grids use `particle_boundary=:periodic`.

Periodic requirements:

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

Population identity, order and `q/m` bind at construction. Replacing
a population with [another object sharing its arrays](../benchmark/measurements/implicit_clouds_2026_12_29/owners/README.md)
invalidates that binding. `init!` and
restore bind counts, weights and provenance. One caller at a time per
instance; reentry is rejected.

All `x`, `v`, `E`, `B` are synchronized at integer time. `dt = 0` is a
validated no-op; positive `dt` must advance the stored clock. Variable later
steps need no recentering, but no variable-step accuracy is implied. The
stored current is interval data with a nominal half-step offset.

## One-dimensional PEC cavity

```julia
g = YeeGrid((32,), (1.0,); boundaries = (:pec,))
state = ImplicitYeeEMPICStepper(g, species;
    shape = YeeTriangularCloud(physical_half_width), c = light_speed,
    particle_boundary = :reject)
init!(state, species)
step!(state, species, dt)
plates = implicit_yee_em_diagnostics(state, species).surface_charge
```

The stored length and spacing satisfy `Q(L) = n*Q(dx)` exactly, with
`Q` denoting the stored value as a rational. A particle centre can start
or end at a plate. The exact straight midpoint trajectory must stay in
the closed interval `[0,L]` throughout each trial. A proposed crossing
fails the orbit domain check before any state is published. Markers carry
nonrelativistic velocity or relativistic proper velocity, and the solve uses
the identity preconditioner. `subcycles` can split the interval into
[several legs](#cavity-subcycles).

The cavity has `n` longitudinal electric edges, `n+1` charge nodes
and `n+1` entries per transverse electric component. Initial
tangential electric field vanishes at the plates. The normal magnetic
field vanishes everywhere as required by homogeneous PEC and
one-dimensional magnetic divergence. The transverse magnetic
components each have `n` face entries. Current and field storage
use those staggered lengths.

Endpoint charge uses the closed triangular cloud. Cloud tails that
extend beyond a plate go to its adjacent end node. Transverse
electric gather and current use the interior nodal hat integrals.
Longitudinal electric and transverse magnetic gathers use the
closed edge path integrals. For each longitudinal edge coefficient
`g_e`, the electric gather uses `dx*g_e` and the current uses
`q*w*Vx*g_e`. The closed extensive incidence of the normal current is
`[Jx[1], diff(Jx)..., -Jx[end]]`. Continuity uses all `n+1`
nodes and retains explicit bounds for endpoint-coordinate rounding
and current rounding. The PEC Stokes pairing cancels the two midpoint
curl work terms exactly, with zero Poynting flux on the plates.

The averages along a path need its reciprocal length `1/|travel|`. An exact
reciprocal has a different divisor for every marker, and an exact sum of such
currents would grow with the number of markers. The exact residual therefore
truncates the reciprocal to 128 bits. Deposit and gather of a marker share the
truncated value, so the work of the current still equals the work of the force
exactly. A path that ends exactly where its velocity leads keeps the exact
reciprocal for its longitudinal current, whose divisor then cancels, and its
charge is conserved exactly. On any other path the bound for the rounding of the
endpoint also covers the truncation. Uniform and [nonuniform](#nonuniform-one-dimensional-pec-cavity)
cavities use the same rule.

Initialization uses the seeded mean of `Ex`. The exact interior
Gauss prefix is rebuilt in every nonlinear residual using the trial
mean. The solved normal Ampère equation determines how that mean
evolves. The two derived conductor charges are
`(Ex[1]−charge[1], −Ex[end]−charge[end])`. Net deposited charge is
allowed because the conductor charges close the Gauss balance.
`surface_charge_change` reports the change over the completed
interval, and `conductor_charge_balance` gives the signed sum of both
plate charges and all deposited charge. At an exact solution with
an exactly represented orbit, each plate charge stays fixed
through an event-free step. The report retains residual and rounding
work at finite precision. A uniform or nodal `background_charge`
has half-cell weights at the two end nodes and full cell weights
elsewhere, and carries no current.

### Lossless specular plate contacts

```julia
state = ImplicitYeeEMPICStepper(g, species;
    shape = YeeTriangularCloud(physical_half_width), c = light_speed,
    particle_boundary = :specular, max_wall_contacts = 32)
init!(state, species)
step!(state, species, dt)
contact_work = implicit_yee_em_diagnostics(state, species).specular_wall
```

The nonlinear unknown is the endpoint velocity in an unfolded chart.
One midpoint velocity (or the existing relativistic discrete gradient)
defines the exact trial path before folding. Crossing each successive
multiple of the cavity length reverses the physical normal direction.
The path is integrated in order through both plates, with a per-marker
contact budget. An exact arrival at the closing time includes its
reflection. A centre opening on a plate with outward momentum must
have an immediate contact. Every accepted contact needs strictly
outward reconstructed incidence, and an exact terminal contact must
leave a strictly inward stored velocity. Failure of those gates
preserves the previous physical interval.

For normal parity `s = ±1` on a leg, the physical path velocity is
`(s*Vx,Vy,Vz)`. In unfolded coordinates the leg gathers
`(s*Ex,Ey,Ez)` and `(0,s*By,s*Bz)`. These transformed fields enter
the same Lorentz residual as the midpoint velocity. Current uses the
physical velocity and the exact fraction of the interval spent on
that leg. Thus every leg pairs particle electric work with its grid
current, including repeated plate crossings. Normal charge flux
telescopes across the folded legs. Their exact closing coordinate
is rounded only for the published particle and charge deposit, with
the resulting nodal defect bounded separately. A marker whose trial
has no contacts uses the original represented straight-leg pairing.

The mover reconstructs incident velocity or proper momentum by
integrating the chart Lorentz force up to each leg boundary. A plate
receives twice the signed incident weighted normal momentum. The
ledger counts contacts by plate and records the ordered population,
marker identity, contact fraction and incoming velocity or proper
velocity. The normal flip preserves kinetic energy, including the
relativistic mass shell. Its wall work is exactly zero. The reported
particle momentum change plus plate impulse equals the integrated
physical Lorentz impulse plus the represented nonlinear residual
impulse. The split resolves contacts of the discrete midpoint path
with one chart velocity. It is a midpoint approximation to physical
impact timing in varying fields.

### Cavity subcycles

Both plate policies accept the population counts described under
[particle orbit subcycling](#particle-orbit-subcycling). Every leg has its own
velocity unknown and mean velocity, and all legs share the macro midpoint
fields. The cavity carries each exact position between legs and between steps.
A position may rest on either plate, so it is not wrapped. With `:reject`, each
leg must end inside `[0,L]`.

With `:specular`, the velocity unknowns stay in the chart unfolded at the start of
the macro interval. A reflection therefore leaves the velocity chain continuous,
even when a contact moves from one leg to the next during the solve. The
physical normal velocity of a leg takes the sign set by all earlier contacts.
`max_wall_contacts` limits the contacts of one marker over the whole interval.
The ledger reports each contact's fraction of that interval. Contacts within a leg
alternate between the plates, but a later leg can return to the same plate. The
release and incidence gates apply at the start and end of every leg. Legs use exact
coordinates for charge and current, so their nodal balance has no coordinate
rounding. The step checks it exactly before the current is rounded.

## Nonuniform one-dimensional PEC cavity

Construct `NonuniformYeeGrid(nodes)` with a one-based Float32 or Float64
vector of at least three finite, strictly increasing nodes starting at
zero. The final coordinate sets the cavity length. The solver owns a
copy of those represented coordinates. Use `yee_coordinates` for field
initialization at the actual nodes and cell centers.

```julia
g = NonuniformYeeGrid([0.0, 0.125, 0.375, 0.625, 1.0])
state = ImplicitYeeEMPICStepper(g, species;
    shape=YeeTriangularCloud(0.06), c=light_speed, orbit_tiles=4)
init!(state, species)
step!(state, species, dt)
budget = implicit_yee_em_diagnostics(state, species)
```

The nonuniform branch uses velocity or proper velocity and the same fully
coupled Newton–GMRES solve with the identity preconditioner. With the default
`particle_boundary=:reject`, a trial centre crossing a plate fails before
publication. [Reflecting plates](#lossless-specular-plate-contacts) and
[subcycles](#cavity-subcycles) follow the same rules as on uniform cells. Retained field conditions are zero tangential
electric field at the plates and zero normal magnetic field throughout.
A uniform or nodal fixed charge density is optional.

For consecutive nodes `x_i` and `x_{i+1}`, let the cell width be
`h_i = x_{i+1}-x_i`. The nodal dual width is
`d_i = (h_{i-1}+h_i)/2` in the interior and half the single incident width
at a plate. The forward transverse curl divides the nodal differences
by `h_i`. The paired backward curl divides the cell differences by
`d_i`. The energy weights `Ex, By, Bz` by `h_i` and `Ey, Ez, Bx` by
`d_i` per unit transverse area. In the metric-weighted curl work, the
cell and nodal measures cancel the derivative denominators. The remaining
incidences transpose with zero PEC boundary flux. The longitudinal
Gauss reconstruction preserves the trial cell-length-weighted mean
of `Ex`. Ampère's equation advances that mean. Background charge uses
each node's actual dual width.

The same physical triangular cloud is integrated against the cell and
nodal basis on each unequal interval. If `A_i(x)` is the cell-averaged
cumulative cloud, then the interior nodal weight is
`A_{i-1}(x)-A_i(x)`. The first and last weights carry the clamped tails.
The orbit-averaged derivative of `A_i` gives the longitudinal current
coefficient. Its electric gather multiplies that coefficient by
`h_i`. Transverse current divides the orbit-averaged nodal weight by
`d_i` and the transverse gather keeps the nodal weight itself. These
are the same coefficients in scatter and gather, with exact charge,
continuity and work pairings before storage rounding. The report
separates kinematic coordinate rounding, current rounding and the
accepted nonlinear residual work.

`orbit_tiles` defaults to one. Multiple tiles partition charge and
current deposition across Julia CPU tasks with independent scratch
arrays. Each tile also gathers fields for its own disjoint marker
range. Exact tile sums combine in tile order. The field solve and
nonlinear iteration remain serial. Scratch use grows with the number
of tiles and mesh vertices. Reflecting or subcycled orbits couple serially and
require `orbit_tiles=1`. Periodic grids, higher-dimensional meshes and GPU
execution remain open.

## Actual coupled equations

Every nonlinear trial rebuilds the endpoint-average velocity, lifted and
wrapped positions, periodized charge, and orbit-averaged current and gather
from the same particle and field unknowns. In 1D the path keeps its signed
winding: each complete period contributes an exact uniform term, and the
remaining sub-period segment uses the cloud primitives normalized by the full
signed displacement. A zero path uses the stationary basis. Either kinematic
policy can divide an orbit into a chain of straight legs.

The longitudinal electric basis is the path average of `dx*g_e`; transverse
components use the nodal cloud average. The same coefficients deposit current
with each particle's charge, weight and endpoint-average velocity. Charges are
exact `Rational{BigInt}` nodal values. The Lorentz midpoint residual and Yee
curls stay rational until the residual completes; there is no post-solve
projection.

The iterations of the solver do not need exact numbers. They evaluate the same
formulas in double-doubles, which carry about 32 digits. The accepted solution
is then evaluated once more in exact numbers, and only that evaluation fills
the published state, the residuals of the report and its bounds. Exact numbers
also decide in the two cases where double-doubles may not suffice. If a trial
point seems to leave the domain of the model, for example by crossing a plate,
it is evaluated again exactly. If the solve fails, which happens for orbits too
short to be resolved with 32 digits, it is repeated in exact numbers only.

In 1D the published endpoint `Ex` is rebuilt inside every residual from the
exact endpoint charge and the solved mean by a cyclic prefix, enforcing
endpoint Gauss up to `Ex` storage rounding. The published longitudinal Ampère
residual is, in exact arithmetic,

```text
r = P*a + S*(C - G0) + eta
```

where `a` is the unknown-field Ampère row, `P` its DC projection, `S` the
zero-mean cyclic primitive, `C` the continuity defect, `G0` the old Gauss
defect and `eta` the final `Ex` storage error. Newton controls the first
term. Before publication, both the solver rows and the rows of the
conditioned fields must meet the same nonlinear tolerance. The report's
`exact_residuals` retain the greater normalized defect in each block.
`field_residual_work` uses the published fields.

For a single periodic orbit in 1D, earlier reports record only the
solver-row norms. Their checkpoints lack the opening fields needed
to recompute the full Ampère residual. Restore preserves the saved
report. The next positive step checks both sets of rows.

A zero-iteration report on a uniform periodic line also constrains its
saved current. No Newton update changed the electric unknown or magnetic
field. The absolute value of each raw row
`h (c² curl B − J)` must fit the recorded electric defect multiplied
by its block scale. The check applies to diagnostics, advances and
restores, including earlier reports. Continuity alone cannot detect a
changed transverse current on a line.
On a periodic line, a single orbit or a subcycled orbit accepted at the
initial iterate retains its opening kinetic energy and momentum. Each current component needs
motion of a weighted charge in that direction, even if another component
sets the maximum Ampère residual.

On a periodic tensor grid magnetic conditioning can change the
curl locally. Its sum still vanishes exactly in each component. If the
initial iterate passes without a Newton update, the raw electric field
is the opening field. On a mesh of N cells the recorded current then
satisfies `h |sum(Jc)| ≤ N scales[2] exact_residuals[2]` independently
in each direction. Each particle also keeps its opening velocity over
every leg. Kinetic energy and momentum cannot change, and a component
with no motion of weighted charge must vanish at every edge. Live
validation and restore check these conditions in both kinematic regimes.

The two Faraday rows differ by the change in B because the raw
magnetic iterate equals the opening field. For each field block set
δ to the product of its exact residual and scale. Then each component
of the midpoint B differs from its closing value by at most δB.
Each spatial difference in a curl uses two such samples. The raw
Ampère row therefore requires, at every edge in direction c,

```text
|h (light_speed² curl(B₁)ᶜ − Jᶜ)| ≤ δE + 2h light_speed² δB ∑_{d ≠ c} 1/dx[d].
```

The sum runs over spatial axes. For zero fields with zero recorded
residuals, the check rules out an alternating transverse current
even when its mean and divergence vanish and both signs of charge
are moving.

The shared bounded Newton / forward-difference Jv / restarted GMRES /
backtracking solver uses `nonlinear_rtol = sqrt(eps(T))`,
`nonlinear_atol = 64eps(T)`, `max_newton = 20`, `max_linear = 200`,
`memory = 20`, `max_backtrack = 12` and `max_jv_shrink = 8`. Its linear tolerance
[adapts to the last linearization](IMPLICIT_HYBRID.md#bounded-newton-and-gmres-policy). Three block
scales stay fixed per solve, and the exact solver-row norms are also gated so
a residual that rounds to zero cannot pass. Exhaustion rejects the step
without a smaller-step retry.

### Particle orbit subcycling

```julia
state = ImplicitYeeEMPICStepper(g, populations;
    shape = YeeTriangularCloud(half_width), subcycles = (4, 2))
```

Pass one power-of-two count for every population or a tuple in population
order. All counts equal to one use the single-orbit policy. With a count
`N_s`, population `s` has `N_s` consecutive velocity unknowns in the same
nonlinear solve. Each leg uses `τ_s = Q(dt)/N_s` and the mean of its two
velocity endpoints. All legs gather from the common conditioned macro
midpoint fields. Both the supplied and converted durations must satisfy
`dt ≥ 2 N_s floatmin(T)` so each particle half interval is resolved. The additional
unknowns and coupling evaluations scale with the scheduled particle count.

The model carries an exact wrapped position on each axis between legs and
between accepted steps. At the macro endpoint the public particle position
is its rounded periodic view. Charge, orbit gather and current use the exact
coordinates. Restart and ready admission verify the rounded view against the
carried position. In 2D and 3D each leg uses the tensor cloud's exact union-knot
quadrature on all moving axes. The configured `max_orbit_segments` applies to
each tensor leg. Each charged moving leg checks the signed balance between
its nodal charge difference and the incidence of its time-integrated current
at all touched nodes. The macro current uses the exact duration-weighted sum
of the leg currents, then rounds once to field precision. Its unrounded
nodal balance is also checked. The reported continuity defect accounts for
the stored current rounding.

Electric work is summed over all legs with their own duration and shares the
same gather factors as the macro current. The physical kinetic changes
telescope over the velocity chain. One fresh residual checks the accepted
leg and field unknowns, and the represented endpoint field residual and
signed work are checked before publication. A rejection leaves the exact
positions, public particles, fields, current and prior interval receipt
unchanged.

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

The tests apply the inverse to the solver's own vacuum Jacobian on 1D grids and on
unequal-spaced 2D and 3D grids, with every mode excited. They also compare linear
iterations with the identity policy for a plasma in which light crosses eight cells
per step. An independent port needed 15 iterations with the inverse and 127
without it. [Both checks passed](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/50472342788) at `276a01be`. The
[timing campaign](../benchmark/implicit_yee_preconditioner.jl) solves the same steps
under both policies to one absolute residual and times the setup, each application and
the whole step. [On a hosted runner](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/50473114883) at `c42c8292`, with `dt`
of 0.5, 2 and 8, the inverse made whole steps 3.6, 5.2 and 10.4 times faster on 64 cells,
2.4, 3.2 and 5.6 times faster on 8×8 cells, and 2.9, 4.3 and 3.7 times faster on 4×4×4 cells.
Setup took under 2 ms and each application about 3 µs.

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

The report divides both defects by the opening charge scale. This is the
largest of one, the sum of absolute marker charges `sum(abs(q*w))`, the
largest absolute nodal charge including the background, and the largest
sum of absolute electric flux differences around a node. Each difference
uses the face area perpendicular to its axis. In a cavity only interior
nodes enter the flux maximum. The normalized limit is
`constraint_rtol + constraint_atol`.

Initialization and each positive step also check Gauss with the scale
of the conditioned endpoint, as used by diagnostics and the next step.
For example, a transverse wave can have large flux differences that
cancel in the divergence. When its electric amplitude falls, those
opening differences can hide rounding error in the remaining field.
Failure of either check leaves the previous state intact.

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
    c = light_speed, kinematics = :relativistic, subcycles = 4)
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

With subcycling, each leg solves for its closing proper velocity and uses
the two proper-velocity vertices to form the directed gradient. The solver
checks `dot(V,V) < c²` in exact arithmetic before using that gradient for the
leg's displacement, current, gathers and force. The physical kinetic-energy
bounds still use the macro endpoints. The represented kinetic change uses
`m*w*(|u₁|²-|u₀|²)*Rlo` for each leg, and the reported error bound sums the
absolute enclosure widths over all legs. Restore reconstructs the gamma
bounds from the saved proper velocities and checks the complete relativistic
receipt along with the exact orbit, current and closing fields.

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
configuration with the original short-path policy. The [schema-1 writer](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/blob/18989472281905db75c89cff037a417301407d8a/src/integrators/implicit_yee_em.jl#L120-L147)
used a fixed linear target. The reader accepts its identity solver tag
as well as the current one. It checks the saved tolerances, iteration
limits, report and sources before publishing the completed interval.
The next solve uses the current adaptive GMRES target, so its iterations
and rounding can differ from an old run. The next checkpoint uses schema 2.
Periodic checkpoints that already use the current paths can also carry
the earlier GMRES target. They keep their schema number and require the
same identity or vacuum Maxwell preconditioner. This migration excludes
the PEC path families.
The [migration check](CHECKPOINT_MIGRATIONS.md#serial-files-from-earlier-writers)
compares the continued state with the uniform midpoint solution.

An explicit cloud tuple adds 16 to the corresponding 2D or 3D schema. Restore
requires the same tuple of original half-width types and values in axis order.
A scalar cloud keeps its original schema and configuration, including when an
explicit tuple would give it the same physical widths.

The vacuum Maxwell policy adds 32 to the corresponding schema and saves
the solver policy in configuration. Reconstructed plans and symbols
belong to the destination workspace, and each positive step builds its
own normalized coefficients.

An active orbit schedule adds 128 and binds the count for each ordered
population. It stores the exact closing coordinates, with one row per axis
in tensor geometry. For an advanced state, it also stores the latest opening
coordinates, velocities, fields and solved unknowns. Restore rebuilds the
initial and final residuals from that interval, checks the subcycle paths,
charge snapshots, current, fields and signed work, and publishes only after
the replay agrees. This replay evaluates the recorded solution with the
current solver operators.

At initialization every exact coordinate must equal the original
Float32 or Float64 value. This also applies to the opening of the first
step. Later positions may retain more bits than the public coordinates.
Their reduced denominators remain powers of two because the leg lengths,
velocity averages, rounded inverse Lorentz factors and periods are dyadic.
Even a shift too small to change the displayed coordinate can decide whether
a marker reaches a plate. The [restart experiment](../benchmark/measurements/implicit_history_2026_12_27/README.md)
checks a terminal reflection in both precisions. The [resolution
test](../benchmark/measurements/implicit_orbit_grid_2026_12_27/README.md) also checks how fine
the denominator can be. A classical leg adds a product of two
represented values, so its spacing cannot be finer than the square
of the smallest positive value in the particle type. For the first
two intervals the solver uses the actual interval denominators. For
relativistic motion it includes the additional bits from the dyadic
reciprocal of the sum of Lorentz factors. These checks apply at live
boundaries and on restore.

Both PEC and subcycled periodic records retain an opening time. It must
equal zero on the first step and advance to the saved time when the
last interval is added. For N equal to the largest subcycle count, every
previous interval was at least `2N * floatmin(T)` to resolve both halves
of each leg. N is one without subcycling. The reader checks the stored
opening against this lower bound accumulated from zero. After
`2^precision(T)` such additions each further step must advance by at
least one representable time. These checks cover the available interval
and cannot reconstruct unrecorded earlier trajectories.

The payload stores all six fields, the three interval currents, the exact old
and new charges, ordered particles, the original width types and values, fixed
geometry/physics/solver policies, clock, history and report. Background
schemas store the uniform density as exact numerator/denominator strings or
the nodal profile as little-endian IEEE bytes; the destination must match
exactly. Restore redeposits charge in scratch with the background and checks
continuity and Gauss before publishing the recorded fields verbatim.

Periodic single-orbit records omit the opening fields. The scale must
cover the marker and nodal charges. A larger scale can come only from
flux differences, bounded on each axis by twice the opening electric
norm times the face area. In 1D the opening Gauss bound also applies.
Subcycling and PEC retain the opening fields and allow the exact scale
to be recomputed.

Periodic single-orbit records also satisfy the [opening field energy
bounds](IMPLICIT_EM.md). With the exact Yee mean, the grid work W
requires `(2W − h⟨E₁,J⟩)² ≤ 2U₀h²‖J‖²` by Cauchy–Schwarz, using the
mesh inner product and implied opening energy U₀. Subcycled and PEC
states allow an exact check of the grid work. Before a live diagnostic,
save or step, reconstruct the endpoint fields from the retained solution
and charge in private storage, including the same prefix and boundary
conditions as the final residual. Require equality with the live fields.

When every marker has zero charge or zero weight, continuity alone cannot
rule out a spurious transverse current. Steps, diagnostics and restore also
require unchanged charge, zero current and zero electrical work in that
case. A neutral marker may still transfer momentum to a reflecting wall.

Restore requires matching kinematics. Steps, diagnostics, saves and
restores check the relativistic kinetic bounds against the last report.
With a retained orbit they also check each closing velocity or proper
velocity against the final solved leg and compare the change in total
particle momentum with the report. An odd number of contacts reverses
the normal component. Without a retained orbit, the implied opening
momentum and kinetic energy obey the [particle bounds](IMPLICIT_EM.md)
in the classical case. For proper velocity, the upper opening kinetic
bound `K` gives `|P|² ≤ K (2 M + K/c²)` by Cauchy–Schwarz, where `M` is
the total mobile mass. These checks cannot detect all changes that
preserve kinetic energy and total momentum. The archive
seed records provenance. Raw checkpoints
are written atomically and archives carry the run container checksum.

PEC uses the integrator `:implicit_pec_yee_cloud_midpoint`. Schemas
1 and 2 bind event-free nonrelativistic and relativistic motion.
Specular motion uses schemas 5 and 6. A nonzero background adds 2
in either mode, and an active orbit schedule adds 128 with its exact
positions. An advanced checkpoint stores the
latest opening positions, velocities and fields with the accepted
nonlinear unknowns. Raw and archive restore reconstruct the opening
deposit, recompute the initial and accepted residuals, and check the
published particle path, currents, field, charge and signed work
before publication. Specular checkpoints also bind the contact
budget and regenerate the ordered impacts, wall impulse, and
represented momentum balance from the recorded nonlinear endpoint.

Nonuniform cavities use the integrator
`:implicit_nonuniform_pec_yee_cloud_midpoint` with the same schema numbers
as uniform cavities. They bind the original represented node coordinates,
orbit tile count and metric policy. Raw and archive restore require the
matching mesh and reconstruct its endpoint and opening charges, weighted
Gauss and curl rows, latest accepted orbit/current and signed work
before publication.

## Tests

- `test/models/implicit_yee_em.jl` compares single steps on periodic grids in 1D, 2D
  and 3D with an independent form of the midpoint equations. It integrates the
  clouds directly along every leg of the orbits and forms charge, currents, forces,
  fields and energies again in extended precision. The cases have several species with
  unequal charges and masses, unequal cells and cloud widths, a fixed background,
  population counts up to 4, crossings of the whole period, common knots of all axes
  and Lorentz factors up to 7 × 10⁵. The file also covers the inverse of the vacuum
  equations, restarts, damaged checkpoints, failed solves and refused arguments.
- `test/models/implicit_yee_em_pec.jl` does the same between two conducting plates, in
  cells of equal and of unequal widths. Orbits turn back at the plates up to three
  times in a step, also at the ends of a leg and in a later leg.

### Charged transverse mode

Run [the 2D and 3D campaign](../benchmark/implicit_yee_em_mode.jl) with
`julia --startup-file=no --threads=1 --project=. benchmark/implicit_yee_em_mode.jl`.
One electron per cell and a fixed unit background support a checkerboard
`Ez = A (-1)^(i+j)` on unequal spacings. The magnetic gather cancels at the
transverse nodes. The triangular electric gather and current scatter each
have gain `S = (1−2ax/(3dx))(1−2ay/(3dy))`. Thus
`ω² = c²[(2/dx)²+(2/dy)²] + S²` at unit plasma frequency.

The campaign compares every field, velocity, coordinate, current and signed
energy transfer to the midpoint phase increment `2 atan(ω dt/2)`. At fixed
mesh and loading it requires order 1.9–2.1 against the continuous phase
over 2, 4 and 8 steps. The 3D case adds two particle subcycles, the vacuum
preconditioner, opposite seam crossings and fresh checkpoint continuation.

The [relativistic two-species study](../benchmark/measurements/yee_proper_wave_2026_12_30/README.md)
uses one electron leg and two positive-ion legs on this transverse mode.
The proper-velocity errors in the combined field and particle norm gave
orders 1.98678 and 1.99667 in 2D. The independent 3D check includes
opposite seam crossings and continuation through both restart formats.
General dispersion, transverse transport on nonuniform grids and
production resource costs remain open.

On [Julia 1.13.5 at `d05895b4`](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/49456527721/job/152242834684),
both dimensions gave orders 1.946 and 1.986. Across all six integrations
the largest component or position error against the discrete solution was
`5.04e-13` and the largest work error was `3.65e-13`. The continuity and
Gauss checks returned zero. The 3D run restored after seven steps and
matched through step eight. The same job passed 153 regression checks.

Unequal PEC cells passed 138 checks on
[Julia 1.13.5 at `5c98c4a9`](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/50464354209),
and the two cavity modes passed 26.
Absorbing, passive and thermal implicit contacts, nonuniform periodic and tensor
meshes, and mixed-dimensional cavities remain open.

[Separate temporal and spatial refinements](../benchmark/measurements/implicit_wave_2026_12_28/README.md)
cover circularly polarized waves in both periodic solvers and a
symmetric sheet in a nonuniform conducting cavity. The same study
measures the signed projection work for a spectral seam crossing
against an independent Gauss solve.

## Package gates

Record of P18 for the [gates of every package](OPENCODE_IMPLEMENTATION_HANDOFF.md#acceptance-contract-for-every-package).
It covers this model and the [spectral one](IMPLICIT_EM.md) on one CPU process. The shared
solver has its [own record](IMPLICIT_HYBRID.md#package-gates).

| Gate | Result | Evidence |
| --- | --- | --- |
| G1 model | pass | Equations, clouds, plates, conservation, precision and limits are in the two guides. |
| G2 architecture | pass | Both models use the shared solver. Periodic, bounded and nonuniform Yee meshes share one residual. |
| G3 discriminators | pass | [Seeded faults](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/51380604304): 55 of 60 noticed. The others repeat a check, change the margin of an error bound, or belong to other tests. |
| G4 independent result | pass | Tests compare single steps with separate midpoint equations, across seams, over several cells and at plates. The [charged mode](#charged-transverse-mode) has the orders 1.95 and 1.99. The [oblique waves of cold electrons](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/51466211807) approach the theory with orders of 1.997 to 1.998 on the spectral mesh and 1.958 to 1.988 on the Yee mesh. |
| G5 failure | pass | The tests named "A failed solve leaves the model unchanged" cover each budget and each invalid trial. |
| G6 persistence | pass | Restarts continue every combination of options with the same bits, and damaged files are refused. |
| G7 compiler and CI | pass | [Full CI](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/51505604915) passed at `0d0b00df`. |
| G8 backends | pending | The [periodic D1 CUDA path](CUDA_IMPLICIT_YEE_EM.md) passed both device suites for the midpoint solver. The [multi-cell extension](CUDA_IMPLICIT_YEE_EM.md#multi-cell-periodic-paths) adds whole turns and independent quadrature. Nonuniform Yee orbit tiles share CPU memory. [M034](../handoff/2026-11-09/ROADMAP_CROSSWALK.json#L717) also requires distributed ownership and device execution after the corresponding explicit operators qualify. |
| G9 resources and review | pass | IMPLICIT-COST-002 and -003 in the [cost record](DEEP_DEBUG_TRACKER.md) give the time of a step on the periodic mesh and between plates. |
| G10 documentation | pass | The two guides, [package status](OPENCODE_PACKAGE_STATUS.md) and [support matrix](OPENCODE_SUPPORT_MATRIX.md). |
