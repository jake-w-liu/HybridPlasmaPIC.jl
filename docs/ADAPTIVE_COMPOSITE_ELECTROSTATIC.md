# Adaptive Cartesian composite electrostatic PIC

This guide describes the grounded default of the coupled CPU2D3V/3D3V
Cartesian Q1 family, its mixed periodic and Neumann boundary modes,
fixed outward displacement flux, electrode voltages, and piecewise-constant
scalar, Cartesian diagonal, or symmetric tensor dielectrics.
`CartesianAMRHierarchy(...; periodic=true)` selects the
separate [periodic torus contract](PERIODIC_ADAPTIVE_COMPOSITE_ELECTROSTATIC.md),
using the same canonical numerical/lifecycle owners and a distinct checkpoint
kind. Source review, runtime checks, scientific convergence/self-force evidence
and measured cost are separate acceptance stages. CAP006C still tracks
material boundaries, hybrid and electromagnetic synchronization, subcycling,
and distributed and device evolution.

## Construct and evolve

`CartesianAMRHierarchy(nbase,L,refinements=())` owns a dyadic forest. Each
refinement `(level,index_tuple)` replaces that logical cell by 2 cells per
axis; base level is0, indices are one-based on `nbase .* 2^level`. Every ancestor
must be refined. Input order is canonicalized; duplicates and invalid ancestors
reject. Valid leaves touching at a face, edge or corner must differ by at most
one level. Original finite positive Float32/64 lengths define exact rational
geometry. All counts/indices must fit Int. No finest-grid array is allocated.

`AdaptiveCompositeElectrostaticPIC(mesh,species;clouds,background_charge=0,
rtol=sqrt(eps(T)),atol=0,maxiter=0,electrode_gradient=(0,...),electrode_corners=nothing,
neumann_flux=nothing,permittivity=nothing)`
binds an ordered collection of ordinary
Vector-backed `ParticleSet{D,T}`. Each axis has an existing
`YeeTriangularCloud(a)`; original width type/bits are retained independently,
including mixed Float32/64 widths. Hold these physical widths fixed when
refining. q may be signed/zero, m finite positive and number weights finite
nonnegative. Empty rows and zero-weight charged tracers work. All3 velocities
are retained; D2's third component is unforced. Units are epsilon0=1 and, in
D2, per unit omitted length. Original q/m, row count, cloud/background bits and
solver policies are constructor-bound. No hidden neutralizing source is added.

The following example is an unexecuted API illustration:

```julia
using HybridPlasmaPIC
T = Float64
mesh = CartesianAMRHierarchy((3,3),(T(6),T(6)))
p = ParticleSet{2,T}(1)
p.x[1][1],p.x[2][1] = T(2.75),T(3.25)
p.v[1][1],p.v[2][1] = T(0.125),T(0.125)
species = [p,ParticleSet{2,T}(0)]
st = AdaptiveCompositeElectrostaticPIC(mesh,species;
    clouds=(YeeTriangularCloud(T(0.5)),YeeTriangularCloud(T(0.5))))
init!(st,species)
step!(st,species,T(0.01))
adapt!(st,species;refine_threshold=T(0.02),coarsen_threshold=T(0.005),
    max_level=2,buffer=1)
budget = composite_electrostatic_diagnostics(st,species)
```

Choose duration for the actual physical problem and verify convergence. This
family supplies no universal nonlinear stability certificate and does not copy
the unrelated D1 rest-mode formula. Positive dt is fixed after the first success;
converted nonzero dt disappearing to zero rejects. True signed-zero steps
validate ready state and advance nothing. Global time adds the actual converted
h and must advance strictly; it is not required to equal step*h. Exact Q(h)/2
retains subnormal half durations. Nearest rounding/gradual underflow are required.

`init!` explicitly starts a new run and can rebind matching-factor rows with
changed counts/weights/provenance. Ordinary steps preserve particle objects,
component identities, counts, q/m, weights/IDs/tags. External value/source/field
mutation is checked against independent committed state and requires init!.
Successful mutation can replace `state.mesh` and `state.phi`; refetch them.
There is one primary free-master potential, with a derived full physical field.

## Grounded boundary and complete fixed cloud

All exterior faces are grounded: phi=0, including edges/corners. Particle
centers remain strictly inside the box. Their physical cloud can cross a wall
or span multiple patches: its outside part is bound to the closest face/edge/
corner using the canonical closed-cloud endpoint-tail policy. No cloud charge
is dropped or renormalized. This is a declared soft-cloud boundary model;
material contact, absorption, reflection, injection and moving voltages are
separate unimplemented stages. Each actual KDK drift's exact straight endpoint
and represented endpoint must remain strict-interior. The convex box then
excludes wall contact on that stage. Crossing refinement interfaces is allowed.

For interval [l,u], h=u-l, reuse the canonical triangular primitive P and A:
`m_left=P(x-l)-A`, `m_right=A-P(x-u)`, `m0=P(x-l)-P(x-u)`.
Add `1-P(x)` to the left moment only at the physical left wall and
`P(x-L)` to the right moment only at the physical right wall. Tensor products,
condensed through the same hanging constraints as the field, deposit the full
original q*w. Background integrates the actual unique leaf volume only.
The differentiated axis uses interior `m0/h`; other axes retain tail-inclusive
moments. This derivative gathers the actual physical-potential gradient and
satisfies the source/force virtual-work identity, including near-wall clouds.

Diagnostics separate full particle charge, inside charge, every tensor wall
stratum, background, numerical free-conductor reaction and net wall charge.
`stratum_axes` labels `inventory.strata` with -1/0/+1 meaning left wall/inside/
right wall per axis; the first axis varies fastest. `boundary_faces` and
`interior_faces` label the flux/jump vectors with indices into returned mesh.faces.
The grounded controller pairing `sum(phi_boundary*Delta reaction)` is zero
because its specified voltage is zero. Particle work and mesh exchange are
measured separately and never reset under that boundary condition.

## Composite field and residual meaning

Every unique leaf has a Q1 multilinear basis. Exact hanging rows P express raw
vertices through independent masters, are nonnegative and sum to one. Every
incident coarse trace and every interior face-fragment corner is checked for
exact equality, including D3 edge/corner contacts. Covered parents add no source,
energy or independent field. This serial global solve needs no ghost cells.

The global operator is `K=P' sum(K_leaf) P`, with exact local tensor mass and
gradient integrals. Zero boundary masters give a positive-definite free block A.
A cold call-local Krylov CG solve uses one exact global diagonal scale and
Jacobi preconditioning. Its stopping threshold is derived from the requested
physical tolerance; solver success alone is insufficient. A fresh original-Q
residual `A*phi-rhs` must satisfy `maxabs(r)<=atol+rtol*maxabs(rhs)` in physical
nodal-charge units. No fallback/direct solver, source adjustment, shift or
silent tolerance relaxation occurs. Nonconvergence or required nonfinite
materialization rejects before publication. Extreme-range finite mathematical
problems may therefore be inadmissible. Solver scratch is not restart state.

The primary phi values are T, but hanging values are exact P*Q(phi), without
independent rounding. Force uses the full piecewise gradient, whose transverse
variation matters. `composite_electric_field(st,x::NTuple{D,T})` returns an exact-Q
3-tuple at a closed-box point; outer faces use the one-sided interior trace and
internal ties use the right leaf. `patch_electric_field(st,patch)` returns a
fresh 3-tuple of T arrays of volume means, including covered cells. Those means
are diagnostic/tagging views and are not the particle force.

The residual is weak Galerkin Gauss. Q1 normal E can jump across interfaces;
physical face-flux integrals, normal jumps and boundary flux/reaction discrepancy
are reported separately. No strong finite-volume Gauss, absent interface
self-force or EM-compatible conservative current is claimed. Field energy
integrates the actual piecewise gradient squared with the configured material
weight. Leaf mean E serves diagnostics and tagging.

## Mixed periodic and grounded axes

Pass `periodic=(true, false)` for a 2D box that wraps x and grounds both
y faces. A 3D mask has three Boolean entries. `mesh.periodic_axes` gives the
canonical mask and `mesh.periodic` is true for a fully periodic box. An all-false
or all-true mask selects its corresponding homogeneous mode.

Periodic axes share translated Q1 masters across the cut. The hierarchy checks
2:1 balance across wrapped faces, edges and corners, and adapts with wrapped
neighbors and buffers on those axes. On grounded faces, every raw boundary
vertex uses grounded masters, including intersections with a periodic cut.
The grounded faces remove the constant null mode. The solve admits nonzero
net source charge, has no origin gauge, and checks the original free-row
residual. `background_charge` remains the declared uniform source. The
fully periodic neutralizing policy is unavailable for a mixed mask.

Each tensor cloud is periodized in its wrapped coordinates and projects outside
tails onto the nearest grounded face or edge in the other coordinates. There
is no tail in strata with a nonzero sign on a periodic axis. The grounded
nodal reaction and bound tails close the same exact charge ledger as the
all-grounded box. Diagnostics report the physical grounded outward flux and
the periodic `seam_normal_flux_jumps` separately.

KDK wraps particle centers on periodic axes. Both the exact and represented
endpoint must stay strictly interior on every grounded axis, or the step
rejects before publication. The transport record carries zero winding on
grounded axes and the actual represented drift defect on every axis. Only
periodic coordinates contribute seam planes to path splitting. Interior
cell crossings may still involve any axis. Point-field queries wrap periodic
coordinates and use one-sided traces on the grounded faces.

Regrids preserve the mask. The raw and archive checkpoint kind
`:mixed_adaptive_composite_es` stores the mask in its matched configuration
and retains transport in both current and prior physical payloads. The
homogeneous checkpoint kinds retain their previous keys and configuration
identities.

## Homogeneous Neumann faces

Set `neumann=true` for paired zero-flux field faces on all axes or
supply a per-axis mask. For example, the following 3D box wraps x,
leaves y as homogeneous Neumann, and grounds both z faces.

```julia
mesh = CartesianAMRHierarchy((3, 3, 3), (6.0, 6.0, 6.0);
    periodic = (true, false, false), neumann = (false, true, false))
```

The masks are disjoint. Axes selected by neither are grounded.
Neumann faces retain their Q1 masters and contribute zero prescribed
boundary load to the weak Poisson equation. A face intersection is
grounded if it belongs to a grounded face. If at least one axis is
grounded, the existing coercive free solve accepts net source charge,
and conductor reaction and bound cloud tails belong to its grounded
faces. A nonzero affine electrode slope is permitted only along a
grounded axis.

If all axes are periodic or Neumann, the constant potential is a
null mode. The solver sets the physical origin master to zero and
checks the represented residual on every master, including the
gauge row. The existing `periodic_neutrality=:require` option requires
exact neutrality of particles plus declared background. The explicit
`:neutralize` option deposits the compensating uniform background
through leaf volumes. Neither choice alters particle weights. Such a
box may also carry a [prescribed uniform harmonic
field](PERIODIC_ADAPTIVE_COMPOSITE_ELECTROSTATIC.md#prescribed-harmonic-field)
along its periodic axes.

A Neumann-axis cloud folds into the physical interval by even reflection
at both endpoints. For a leaf interval, deposition adds the exact
triangular image moments with centers `x` and `-x` and period `2L`.
This returns all its mass to the volume, including wide clouds whose
support spans both faces. The energy-conjugate force uses the difference
of those image masses in the differentiated axis and their summed
shape moments in the other axes. Grounded coordinates retain their
clamped tails. Periodic coordinates retain their ordinary periodic
images. Tensor products and the original hanging rows combine the
three laws before the solve.

The field condition is weak. `neumann_outward_flux` reports the actual
one-sided discrete gradient integrated over the corresponding
`neumann_boundary_faces`; these values need not vanish pointwise at
finite resolution. For a gauged solve, `full_gauss_residual` and
`gauge_residual` report the original weak equation, while
`volume_mean_electric_field` includes the physical nonperiodic
components. Only wrapped axes require their mean gradient to vanish.

Only periodic axes wrap particle centers. Any exact or represented
drift that reaches a nonperiodic face rejects the candidate. The
distribution fold changes the shape coupling, while particle material
events are a separate boundary model. Regrid preserves both masks and
uses the same source/force law. Raw checkpoints and archives use
`:neumann_adaptive_composite_es` schema 3, bind both masks and source
policies, and restore through the same guarded lifecycle. Existing
grounded, mixed periodic/grounded and torus schemas retain their
configuration and payloads. Adaptive Yee electrodynamics requires its
periodic or PEC field faces.

## Prescribed outward displacement

Pass `neumann_flux=((lower_x, upper_x), (lower_y, upper_y), ...)` to
prescribe outward normal displacement on each Neumann face. Each face
takes a constant density or its physical box-face corner densities.
Both entries use the local outward normal. A positive value points out
of the domain, including on a lower face. The model retains exact
finite integer, rational, Float32 and Float64 inputs. Periodic and
grounded axes require zero entries. Omission or an all-zero profile
selects the homogeneous policy and its checkpoint format.

A face takes two corner values in 2D or four in 3D. The tangential
Cartesian axes appear in ascending order, and the first varies fastest.
For a 3D face normal to y, the order is `(x0z0, x1z0, x0z1, x1z1)`.
The face interpolates these values linearly in 2D and bilinearly in 3D.
Matching corners on opposite sides of a wrapped tangential axis must
agree exactly. Separate Neumann faces may prescribe independent normal
components where they meet. Equal corner values canonicalize to the
equivalent scalar density.

For example, a particle-free box with periodic x, Neumann y, and no volume
charge admits a constant positive y displacement of magnitude `g`.

```julia
mesh = CartesianAMRHierarchy((4, 4), (4.0, 4.0);
    periodic = (true, false), neumann = (false, true))
species = ParticleSet{2,Float64}[]
g = 1 // 2
st = AdaptiveCompositeElectrostaticPIC(mesh, species;
    clouds = (YeeTriangularCloud(0.25), YeeTriangularCloud(0.25)),
    neumann_flux = ((0, 0), (-g, g)))
init!(st, species)
```

On an all-Neumann square with both side lengths equal to 4 and no volume
charge, `neumann_flux=(((0,-1),(0,1)),((0,-1),(0,1)))` prescribes the
outward displacement of the harmonic potential `phi=-x*y/4` for unit
permittivity and an origin gauge.

With `D = -epsilon * grad(phi)` and `div(D) = rho`, the weak equation
uses `K*phi = b - N` for tests vanishing on conducting faces. Here `b`
contains volume and particle sources and `N` pairs the prescribed displacement
with each Q1 test trace. Each physical leaf face restricts the box-face
profile to its own exact corners. The tensor linear mass matrix then
integrates the product analytically using the one-axis weights `h/3`
and `h/6`. A constant density gives area divided by the number of trace
vertices at each vertex. The transpose of the hanging and periodic
constraint rows maps these contributions to all masters, including the
conductor entries used by the weak reaction. Dielectric weights enter
`K`. The prescribed density uses displacement units.

Without a conductor, the origin gauge and all-master residual checks remain
in force. The exact compatibility is total particle plus background charge
equal to the total prescribed outward flux. Each box-face integral is its
area times the mean of its supplied corner values. `:require` checks that equality.
`:neutralize` adjusts the uniform background to match the flux. A grounded
axis gives a coercive free block and the conductor reaction closes the balance.
Fixed electrode voltages on grounded faces can coexist with the flux.

The field energy remains `integral(epsilon * |E|^2 / 2)`. The fixed flux
appears in both endpoint residuals and cancels in their difference. It
supplies zero separate work over a step. Particle source work and the
fixed-voltage electrode ledger use the existing reciprocal pairings.
Regrids rebuild the exact master loads on new leaf faces and account for
changes of the represented field energy as mesh work.

When a nonzero profile is configured, the `neumann` diagnostic reports
the densities, prescribed and represented integrated displacement on each
physical Neumann leaf face, and the exact master load. The inventory adds
`prescribed_neumann_flux` as the total. The represented traces remain
finite-resolution observations of the weak solution. With vacuum or scalar
materials, constant densities use schema 6 of
`:flux_neumann_adaptive_composite_es` and nonconstant profiles use schema 7
of `:profiled_flux_neumann_adaptive_composite_es`. Directional media use
schema 8 with either flux policy. Raw and archive restore bind the exact
profile, rebuild the load on the saved mesh, and check the original
residual and regrid history. Nonconstant profiles retain the previous
potential and completed particle path. Restore redeposits the previous
source from those positions and checks the previous Gauss residual, field
energy, and source and electrode work.

Numerical qualification is pending for uniform, linear and bilinear
displacement, periodic seam rejection, gauged charge compatibility,
dielectric interfaces, mixed electrode work, regrid rollback, and raw
and archive continuation.

## Completed-state Neumann profile change

`set_neumann_flux!(st, species, flux)` accepts the same exact constant and
corner profiles as construction. Changes can be repeated after initialization,
including between steps or compatible regrids. Reapplying the same canonical
profile has no effect. Each change keeps the mesh, positions, velocities,
species factors, step, time and stored physical duration. It reconstructs
the Gauss field on the same mesh and starts a new physical epoch at the
current clock. The first accepted physical duration remains fixed across
these changes. A gauged model requires the same exact net outward
displacement on both profiles. This preserves the volume charge and any
compensating uniform background.

Let `φ̄` be the mean of the two total master potentials, `ΔN` the change in
Neumann load, and `Δr` the change in represented Gauss residual
`r=Kφ-b+N`. Symmetry of the fixed operator gives
`U_after-U_before = -φ̄⋅ΔN + φ̄⋅Δr` with unchanged volume source `b`.
The `neumann_transition` diagnostic records the signed Neumann pairing,
the voltage-weighted change in conductor reaction, and the remaining
free-row residual work separately. The latter two sum to `φ̄⋅Δr` because
the origin gauge, when used, is zero. The diagnostic includes the exact
cumulative signed work, the change count, and the profile of the last
regrid. Transition exchange stays separate from physical-step and mesh work.

An invalid profile, gauge incompatibility or failed solve preserves the old
state and does not advance the change count. Neumann-only changes use raw and
archive schema 11 of `:neumann_series_adaptive_composite_es`. Changes
composed with corner-voltage updates use the boundary series described
below. Restore into a target
configured with the final profile and matching domain, solver and material.
The retained latest transition replays both original Gauss fields, its work
and the represented clock. The latest regrid performed in a series retains
both Gauss fields and its own profile. Before the next accepted physical step,
the latest physical receipt keeps its own profile and original mesh. Change
and regrid counters order these operations even at the same physical clock.

Older transitions contribute exact cumulative work to a folded prefix.
Their fields and complete receipt sequence are released when replaced by
later transitions. Restore replays the retained field evidence and checks
the cumulative ledger. It does not reconstruct evicted field or particle
states. Stores keep a bounded number of field and particle snapshots.
Older static formats and the single-change schema 10 remain readable. A
later change upgrades to schema 11. When an older file supplies only
a regrid receipt, the new replay retains the historical profile and checks
the stored regrid evidence at its original level.

A hosted analytic control can switch a charge-free all-Neumann square of
side 4 from homogeneous data to
`(((0,-1),(0,1)),((0,-1),(0,1)))` and back. The target nonzero
solution `φ=-x*y/4` has total field energy `16/3` with unit permittivity.
Additional hosted checks cover alternating same-clock changes and regrids,
mixed conductor work, incompatible gauge rejection, corrupt counts and
regrid profile receipts, legacy migration, and raw and archive continuation
through later steps.

## Fixed electrode voltages

Set `electrode_gradient` to a finite slope per axis to prescribe
`Φ(x) = electrode_gradient ⋅ x` on the conducting faces. Slopes on periodic
and Neumann axes must be zero. For parallel plates normal to the second axis, wrap the
first axis and choose `(0, ΔV/L₂)` to apply the signed voltage difference `ΔV`.
When several axes are conducting, their values must all come from the same
affine voltage, including at edges and corners. Each nonzero slope must
survive conversion to the mesh precision. Zero slopes select the original
boundary model and its checkpoint format.

Alternatively, pass `electrode_corners` to prescribe one finite voltage at
each box corner. The first coordinate varies fastest. In 2D the order is
`(V00, V10, V01, V11)`. In 3D the four values on the lower third-coordinate
plane precede the four values on the upper plane. Corner values assign a
single multi-affine voltage throughout the box. Its traces prescribe the
conducting faces and share the same values on intersecting edges and corners.
For example, `(0, 0, 0, 1)` in a conducting 2D box prescribes
`Φ(x,y) = (x/L₁)(y/L₂)`. Paired corners along any periodic or Neumann axis
must have equal voltages. Nonzero inputs must survive conversion to grid
precision. The all-zero tuple selects the unbiased model.

With unit permittivity, both voltage lifts are represented exactly on the
constrained Q1 mesh.
Each multi-affine profile is harmonic because its second derivative along
each coordinate vanishes. The
operator checks that its free-row stiffness image vanishes. The public `phi`
continues to store the homogeneous correction on the free rows. The total
field is `−∇(phi + Φ)` in both particle kicks, field queries and adaptation.
The cloud is clamped to the same boundary used by deposition, so a cloud
straddling a conductor receives the field averaged over its support. The
reported weak electrode charge includes the lift's nodal reaction. The field
energy includes the vacuum energy, checked exactly against the continuous
box integral of `|∇Φ|²/2`.

The electrode supplies signed work `W_e = −Φᵀ(b₁−b₀)` on each accepted
step. The two represented endpoint clouds supply `b₀` and `b₁`. The work
also checks against the stored particle paths using the exact one-axis
clamped cloud moments. For a corner profile, each tensor product of shape
functions averages as the product of the corresponding one-axis means.
The self-field work in `source_work` is unchanged.
The trajectory defect subtracts both self-field and electrode work, and
`total_defect` is `ΔK + ΔU − W_e`. The `electrode` diagnostic reports the
lift's field energy and reaction, plus last and cumulative work. A pure
regrid leaves the vacuum energy and the cloud's pairing with that voltage
unchanged, and records the usual mesh work.

With vacuum materials and homogeneous Neumann data, the affine slope
policy uses `:biased_adaptive_composite_es` schema 2 without Neumann faces
and schema 3 with them. The corner policy uses
`:corner_biased_adaptive_composite_es` schema 4 in both raw and archive
state. Restore requires the same voltages or slopes and boundary masks. Both policies
retain the exact work reference and last completed trajectory, including across
regrids.
Independent runtime, range, scientific and resource qualification are open.

### Completed-state dielectric change

Use `set_dielectric_permittivity!(state, species, permittivity)`
at a completed state to change the active relative permittivity. The argument
uses the constructor's uniform or per-leaf scalar, diagonal or symmetric
positive definite tensor representation. A uniform unit scalar selects the
canonical vacuum operator. You can move between that operator and an active
dielectric in either direction. An identical canonical profile leaves the
state intact.

The transition recomputes Gauss on the current hierarchy. The particle
coordinates, velocities, weights and IDs, physical clock, imposed conductor
voltages and Neumann displacement remain fixed. The full potential may
change on unconstrained nodes. To use an isolated material history, start
before the first regrid or boundary-profile change. Initially refined
hierarchies are supported. Further material changes, ordinary physical
steps and compatible regrids can then be interleaved. A regrid must
preserve the physical regions of the material active at that time.
Material changes after a witnessed ordinary regrid or an existing boundary
history use the coupled profile chronology described below.
Reinitialization starts a new ledger with the active profiles.

Let `u₀,u₁` be the full represented master potentials, with the prescribed
conductor values included, and `K₀,K₁` the two symmetric exact Q1 operators.
For the same free source `f = b − n` after subtracting the fixed Neumann
load, let `rⱼ = Kⱼuⱼ − f`. The cross term
`C = u₀ᵀ(K₁ − K₀)u₁/2` is checked independently against its reciprocal
pairing. The actual field energies satisfy both identities

```text
U₁ − U₀ = (u₀ + u₁)ᵀ(r₁ − r₀)/2 − C
        = (u₁ − u₀)ᵀ(f + (r₀ + r₁)/2) + C.
```

The `material_transition` diagnostic separates material work `−C`, the
conductor part of the first pairing, and free-row residual work. The
reciprocal identity uses the potential change against the volume and
Neumann forcing and mean free residual. Fixed conductor potentials
contribute zero to that reciprocal potential change. The electrode
reference jump stays separate from the electrode work of physical steps.

Raw and archive schema 14, `:dielectric_transition_adaptive_composite_es`,
retain the previous material, the original and ending fields, and both
signed work accounts for an isolated first change. A second change or a
subsequent regrid promotes this state to schema 15,
`:dielectric_series_adaptive_composite_es`. This includes a restored schema
14 state. The new sequence retains the latest material transition, the
latest regrid, and the last physical step when an empty epoch needs it.
Each witness carries the original material region map for its own
hierarchy. Older material exchanges contribute exact signed material,
conductor, residual and electrode-reference totals. Remesh work stays
in the mesh ledger.

Construct the restore target with the final material profile and the same
imposed boundary profiles. Restore reconstructs the historical operators,
replays the two original Gauss solves for the latest material transition and
the latest regrid, and checks the original physical-step witness before
publishing. Diagnostics report the latest exchange, the folded totals and the
material at the last regrid. Static material profiles and older boundary
schemas retain their formats. A vacuum crossing uses the reciprocal coupled
profile history even when only the material changes.

Hosted qualification remains open for fixed-charge dielectric scaling,
fixed-voltage conductor work, mixed boundary tensor coefficients, late
rollback and raw/archive continuation across repeated updates and
refine/coarsen cycles. Include promotion after a schema 14 restore,
material changes on both sides of a regrid at the same clock, and two
advances separated by material changes. A unit square with `u=x`, periodic
transverse sides and uniform scalar permittivity changing from 2 to 3
gives reference increments `ΔU=1/2`, `W_e=1` and `W_material=−1/2`.

### Coupled material and boundary profiles

Call `set_electrostatic_boundary_profiles!(state, species, flux, corners; permittivity)`
to change the active dielectric, imposed Neumann displacement and electrode
corner values in one completed-state solve. The keyword takes the same
uniform or per-leaf values as the dielectric setter. Omit it to retain
the active dielectric. Explicitly pass `permittivity=1` to select vacuum.
Pass the current Neumann or corner profile to retain that input. For a
grounded fallback, pass `nothing` as the corner profile to remove an
active bias. The same solve can activate a corner bias and change the
Neumann and dielectric profiles. Fixed affine gradients retain their
constructor rule. A gauged
box requires equal total outward displacement before and after. The
volume source, particles and physical clock stay fixed.

For exact original operators `K₀,K₁`, full represented master potentials
`u₀,u₁`, fixed volume load `b` and prescribed Neumann loads `N₀,N₁`,
define `rⱼ = Kⱼuⱼ − b + Nⱼ` and
`C = u₀ᵀ(K₁−K₀)u₁/2`. With `Δ` denoting endpoint difference and bars
denoting the arithmetic mean, both original-operand identities hold.

```text
ΔU = −ūᵀΔN + ūᵀΔr − C
   = Δuᵀ(b − N̄ + r̄) + C.
```

The `profile_transition` diagnostic separates Neumann work, conductor
and free-row work, material work `−C`, and the reciprocal contributions.
The change in endpoint electrode references is removed from the
physical-step electrode ledger. A voltage change or a crossing between the
vacuum voltage reference and the dielectric reaction reference can make
that jump differ from conductor work.

Raw and archive schema 16, `:coupled_profile_series_adaptive_composite_es`,
stores original material, Neumann and corner data on the latest
transition, latest remesh, and any retained last physical step. Restore
requires all final profiles and replays each retained witness with its
historical operator and source. The ledger folds older signed exchanges,
and the independent mesh ledger retains remesh work. Single-profile
setters use the same chronology once histories are combined. Existing
boundary-only or material-only records keep their formats unless a
coupled history is opened. Promotion after an older remesh requires
recorded fields on both sides of the latest remesh.

Schema 17, `:vacuum_dielectric_profile_series_adaptive_composite_es`,
records histories that have crossed between vacuum and dielectric. It
stores vacuum operands as `nothing` and uses the original unit operator
and vacuum electrode lift. Active operands keep their canonical region
maps. The first crossing's count and direction stay in the ledger even
after later active-to-active changes. Read it from
`profile_transition.first_vacuum_transition`. The electrode diagnostic
retains `regrid_reaction_change` at vacuum endpoints in this history.
Raw and archive restore check the marker against the retained epochs
and replay the same full Q1 pairings.
The target must use the final material and boundary profiles, including
vacuum when appropriate. Physical-step and remesh work keep their
original conventions at each retained epoch.

Schema 17 still needs qualification in both crossing directions at fixed
charge or fixed voltage, a joint change with Neumann and corner profiles,
physical steps and compatible regrids between changes, and raw/archive
rejection of a mismatched crossing marker, missing remesh fields or an
incompatible region merge. A unit square with `u=x`, periodic transverse
sides and uniform permittivity changing from 1 to 2 has exact increments
`ΔU=1/2`, conductor work `1`, material work `−1/2`, and zero free-row
work. The reverse crossing flips the signs. Check the independent
electrode reference and an earlier dielectric remesh offset after returning
to vacuum.

Qualify a simultaneous change on a unit square with `u₀=x`, `u₁=2x`,
x-side conductors, signed y-side fluxes `(+1,−1)` and `(+2,−2)`, and
`ε₀=[2 1; 1 3]` and `ε₁=[3 1; 1 4]`. The continuous and exact Q1
reference is `ΔU=5`, `C=1`, zero Neumann work, conductor work 6,
reciprocal voltage pairing 4, and electrode reference jump 10. Hosted
qualification also needs interleaved single-profile changes and regrids,
promotion from older history, original-operand restart, and rollback
when admission or solve fails.

### Completed-state corner voltage change

Call `set_electrode_corners!(st, species, new_corners)` to activate or
change a multi-affine conductor profile at a completed state. Pass
`nothing` or an all-zero corner tuple to select the existing grounded
conductor voltages. The setter keeps the Neumann data fixed and leaves
an identical canonical profile unchanged.
`set_electrostatic_boundary_profiles!(st, species, flux, corners)` changes
both profiles in one solve at the same physical clock.
The represented particles, mesh and physical clock stay at the accepted
boundary. Ordinary physical steps and compatible regrids can follow.

The `electrode_transition` diagnostic separates the conductor and free-row
work from the electrode reference jump. It also checks the alternative
pairing of the potential change with the fixed volume and Neumann load
and the average boundary and free residuals. An isolated first corner
change before a regrid retains schema 12 and its original payload.

Composed and repeated changes between active corner profiles use raw
and archive schema 13. The `boundary_transition` diagnostic records the old and new corner and
Neumann profiles, their signed work, the electrode reference jump and
the same simultaneous exchange paired with the mean Neumann load.
The reference jump stays outside physical-step electrode work. A restore
target uses both final profiles. The latest transition, the most recent
retained physical step and latest regrid each replay with their own
coefficients and profiles. Earlier boundary work remains in the same
exact folded prefix. Older schemas remain readable and are extended
using their historical profiles on subsequent changes.

An activation or removal requires at least one conducting axis and a zero
fixed affine gradient. A model constructed with a nonzero fixed affine
gradient retains that bias when the corner argument is `nothing`. The
constructor keeps affine bias and active corner profiles mutually exclusive.
An ordinary regrid with these fixed conductor controls keeps its latest
original before-state, ending field and solve report. Activation and
removal can follow that regrid, including on the same physical step.
Later physical steps carry the same witness until the next regrid or
profile change. A legacy remesh with only a summary still needs a new
compatible regrid before the first crossing.

Raw and archive schema 18 retains both the first corner-mode crossing and
the original voltage reference, including after the current profile is
grounded. It uses the full reciprocal profile work ledger, so the signed
conductor and free-row work and electrode reference jump remain distinct.
The latest transition, retained physical step and latest regrid each use
their own recorded corner, Neumann and material inputs. The
`profile_transition` diagnostic exposes the crossing, and
`electrode.cumulative_work` still reports physical-step work after removal.
Construct a restore target with the final boundary and material profiles.

Raw and archive schema 19 stores the latest witnessed ordinary regrid
before any completed-state profile change. Restore binds its original
corner, Neumann and material data and recomputes both Poisson solves,
source inventories and signed mesh work. It checks the saved ending
particles and field against the current state when both lie at the same
physical step. The first later profile change carries that witness into
its own boundary or material history as the pre-transition regrid.
Older files remain readable, and this extension retains one regrid
witness at a time.

Hosted qualification remains open for a mixed Neumann and corner change
with a full dielectric tensor, a uniform vacuum voltage offset under
fixed nonzero charge, late-solve rollback and raw and archive continuation
with interleaved steps and regrids. Include a unit square with
`ε=[2 1; 1 3]`, x-side conductors and y-side Neumann faces. At zero
volume charge, change the affine potential from `x` to `2x` together
with their resulting outward y-face profiles. The exact field energies
are 1 and 4, and the simultaneous Neumann work cancels between the two
y faces. Sequential updates need separate intermediate source work
while reaching the same final field. For activation and removal, also
check a zero-source unit square in vacuum. With corner voltages
`(0,1,0,1)`, activation contributes `1/2` of conductor work, and removal
contributes `-1/2`. Check ordinary regrids at step zero and after a physical
step, including raw and archive replay before the first profile change.
Check regrids and steps on both sides of a crossing, and rejection of
changed original corner fields, mesh work and ending solve receipts.

## Piecewise-constant relative permittivity

Set `permittivity` to a positive finite scalar, a tuple of Cartesian
diagonal components, or a symmetric positive definite matrix in the fixed
mesh axes. A tensor can also be supplied as a tuple of row tuples. A vector
supplies one of these values per initial leaf in `mesh.addresses` order.
The solver retains integer, rational, Float32 and Float64 coefficients exactly.
Symmetry and positive leading principal minors are checked on the supplied
values. A diagonal matrix canonicalizes to the corresponding diagonal tuple,
and equal diagonal components canonicalize to a scalar. Omission or an
all-unit profile selects the vacuum operator and checkpoint format. With
ε₀ = 1 the constitutive law is `D = epsilon * E`.

In a 2D box periodic in x with four base cells across y, a profile such as

```julia
mesh = CartesianAMRHierarchy((3, 4), (3.0, 4.0); periodic=(true, false))
epsilon = [index[2] <= 2 ? 1 : 4 for (_, index) in mesh.addresses]
```

places the material interface at the midpoint in y. Pass `epsilon` to
the particle model as its `permittivity`. An affine electrode gradient
of `(0.0, 0.25)` gives a unit voltage difference across the two plates.
The diagonal profile `[index[2] <= 2 ? (2, 1) : (2, 4) for (_, index) in
mesh.addresses]` keeps the same normal coefficients. With zero free
charge, both profiles have `D_y = -2/5` on both sides. The one-sided
fields are `E_y = -2/5` below the interface and `E_y = -1/10` above it.
The tangential coefficients enter the response to fields along x.

For a charge-free 2D box with tensor `[2 1; 1 3]`, let the x faces
hold the values of `phi=x` and the y faces prescribe outward displacement
`(+1, -1)`. The affine solution has `E=(-1,0)` and `D=(-2,-1)`.
The y-face flux thus tests a transverse coefficient with zero normal electric
field.

Exact Q1 constraints share a single scalar potential trace across interfaces
and periodic cuts. Leaf stiffness integrates
`sum(epsilon[d,e] * (∂d N_a) * (∂e N_b))` over the leaf. For a pair of
distinct axes, each derivative's inverse cell length cancels the leaf
length in that direction. The signed linear basis integrals contribute
`±1/2` in those axes, and the remaining axes contribute the ordinary Q1
mass factors. Each mixed block includes both orders of the derivative axes.
Cells at a common level and coefficient share one weighted stiffness
stencil. The Galerkin Gauss residual uses this operator and the physical
free-charge deposition. Particle kicks use the reciprocal cloud average
of `E = −∇φ`. Electric energy is `Σ_leaf ∫ E·D / 2`.

With voltage bias, the configured affine or multi-affine profile sets
conductor voltages. The free unknowns in `phi` are the total physical
free-master potentials, including the dielectric response to the applied
voltage. The solve checks the original free rows of `K * (u + v) - b + N`,
where `v` contains the conductor voltages and is zero on all free rows.
The relative tolerance uses the free-row norm of `b - N - K*v`, including
dielectric and Neumann boundary forcing on charge-free runs. A homogeneous
configuration has `N=0`.

For a fixed mesh, let `c = (K*v)' * (u1-u0)`. The field ledger uses
`source_work = -((u0+u1)/2)' * (b1-b0) - c`. The electrode supplies
`c - v' * (b1-b0)`, exactly the voltage dotted with the change in
conductor reaction. Their sum is the full-cloud work from both endpoint
potentials. Regridding can change the numerical reaction of the
boundary-value solve at unchanged particles. Mesh accounting records the
field-energy change and excludes the jump in reaction from cumulative
physical electrode work.

Refinement inherits a containing material value. A coarsening can
merge leaves whose complete material tensors agree. Explicit regrids
that would span unlike media reject before publication, and automatic marking
skips those coarsenings. The material partition is canonical across compatible
field-only refinements and coarsenings. Scalar and diagonal entries expand
to their equivalent matrices in a profile containing a tensor with cross
terms. The model holds its own copy of the coefficients.

Diagnostics retain the unweighted electric field traces and add a
`dielectric` record containing current leaf coefficients and exact
integrated displacement traces at physical boundaries, periodic seams
and interior fragments. Each flux contracts the local material tensor
with the electric field on its own side and takes the face-normal component.
The midpoint integrates the multiaffine trace over each rectangular face
fragment exactly. The weak charge residual and the diagnostic strong
normal displacement jumps measure different quantities. The reported physical
flux/reaction defect uses integrated displacement and wall charge.

Scalar material regions keep the existing checkpoint formats, including
schema 5 of `:dielectric_adaptive_composite_es`. Directional diagonal
regions use schema 8 of `:orthotropic_dielectric_adaptive_composite_es`.
Regions with nonzero cross terms use schema 9 of
`:tensor_dielectric_adaptive_composite_es`. The profile and boundary
policies are bound in raw files and archives.
Biased records keep the preceding potential on its original mesh so
restore can re-deposit the prior source and check the represented
weighted Gauss rows and electrode work. Restoration requires matching
physical material regions even when the destination topology differs.

Hosted qualification is pending for Float32 and Float64. The tensor
cases include independent mixed-derivative quadrature on unequal leaf
widths, the transverse-flux affine solution, displacement jumps across
refined 2D and 3D interfaces and periodic seams, and electrode work with
nonzero prescribed Neumann flux. Persistence cases include diagonal
format equivalence, incompatible coarsen rollback and changed-layout
schema-9 raw and archive continuation. Evolving constitutive laws and
whole-step resource measurements remain open.

## Steps, adaptation and actual work

A physical step performs source-compatible half-kick, full D-coordinate drift,
one composite endpoint solve and final half-kick. The exact endpoint deposition
also supplies the work ledger and fresh original-operator residual check. The
final kick changes velocity alone. The original q/m and exact full-duration
half use the canonical3V Boris owner with B=0. CSR ownership and
grouped straight-segment face/edge/corner crossings update without particle
splitting or sorting. Endpoint ties match bins; tangencies do not invent events.

On an unchanged mesh with zero bias, the actual endpoint sources b and potentials u give
`W_rho=-(u1+u0)'*(b1-b0)/2`. `W_F` is actual half-kick force power using
pre/post mean velocities for both half-kicks. Signed receipts retain
`D_field=DeltaU+W_rho`, `D_kick=DeltaK-W_F`,
`D_trajectory=W_F-W_rho`, and their sum `D_total=DeltaU+DeltaK`.
The field term also equals `(u1+u0)'*(r1-r0)/2`. Actual rounding and trajectory
mismatch remain visible; endpoint nodal work is not an implemented face current.

`regrid!` accepts a canonical balanced mesh of the same original base/domain.
It preserves every particle value/identity, deposits the same cloud on the new
basis and reconstructs the new field. Actual `U_new-U_old` is signed mesh
energy exchange, not a claim of energy-conserving remapping. Equal validated
topology is a true no-op with no reconstruction, clock/epoch/history/counter or
ledger reset. There is no unused E transfer presented as evolved state.

`adapt!` requires finite T refine/coarsen thresholds, explicit max_level and
nonnegative Int-sized buffer. Coarsen<refine, except both may be0. It averages
the actual old piecewise field on virtual same-level neighbor boxes, then uses
the existing undivided-curvature predicate in each direction/component. It
coarsens complete low families bottom-up, refines/buffers high cells and closes
2:1 balance across faces/edges/corners before one reconstruction. The criterion
is a multilevel heuristic, not a physical error estimator. max_level cannot be
below the existing deepest leaf. No hidden callback adapts partway through KDK.

Global time/count and fixed h continue across regrids; epoch origins are stored
verbatim and epoch step count is derived. The first physical interval starts at
the epoch origin, and subsequent intervals start strictly later. The preceding
physical step remains on its actual old mesh. A complete detached ending payload
is retained only while the new epoch has no physical step; repeated no-step
regrids preserve it.
The next step replaces it. Never interpret old history on current leaves.
Exact cumulative accounting is `H-H0=physical_defect+mesh_work`, with
`physical_defect=field_defect+kick_defect+trajectory_defect`. Init starts a new
origin; zero-step/save/load/regrid do not reset physical accumulators.

## Failure and persistence

One exclusive guard owns each operation. All candidates, constraints, charge,
solve, path/range, report, history and alias checks precede ordinary public
stores. Failure preserves public state and permits a subsequent valid call.
Ordinary storage with reliable Base.mightalias is required; unsafe pointer
aliasing and concurrent external mutation are unsupported. Regrid/step are
separate transactions, so a failed regrid preserves a preceding accepted step.

Distinct schema1 `:adaptive_composite_es` raw/archive records save immutable
source/solver policies, canonical current topology, all particles and phi,
solve/step receipts, global/epoch phase, cumulative ledgers, last regrid and the
complete old-mesh payload when required. Derived geometry/constraints/operator,
charge/means/bins rebuild from saved primary state. No solver workspace or
invented half-step state is serialized. Restore checks original input aliases
before reconstructing one detached candidate, admits changed topology/counts
under matching fixed policies, and ignores stale destination numerical values.
Saved primary fields, history and phase restore verbatim. The checkpoint
validator checks the global and epoch times against the fixed sequence of
represented duration additions, including the start of the last physical
step on its own mesh. Invalid keys, configuration, residuals or histories
reject before publication. Raw uses the
shared atomic serializer; archive uses the shared checksum container. Same-
runtime continuation requires remote acceptance; cross-Julia serialization
bitwise portability is not established.

The fully periodic stage has its own linked guide and runtime and scientific gates.
Continuously time-dependent face-flux profiles, electrode profiles beyond
multi-affine traces, material events, hybrid/EM-compatible
current, flux and divergence synchronization, local subcycling, partition/rebalance
and device storage remain concrete later implementation stages. Scientific
fixed-width convergence, h convergence, wall-image/interface self-force,
physical flux convergence, long-run repeated adaptation and independent-code
comparison remain open. The implementation rebuilds exact derived caches for
admission and allocates private rational candidates and retained history.
Storage includes particle/mesh state, actual crossing-event receipts and the
necessary prior ending payload; no path-independent linear storage or speed
claim is made. Tree/ray queries avoid unconditional particle-by-all-leaves and all-leaf-pairs scans;
physical wide-cloud support may itself touch many leaves. Measure cost and peak
storage at matched physical error, including regrids, before claiming advantage.
