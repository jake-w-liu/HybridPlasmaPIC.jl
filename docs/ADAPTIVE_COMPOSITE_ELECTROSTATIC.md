# Adaptive Cartesian composite electrostatic PIC

`AdaptiveCompositeElectrostaticPIC` is a serial CPU 2D3V/3D3V particle model
on a dyadic Cartesian AMR mesh with a constrained Q1 potential. Each axis is
grounded (the default), periodic or homogeneous Neumann. On top of that you
can prescribe outward displacement on Neumann faces, fixed electrode voltages
on conducting faces, and piecewise-constant scalar, diagonal or symmetric
tensor dielectrics, and change these profiles between steps. A fully periodic
box follows the [periodic torus guide](PERIODIC_ADAPTIVE_COMPOSITE_ELECTROSTATIC.md),
which uses the same numerics and a separate checkpoint kind.

Units are `epsilon0 = 1`; in 2D quantities are per unit omitted length.

## Construct and evolve

`CartesianAMRHierarchy(nbase, L, refinements=(); periodic=false, neumann=false)`
builds the mesh. `nbase` needs at least 2 cells per axis, `D` is 2 or 3 and
`L` is Float32 or Float64. Each refinement `(level, index_tuple)` splits that
logical cell into 2 per axis; level 0 is the base and indices are one-based on
`nbase .* 2^level`. Every ancestor must be refined, and leaves touching at a
face, edge or corner may differ by at most one level (2:1 balance). Input
order is canonicalized; duplicates and invalid ancestors are rejected. No
finest-grid array is allocated.

```julia
AdaptiveCompositeElectrostaticPIC(mesh, species; clouds, background_charge=0,
    rtol=sqrt(eps(T)), atol=0, maxiter=0, periodic_neutrality=:require,
    electrode_gradient=(0, ...), electrode_corners=nothing,
    permittivity=nothing, neumann_flux=nothing, harmonic_field=nothing)
```

`species` is a vector of Vector-backed `ParticleSet{D,T}`. `clouds` gives one
`YeeTriangularCloud(half_width)` per axis; keep these physical widths fixed
when refining. Charges may be signed or zero, masses finite positive and
weights finite nonnegative. All three velocity components are kept; in 2D the
third is unforced. No hidden neutralizing charge is added: `background_charge`
is the only declared uniform source. `harmonic_field` applies only to boxes
without grounded faces and is described in the
[periodic guide](PERIODIC_ADAPTIVE_COMPOSITE_ELECTROSTATIC.md#prescribed-harmonic-field).

```julia
using HybridPlasmaPIC
T = Float64
mesh = CartesianAMRHierarchy((3, 3), (T(6), T(6)))
p = ParticleSet{2,T}(1)
p.x[1][1], p.x[2][1] = T(2.75), T(3.25)
p.v[1][1], p.v[2][1] = T(0.125), T(0.125)
species = [p, ParticleSet{2,T}(0)]
st = AdaptiveCompositeElectrostaticPIC(mesh, species;
    clouds=(YeeTriangularCloud(T(0.5)), YeeTriangularCloud(T(0.5))))
init!(st, species)
step!(st, species, T(0.01))
adapt!(st, species; refine_threshold=T(0.02), coarsen_threshold=T(0.005),
    max_level=2, buffer=1)
budget = composite_electrostatic_diagnostics(st, species)
```

There is no built-in stability certificate; choose `dt` for the physical
problem and check convergence. The first positive `dt` is fixed for the run.
A zero step validates the state and advances nothing. Global time adds the
represented `h` each step. Nearest rounding and gradual underflow are required.

`init!` starts a new run and may rebind species with changed counts or
weights. Ordinary steps preserve particle objects, counts, charge-to-mass
ratios, weights, IDs and tags. External mutation of particles or fields is
detected and requires `init!`. Regrids and profile changes can replace
`st.mesh` and `st.phi`, so refetch them afterwards.

## Grounded boundary and complete fixed cloud

By default every exterior face is grounded (`phi = 0`). Particle centers must
stay strictly inside the box, and every KDK drift endpoint (exact and
represented) must too; there is no wall contact, absorption, reflection or
injection. Crossing refinement interfaces is allowed.

A cloud that extends past a wall keeps all its charge: the outside tail is
assigned to the nearest face, edge or corner. For a leaf interval `[l, u]`
with the triangular primitive `P` and its mean `A`:

```text
m_left = P(x-l) - A,   m_right = A - P(x-u),   m0 = P(x-l) - P(x-u)
```

At the physical left wall add `1 - P(x)` to the left moment, and at the right
wall add `P(x - L)` to the right moment. Tensor products, condensed through
the hanging constraints, deposit the full `q*w`. The force uses `m0/h` in the
differentiated axis and the tail-inclusive moments in the others, so source
and force satisfy the same virtual-work identity near walls.

Diagnostics separate particle charge, inside charge, each wall stratum,
background, conductor reaction and net wall charge. `stratum_axes` labels
`inventory.strata` with -1/0/+1 (left wall/inside/right wall) per axis, first
axis fastest. `boundary_faces` and `interior_faces` index the flux and jump
vectors into `mesh.faces`.

## Composite field and residual meaning

Each leaf has a Q1 multilinear basis. Exact hanging rows `P` express raw
vertices through independent masters (nonnegative, summing to one). Covered
parents carry no source, energy or field. The global operator is

```text
K = P' * sum(K_leaf) * P
```

with exact local mass and gradient integrals. The free block is solved by
Jacobi-preconditioned conjugate gradients. A fresh residual `r = A*phi - rhs`
on the original operator must satisfy

```text
maxabs(r) <= atol + rtol * maxabs(rhs)
```

in nodal-charge units. There is no fallback solver, source shift or silent
tolerance relaxation; nonconvergence rejects before anything is published.

Forces use the full piecewise gradient. `composite_electric_field(st, x)`
returns the field at a point (outer faces use the interior trace, internal
ties use the right leaf). `patch_electric_field(st, patch)` returns per-cell
volume means for diagnostics and tagging.

`cartesian_amr_patch_ghosts(mesh, patch; layers=1)` enumerates the patch shell
at the patch's own resolution. Each interior or periodic ghost lists only
valid physical leaves, with exact intersection volume fractions summing to
one. The fractions give conservative restriction of leaf averages and
coarse-to-fine extension of piecewise constant data. An exterior ghost
identifies the crossed nonperiodic faces and has no source leaves.

Use `patch_electric_field(st, patch; ghost_layers=1)` to get
`(interior, ghosts)`. Its ghost fields are actual Q1 gradient volume means
over those intersections, including any prescribed harmonic field. An
exterior ghost gives `field=nothing`. Ghosts are derived on request after
regridding or restart. Particle forces and the composite solve still use the
global physical leaves and their constraints.

The residual is weak Galerkin Gauss. Q1 normal E can jump across interfaces;
face fluxes, normal jumps and boundary flux/reaction discrepancy are reported
separately. The model does not provide strong finite-volume Gauss, freedom
from interface self-force, or an EM-compatible current.

## Mixed periodic and grounded axes

Pass a per-axis mask, for example `periodic=(true, false)` to wrap x and
ground both y faces. `mesh.periodic_axes` is the canonical mask and
`mesh.periodic` is true only when every axis wraps. Periodic axes share
translated Q1 masters across the cut, and 2:1 balance and adaptation buffers
wrap on those axes. Grounded faces remove the constant null mode, so net
source charge is allowed and no gauge is pinned. The `:neutralize` policy is
only for boxes without grounded faces.

Clouds are periodized along wrapped axes and tail-projected onto grounded
faces along the others. KDK wraps centers on periodic axes; a drift endpoint
that reaches a grounded face rejects the step. Diagnostics report grounded
outward flux and `seam_normal_flux_jumps` separately.

## Homogeneous Neumann faces

Set `neumann=true`, or a per-axis mask, for zero-flux field faces. The
periodic and Neumann masks must be disjoint; unselected axes are grounded.

```julia
mesh = CartesianAMRHierarchy((3, 3, 3), (6.0, 6.0, 6.0);
    periodic = (true, false, false), neumann = (false, true, false))
```

Neumann faces keep their Q1 masters and add no boundary load. A face
intersection belongs to the grounded set if any of its faces is grounded.

If every axis is periodic or Neumann, the constant potential is a null mode.
The origin master is gauged to zero and the residual is checked on every
master, including the gauge row. `periodic_neutrality=:require` demands exact
neutrality of particles plus background; `:neutralize` adds the compensating
uniform background. Particle weights are never changed.

Along a Neumann axis the cloud is folded back by even reflection at both
faces: deposition uses triangular images centered at `x` and `-x` with
period `2L`, so the full charge stays in the box. Only periodic axes wrap
particles; reaching a nonperiodic face rejects the step.

The Neumann condition is weak. `neumann_outward_flux` (over
`neumann_boundary_faces`) reports the actual one-sided discrete flux, which
need not vanish at finite resolution. For gauged boxes, `full_gauss_residual`
and `gauge_residual` report the weak equation.

## Prescribed outward displacement

Pass `neumann_flux=((lower_x, upper_x), (lower_y, upper_y), ...)` to prescribe
outward normal displacement on Neumann faces. A positive value points out of
the domain on both lower and upper faces. Entries on periodic and grounded
axes must be zero. Each face takes a constant density or its corner values:
two in 2D, four in 3D, with tangential axes in ascending order and the first
varying fastest (a 3D y-face is `(x0z0, x1z0, x0z1, x1z1)`). Values are
interpolated linearly (2D) or bilinearly (3D). Integer, rational, Float32 and
Float64 inputs are kept exactly. Equal corners reduce to a constant; an
all-zero profile selects the homogeneous case.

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

With `D = -epsilon * grad(phi)` and `div(D) = rho`, the weak problem is

```text
K * phi = b - N
```

where `b` holds volume and particle sources and `N` pairs the prescribed
displacement with each Q1 test trace, integrated exactly with one-axis mass
weights `h/3` and `h/6`. Without a conductor, total particle plus background
charge must equal total outward flux: `:require` checks this, `:neutralize`
adjusts the background. With a grounded axis, the conductor reaction closes
the balance and fixed electrode voltages may coexist with the flux.

Field energy is `integral(epsilon * |E|^2 / 2)`. A fixed flux does no net
work over a step. The `neumann` diagnostic reports densities, prescribed and
represented face displacement and the master load;
`inventory.prescribed_neumann_flux` gives the total.

## Completed-state Neumann profile change

`set_neumann_flux!(st, species, flux)` changes the profile after `init!`,
between steps or regrids. Mesh, particles, step count, time and `dt` are
kept; the Gauss field is re-solved on the same mesh. A gauged box requires
the same total outward flux before and after. Reapplying the same canonical
profile does nothing.

With `phibar` the mean of the two master potentials, `ΔN` the change in
Neumann load and `Δr` the change in residual `r = K*phi - b + N`:

```text
U_after - U_before = -phibar . ΔN + phibar . Δr
```

The `neumann_transition` diagnostic records the Neumann pairing, conductor
reaction work and free-row residual work, plus cumulative work and the change
count. This exchange is kept separate from physical-step and mesh work. A
rejected change leaves the state untouched.

## Fixed electrode voltages

`electrode_gradient` sets an affine voltage `Φ(x) = electrode_gradient ⋅ x` on
conducting faces; slopes on periodic and Neumann axes must be zero. For
plates normal to axis 2 with axis 1 wrapped, `(0, ΔV/L₂)` applies voltage
difference `ΔV`.

`electrode_corners` instead gives one voltage per box corner, first coordinate
fastest: `(V00, V10, V01, V11)` in 2D, and in 3D the lower-z plane's four
values before the upper plane's. This defines one multi-affine voltage in the
box; for example `(0, 0, 0, 1)` gives `Φ = (x/L₁)(y/L₂)`. Corners paired along
a periodic or Neumann axis must match. Affine slopes and corner voltages are
mutually exclusive, and nonzero values must survive conversion to `T`.

Both lifts are harmonic and exact on the Q1 mesh. `phi` stores the correction
on free rows; the total field is `-grad(phi + Φ)` in kicks, queries and
adaptation. The electrode does work

```text
W_e = -Φ' * (b1 - b0)
```

per step, with `b0`, `b1` the endpoint sources, and
`total_defect = ΔK + ΔU - W_e`. The `electrode` diagnostic reports the lift's
field energy, reaction, and last and cumulative work.

## Completed-state dielectric change

`set_dielectric_permittivity!(st, species, permittivity)` changes the active
relative permittivity using the constructor's format. A uniform unit value
selects the vacuum operator. Particles, clock, conductor voltages and Neumann
displacement stay fixed; Gauss is re-solved on the current mesh. Physical
steps and compatible regrids can be interleaved with further changes. A
change after a witnessed regrid or an existing boundary history joins the
coupled history described next.

With full master potentials `u0, u1`, operators `K0, K1`, fixed free source
`f = b - n` (volume source minus Neumann load), residuals `rj = Kj*uj - f` and
`C = u0'(K1 - K0)u1 / 2`:

```text
U1 - U0 = (u0 + u1)'(r1 - r0)/2 - C
        = (u1 - u0)'(f + (r0 + r1)/2) + C
```

The `material_transition` diagnostic separates material work `-C`, conductor
work and free-row residual work.

## Coupled material and boundary profiles

`set_electrostatic_boundary_profiles!(st, species, flux, corners; permittivity)`
changes Neumann flux, electrode corners and (optionally) the dielectric in one
solve. Omit `permittivity` to keep the current material; pass `1` for vacuum.
Pass the current flux or corners to keep them. `corners = nothing` removes an
active corner bias (grounded fallback). A gauged box needs equal total outward
flux before and after.

With loads `N0, N1`, `rj = Kj*uj - b + Nj`, bars for means and `Δ` for
endpoint differences:

```text
ΔU = -ubar'ΔN + ubar'Δr - C
   = Δu'(b - Nbar + rbar) + C
```

The `profile_transition` diagnostic separates Neumann, conductor, free-row and
material work. The jump in electrode reference is excluded from physical-step
electrode work. For histories that crossed between vacuum and a dielectric,
`profile_transition.first_vacuum_transition` records the first crossing and
the electrode diagnostic reports `regrid_reaction_change`.

## Completed-state corner voltage change

`set_electrode_corners!(st, species, corners)` activates, changes or (with
`nothing` or all zeros) removes a multi-affine conductor profile at a
completed state, keeping the Neumann data fixed. Activation or removal needs
at least one conducting axis and a zero affine gradient; a model built with a
nonzero `electrode_gradient` keeps that bias. The `electrode_transition`
diagnostic (single change) or `boundary_transition` diagnostic (repeated or
combined changes) separates conductor and free-row work from the electrode
reference jump. `electrode.cumulative_work` keeps reporting physical-step
work after removal.

## Programmed corner voltages

On a vacuum mesh with a conducting axis, set an `electrode_program` in the
constructor. This 2D example raises the right plate voltage at completed
step 8 and returns to zero at completed step 16.

```julia
program = (
    steps = (0, 8, 16),
    corners = ((0.0, 0.0, 0.0, 0.0),
               (0.0, 0.1, 0.0, 0.1),
               (0.0, 0.0, 0.0, 0.0)),
)
st = AdaptiveCompositeElectrostaticPIC(mesh, species; clouds, electrode_program=program)
init!(st, species)
```

Knots are strictly increasing global step numbers beginning at zero. The
physical clock advances by one fixed duration for each successful step.
Identical consecutive samples leave the boundary phase and ledger intact.
The profile is constant between knots and holds its final value beyond the
last knot. Samples use the conducting box's corner order and must be
constant along periodic and Neumann axes. Choose this option in place of
fixed electrode voltages. Any prescribed Neumann data stay fixed.

At a knot, the entire particle step uses the preceding profile. The
conductor then changes voltage at the completed boundary, with particles
held fixed for the new field solve. The step and solve publish together.
The `boundary_transition` diagnostic distinguishes conductor and free-row
residual work from the reference jump. The `electrode` diagnostic separately
retains accumulated physical-step work, including through zero-voltage
intervals. Regrids preserve the active knot and global clock.

Schema 22 binds the canonical program and replays the latest boundary and
regrid witnesses. Construct a fresh restore target with the same program.
The saved step selects its active profile for raw and archive restore.

## Piecewise-constant relative permittivity

`permittivity` accepts a positive finite scalar, a tuple of diagonal
components, or a symmetric positive definite matrix (or tuple of row tuples)
in mesh axes. A vector gives one value per initial leaf in `mesh.addresses`
order. Coefficients are kept exactly; a diagonal matrix reduces to a tuple and
equal components to a scalar. Omission or all-unit values select vacuum. The
law is `D = epsilon * E`.

```julia
mesh = CartesianAMRHierarchy((3, 4), (3.0, 4.0); periodic=(true, false))
epsilon = [index[2] <= 2 ? 1 : 4 for (_, index) in mesh.addresses]
```

This places an interface at mid-height in y. With `electrode_gradient =
(0.0, 0.25)` (unit voltage across the plates) and no free charge,
`D_y = -2/5` on both sides, `E_y = -2/5` below and `-1/10` above.

Leaf stiffness integrates `sum(epsilon[d,e] * ∂d N_a * ∂e N_b)` exactly,
including mixed-derivative blocks. Kicks use `E = -grad(phi)`; energy is
`sum_leaf integral(E·D)/2`. With voltage bias `v` on conductors, the solve
checks free rows of `K*(u + v) - b + N`. For a fixed mesh with
`c = (K*v)'(u1 - u0)`:

```text
source_work = -((u0 + u1)/2)'(b1 - b0) - c
electrode   =  c - v'(b1 - b0)
```

Refinement inherits the containing material. Coarsening may merge only
leaves with identical material tensors: explicit regrids across unlike media
are rejected and automatic marking skips those coarsenings. The `dielectric`
diagnostic reports leaf coefficients and integrated displacement at
boundaries, seams and interior fragments.

## Steps, adaptation and actual work

A step is half-kick, full drift, one endpoint solve and half-kick, using the
Boris kick with `B = 0`. On an unchanged mesh without bias, endpoint sources
`b` and potentials `u` give

```text
W_rho        = -(u1 + u0)'(b1 - b0)/2
D_field      = ΔU + W_rho
D_kick       = ΔK - W_F
D_trajectory = W_F - W_rho
D_total      = ΔU + ΔK
```

where `W_F` is the half-kick force power. Over a run,
`H - H0 = physical_defect + mesh_work`, with
`physical_defect = field_defect + kick_defect + trajectory_defect`.

`regrid!(st, species, mesh)` accepts a balanced mesh on the same base and
domain, keeps every particle, re-deposits and re-solves. The energy change is
recorded as signed `mesh_work`; it is not an energy-conserving remap.
Regridding to the same topology is a no-op.

`adapt!(st, species; refine_threshold, coarsen_threshold, max_level,
buffer=1)` requires `0 <= coarsen_threshold < refine_threshold` (both may be
zero). It tags cells with an undivided-curvature heuristic on the current
field, coarsens complete low families, refines and buffers high cells, closes
2:1 balance and re-solves once. It is a heuristic, not an error estimator, and
never runs inside a step.

## Failure and persistence

Each operation holds an exclusive guard and checks everything before
publishing; a failure leaves the public state unchanged. Concurrent external
mutation and unsafe pointer aliasing are unsupported.

`save_checkpoint(path, st, species)` / `load_checkpoint!(st, species, path)`
write raw files and `archive_run(path, st, species; ...)` /
`load_archive!(st, species, path)` write checksummed archives. Saved state is
the policies, current topology, particles, `phi`, phase, ledgers and any
history needed for replay; derived geometry and solver scratch are rebuilt.
The restore target uses the final boundary and material profiles for manual
changes, or the matching program for scheduled electrodes. Restore
validates the recorded schema against the target, including the schema-specific
checks for earlier supported payloads. Cross-Julia bitwise portability is not
guaranteed.

Each save and restore checks the active solution against a cold solve
with the recorded tolerance and iteration limit. It reuses the assembled
operator and charge, and skips a duplicate solve when the latest remesh
or profile replay already proved that endpoint. A zero right hand side
requires zero iterations and a zero correction. These checks add at most
one solve to each checkpoint operation. Ordinary steps keep their usual
solve count.

Exact replay depends on the floating-point reduction order. A different
CPU, BLAS library or BLAS thread count can change the result. The reader
refuses a mismatch even if the field meets the residual tolerance.
Earlier folded work totals and remesh summaries without the original
particle distribution retain their ledger and residual checks.

The package conjugate gradient solver and the earlier Krylov 0.10 solver
share the same checkpoint format. Restore checks the saved status against
the solver's stopping rule. For a Krylov receipt it reconstructs the
initial Jacobi residual to distinguish an exactly zero inner product
from convergence within tolerance. Krylov also recorded its iteration
limit message when the last permitted iteration succeeded. Replayed
solves must reproduce the potential and every numerical field exactly.
Repeated copies of one solve must agree on the status as well. A resave
preserves earlier messages. New solves use the package solver's message.

The kind is chosen by `_ace_checkpoint_kind` in
`src/io/adaptive_composite_electrostatic_checkpoint.jl`. Programmed electrodes
use schema 22 at every phase. Completed-state histories (11–19) take
precedence for other configurations. Otherwise the first match in the order
21, 20, 9, 8, 7, 6, 5, 4, 3, 2, then 1 applies.

| Schema | Kind | State |
|---|---|---|
| 1 | `:adaptive_composite_es`, `:mixed_adaptive_composite_es`, `:periodic_adaptive_composite_es` | Grounded, mixed periodic/grounded, fully periodic |
| 2 | `:biased_adaptive_composite_es` | Affine electrode, no Neumann axes |
| 3 | `:neumann_adaptive_composite_es` | Homogeneous Neumann axes |
| 4 | `:corner_biased_adaptive_composite_es` | Corner electrode voltages |
| 5 | `:dielectric_adaptive_composite_es` | Scalar dielectric |
| 6 | `:flux_neumann_adaptive_composite_es` | Constant Neumann flux |
| 7 | `:profiled_flux_neumann_adaptive_composite_es` | Corner-profiled Neumann flux |
| 8 | `:orthotropic_dielectric_adaptive_composite_es` | Diagonal dielectric |
| 9 | `:tensor_dielectric_adaptive_composite_es` | Full tensor dielectric |
| 11 | `:neumann_series_adaptive_composite_es` | Repeated Neumann changes |
| 12 | `:electrode_transition_adaptive_composite_es` | First corner-voltage change |
| 13 | `:boundary_series_adaptive_composite_es` | Combined or repeated Neumann and corner changes |
| 14 | `:dielectric_transition_adaptive_composite_es` | One dielectric change |
| 15 | `:dielectric_series_adaptive_composite_es` | Repeated dielectric changes or a later regrid |
| 16 | `:coupled_profile_series_adaptive_composite_es` | Coupled material and boundary history |
| 17 | `:vacuum_dielectric_profile_series_adaptive_composite_es` | History crossing vacuum and dielectric |
| 18 | `:corner_profile_series_adaptive_composite_es` | Corner bias activation or removal |
| 19 | `:witnessed_regrid_adaptive_composite_es` | Latest ordinary regrid before any profile change |
| 20 | `:harmonic_adaptive_composite_es` | Prescribed harmonic field |
| 21 | `:profiled_harmonic_adaptive_composite_es` | Time-profiled prescribed harmonic field |
| 22 | `:programmed_electrode_adaptive_composite_es` | Corner voltage program and completed-step transitions |

Transition histories keep the latest transition, latest regrid and last
physical step as replayable witnesses; older exchanges are folded into exact
cumulative totals.

## Reference solutions

Analytic cases that the exact Q1 discretization reproduces:

- All-Neumann 4×4 square, no charge, unit permittivity,
  `neumann_flux = (((0,-1),(0,1)), ((0,-1),(0,1)))`: `phi = -x*y/4`, `U = 16/3`.
- Unit square, `u = x`, periodic transverse sides, scalar permittivity 2 → 3:
  `ΔU = 1/2`, conductor work 1, material work -1/2.
- Charge-free box, tensor `[2 1; 1 3]`, x faces at `phi = x`, y-face outward
  displacement `(+1, -1)`: `E = (-1, 0)`, `D = (-2, -1)`.

## Charged dielectric interface

Run `julia --startup-file=no --threads=1 --project=. benchmark/adaptive_dielectric_mode.jl`.
In a unit square the right half has twice the resolution of the left.
The plates at x = 0 and 1 hold 0 and 1/4. A unit-charge marker has half-width
1/4 along x and one period along y, so its periodic images sum to a uniform
transverse density. For marker position X and cumulative triangular charge Q,
`D(x) = D(0) + Q(x-X)`, with `D(0)` set by the plate voltage. Each Q1 test
has constant x derivative along x within a leaf, so the exact mean field
on that leaf gives the discrete solution.

On 4, 8 and 16 base columns, the campaign checks the fields and energy,
changes the left permittivity from 1 to 2 with the right held at 4, then
coarsens the right half. It separates material work, plate work from
`-ΔD(1)/4` and mesh work. A separate 4-column run crosses the interface
in 4, 8 and 16 steps. Its reference integrates the charge in each strip
against the strip field and advances that force with RK4. The gates require
energy orders between 1.7 and 2.01 and orbit orders within 0.2 of two.
This case covers a scalar interface aligned with the mesh in 2D.

[The hosted campaign](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/49452559622/job/152229382238)
measured energy orders of 1.765 and 1.947. The orbit orders were 2.001 and
1.999. The plate work for the material change was 0.0944444 on every mesh.
The same job passed 765 regression checks.

### Two clouds crossing in opposite directions

The [graded and uniform comparison](../benchmark/measurements/amr_orbit_2026_12_27/README.md)
uses the same plates and two oppositely charged species with unequal
weights and masses. Both centers cross the dielectric jump. An independent
Python solver integrates the continuous field in each material and
the projected field on each strip. Across 18 runs, temporal orders
were 1.966–2.002. The difference between the graded and uniform orbits
fell from 1.21 × 10⁻³ to 6.01 × 10⁻⁵ over two refinements, with orders
2.196 and 2.132. The finest errors against continuous space and RK4
were 8.08 × 10⁻⁵ and 2.12 × 10⁻⁵. Both meshes repeated the second
half of the 16-step trajectory from raw and archive files at the
middle resolution. The meshes stay fixed and the clouds are uniform
along the periodic axis.

## Tests and scope

The tests of the model use Float64 in 2D. They compare the motion of a few
particles with the exact solution of the discrete equations.

- `test/models/adaptive_composite_electrostatic.jl`: grounded, periodic and
  insulated walls and their mixtures, with background charge, harmonic field,
  electrode voltages and prescribed flux, and restarts.
- `test/models/adaptive_composite_adaptation.jl`: `adapt!`, invalid options and
  failed operations.
- `test/models/adaptive_composite_harmonic_profile.jl`: impulse and work of the
  harmonic field.
- `test/models/adaptive_composite_profile_transition.jl`,
  `adaptive_composite_flux_transition.jl`,
  `adaptive_composite_material_transition.jl` and
  `adaptive_composite_tensor_transition.jl`: voltages, voltage programs, flux
  and dielectric materials that change between the steps, across regrids and
  restarts.
- `test/meshes/cartesian_amr_hierarchy.jl`,
  `test/coupling/cartesian_composite_cloud.jl` and
  `test/fields/cartesian_composite_poisson.jl`: the mesh, the clouds and the
  field solve in 2D and 3D, also with Float32.

The interface campaign exercises fixed plate bias and a dielectric change.
Continuous electrode and material profiles, particle wall events, EM coupling,
subcycling and distributed or GPU execution remain outside this solver's scope.
See [the support matrix](OPENCODE_SUPPORT_MATRIX.md) for status.

## Package gates

Record of P23 for the [gates of every package](OPENCODE_IMPLEMENTATION_HANDOFF.md#acceptance-contract-for-every-package).
It covers static and adaptive composite electrostatics on one CPU process, with
grounded, insulated and [periodic](PERIODIC_ADAPTIVE_COMPOSITE_ELECTROSTATIC.md)
walls, electrodes and dielectrics. Several ranks and adaptive electromagnetic or
hybrid models belong to P24.

| Gate | Result | Evidence |
| --- | --- | --- |
| G1 model | pass | Equations, clouds, boundary exchanges, work, precision and limits are in this guide and in the periodic one. |
| G2 architecture | pass | One mesh, one cloud and one constrained field solve serve all walls and materials. |
| G3 discriminators | pass | [Seeded faults](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/51377756774): 49 of 60 noticed in the mesh, the clouds and the field solve, and 45 of 60 in the time step. The others widen a search, remove a repeated check, slow the solver down, or are covered by the tests of the mesh and of the static model. |
| G4 independent result | pass | Tests compare the motion with the exact solution of the discrete equations for every wall. The [charged dielectric interface](#charged-dielectric-interface) reaches second order in space and time, with plate, material and mesh work. |
| G5 failure | pass | `test/models/adaptive_composite_adaptation.jl` checks that a failed step or regrid changes nothing. |
| G6 persistence | pass | Restarts across regrids, voltage programs and material changes are exact, and damaged files are refused. |
| G7 compiler and CI | pass | [Full CI](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/51498032466) passed at `ebe701de`. |
| G8 backends | not applicable | This model is serial. Several ranks belong to P24. |
| G9 resources and review | pass | COMPOSITE-COST-001 and COMPOSITE-COST-002 in the [cost record](DEEP_DEBUG_TRACKER.md) give paired times and allocations with equal bits for the static and the adaptive model. In the [last run](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/51397425032) a start took 0.97 s, a step 0.11 s, a regrid 1.47 s, saving 0.68 s and loading 0.65 s, with a peak of 5.0 GB in the process. |
| G10 documentation | pass | This guide, the periodic guide, [package status](OPENCODE_PACKAGE_STATUS.md) and [support matrix](OPENCODE_SUPPORT_MATRIX.md). |
