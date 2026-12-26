# Adaptive full-f slab gyrokinetics

`AdaptiveSlabGyrokineticPIC` advances signed kinetic gyrocentres and their
self-consistent electrostatic field on a fully periodic 3D Cartesian AMR
hierarchy. It uses the physical magnetic moment and uniform-guide
characteristics of the [full-f slab model](SLAB_GYROKINETIC.md), with the
conforming Q1 field of the [adaptive composite electrostatic model](ADAPTIVE_COMPOSITE_ELECTROSTATIC.md).
This is a serial CPU solver for Float32 or Float64.

```julia
using HybridPlasmaPIC

mesh = CartesianAMRHierarchy((4, 4, 4), (8.0, 8.0, 8.0); periodic=true)
ions = GyrocentreSet{Float64}(2; q=1.0, m=1.0)
electrons = GyrocentreSet{Float64}(2; q=-1.0, m=0.1)
ions.X[1] .= (2.1, 5.9)
electrons.X[1] .= (2.2, 5.8)
ions.X[2] .= (1.0, 5.0)
electrons.X[2] .= ions.X[2]
ions.X[3] .= (2.0, 6.0)
electrons.X[3] .= ions.X[3]
ions.mu .= 0.02
electrons.mu .= 0.01
model = AdaptiveSlabGyrokineticPIC(
    mesh, [ions, electrons]; B0=1.0, permittivity=1.0, dt=1e-3, nring=16,
)
step!(model)
refined = CartesianAMRHierarchy(
    mesh.nbase, mesh.L, ((0, (2, 1, 2)),); periodic=true,
)
regrid!(model, refined)
report = slab_gyrokinetic_diagnostics(model)
```

The constructor returns a synchronized state. It retains the ordered population
objects and publishes accepted positions and parallel velocities into them.
Species factors, moments, weights, IDs and tags stay fixed. The sum
`Σₛ qₛ Σₚ wₛₚ` must be exactly zero and the signed populations must carry
positive total mass and nonzero absolute charge. The guide field and
permittivity are positive. Use `init!(model)` after editing positions or
parallel velocities. It resets the history on the active hierarchy.

## Ring coupling and field solve

Use coherent SI-form units. The physical moment
`μ=m v_perp²/(2 B0)` determines the fixed ring radius
`ρ_L²=2m μ/(q² B0)`. The physical ring is represented by equally spaced
perpendicular samples, independent of the leaf size. A zero-radius ring uses
one point. Samples are wrapped in exact coordinates and owned by a single
half-open leaf. The basis is continuous across hanging faces and periodic
seams. A derivative exactly on a face uses the canonical owning leaf trace.

Each sample distributes its fraction of marker charge through the leaf's
trilinear shape and the transpose of its hanging-node constraints. The
gyrocentre force averages the corresponding derivatives of the same
constrained potential. Exact partition and compression preserve the signed
charge all the way to the original master-node rows. The field energy is
the quadratic form for

```text
-∇·[diag(ε+χ, ε+χ, ε) ∇φ] = ρ_gc
χ = Σₛ mₛ Σₚ wₛₚ/(B0² V)
```

with the origin master fixed to zero and an original residual check at every
master, including the gauge row. `rtol`, `atol` and `maxiter` control the
existing composite solver. The measured polarization and vacuum energy
contributions sum to the full Q1 field energy. `composite_electric_field`
evaluates the represented field at a physical point.

The mover uses `Xdot=(Ey/B0,-Ex/B0,v_parallel)` and
`v_parallel_dot=q*Ez/m`, where the field is ring averaged. Each classical RK4
stage and the endpoint owns a new field solve. Choose the fixed macro interval
for orbit accuracy. The Q1 force can jump between cells and there is no
interface-crossing order or timestep certificate.

## Refinement and work

`regrid!(model, mesh)` keeps marker positions, velocities, moments, weights
and the clock. It transfers the old potential to the new master basis for a
work witness, then re-deposits the original rings and solves the destination
Gauss system for the accepted field. Pure refinement must reproduce the old
interpolant's energy exactly. Interpolation work and re-solve work sum to
the change of represented field energy and stay separate from time
integration work.

Use `adapt!(model; refine_threshold, coarsen_threshold, max_level, buffer=1,
max_leaves=typemax(Int))` to select mesh changes from the accepted ring deposits.
The indicator is absolute charged ring sample weight per leaf volume divided
by its domain average. The controller refines above the upper threshold,
coarsens complete low-density sibling groups below or at the lower threshold,
and uses the existing periodic 2:1 balance. The indicator measures sample
concentration and does not estimate discretization error.

`slab_gyrokinetic_diagnostics` returns detached fields, ownership counts,
nodal charge and residuals, kinetic and field energy, and the work ledger.
The macro receipt separates stage-weighted particle parallel work, midpoint
source work, field residual work and the remaining trajectory and kinetic
defects. The signed changes in total represented energy close exactly with
the separate evolution and remesh accounts.

The solver also retains the accepted potential, charge, residual and leaf
arrays. Queries, steps, saves and mesh changes reject edits to these arrays
even if the energy ledger still balances. Their backup storage is reused
while stepping on the same mesh. A new `init!` or restore recomputes the field.

## Restart and scope

Raw `save_checkpoint` / `load_checkpoint!` and `archive_run` /
`load_archive!` bind the origin hierarchy, run policy and exact fixed marker
metadata. Both writing and restoring reconstruct the accepted remesh
calendar and replay the latest remesh and latest active RK4 trajectory
before publication. If the mesh changes before the first step, its work
belongs to the mesh account. The first active step must explain all
evolution work. Rejected solves and transfers leave the current phase
available.

This solver covers periodic collisionless kinetic electrostatics in a
constant guide. Mirror and tokamak fields, parallel Ampère, nonperiodic
walls, collisions and distributed or device AMR require separate
implementations. Coarse–fine orbit accuracy, convergence and scaling
require numerical qualification.
