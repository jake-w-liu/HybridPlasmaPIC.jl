# Static composite electrostatic PIC

`StaticCompositeElectrostaticPIC` is a serial CPU, 1D longitudinal,
nonrelativistic electrostatic PIC on a fixed nested 2:1 interval hierarchy. It
solves one global Neumann problem on the composite mesh and advances all
particles synchronously. For regridding, multidimensional or periodic composite
solves, and electromagnetic or hybrid adaptive models, see
[dynamic composite ES](DYNAMIC_COMPOSITE_ELECTROSTATIC.md),
[Cartesian adaptive ES](ADAPTIVE_COMPOSITE_ELECTROSTATIC.md),
[adaptive Yee EMPIC](ADAPTIVE_YEE_EMPIC.md) and
[adaptive Yee hybrid PIC](ADAPTIVE_YEE_HYBRID_PIC.md).

## Mesh

`StaticAMRHierarchy1D(nbase, L, refinements=())` builds static patches on
`[0,L]`. Each refinement is `(parent_patch, first_parent_cell, last_parent_cell)`.
Parents precede children, siblings cannot overlap, and adjacent valid leaves
satisfy 2:1 balance. Geometry is exact rational arithmetic on the original
finite positive Float32/Float64 `L`. Only valid leaves carry field degrees of
freedom; covered coarse values are derived, shared vertices occur once, and
there are no ghost cells or per-level solves.

## Model and particles

```julia
sim = StaticCompositeElectrostaticPIC(mesh, species;
    shape=YeeTriangularCloud(a), background_charge=0, left_plate_charge=0)
init!(sim, species)
step!(sim, species, dt)
report = composite_electrostatic_diagnostics(sim, species)
Epatch = patch_electric_field(sim, patch_id)
```

- `species` is an ordered vector of Vector-backed `ParticleSet{1,T}` at mesh
  precision. Charge may have either sign; mass is positive; weights are
  nonnegative macro-particle numbers; transverse velocities stay zero.
- Zero-weight particles are tracers: they feel the field but deposit no charge
  or kinetic energy.
- Particle centres must stay strictly inside `(0,L)`. Coarse/fine interfaces
  may be crossed; physical walls are not (no reflection, absorption, injection
  or collisions in this family).
- The cloud half-width `a` is fixed and does not shrink with refinement.
- Each species' q/m type and bits are fixed at construction. `init!` may rebind
  new owner objects, counts, weights and provenance with the same ordered
  factors; it prepares the whole binding before publishing. Call `init!` after
  editing phase space.

Units: epsilon0 = 1 and unit transverse area.

## Field solve

For leaf width `h` and the cloud's cumulative integral `A`, a particle's nodal
charge coefficients are `1-A[1]`, the adjacent differences of `A`, and
`A[end]`. They are nonnegative and sum to one. Background charge uses nodal
dual volumes (half widths at the ends, sums of adjacent half widths inside).

Two isolated free plates close the system. The left plate charge is fixed; the
right plate is derived so the total is zero:
`right = -left - background*L - sum(q*w)`. With leaf–node incidence `R` and
`H = diag(h)`:

```
K = R' inv(H) R,   E = -inv(H) R phi,   -R' E = rhs,   phi[1] = 0 (gauge)
```

The system is solved by exact rational elimination; E and phi are each rounded
once to `T`. A nonfinite required field or potential rejects. E is stored on
valid leaves and phi on unique vertices. `patch_electric_field` returns a fresh
vector for one patch, with covered values derived from the leaves.

## Time step

`step!` is kick–drift–kick: half kick, full drift, one composite field solve,
half kick. The particle force is `sum(h*E*g)` with `g` the cloud derivative,
applied through the exact rational Boris map with `Q(dt)/2`.

- The first accepted positive `dt` fixes all later `dt`.
- `dt = 0` validates state and returns without solving.
- A nonzero `dt` that rounds to zero, or a clock that does not advance, rejects.
- Nearest rounding and gradual underflow are required.
- A zero-field rest-mode bound is enforced:
  `dt^2 * min(1/hmin, 1/a) * sum(q^2*w/m) < 4`. It is not a general stability
  theorem.
- A conservative wall-exclusion tube rejects any step in which a particle
  could reach a physical wall.

All checks and candidates are prepared privately; a rejected call leaves
particles, fields, histories, binding and clock unchanged. One call at a time.

## Diagnostics

`composite_electrostatic_diagnostics` returns exact charges, current, leaf
field and kinetic energy, all-node Gauss and constitutive residuals, and the
last `StaticCompositeESReport`. With `I = sum(q*w*(Anew-Aold))` and
`W = sum(h*(Eold+Enew)*I)/2` the report holds

- `field_solve_defect = ΔU + W`
- `particle_work_defect = ΔK - W`
- `total_energy_defect = ΔU + ΔK`
- `max_gauss_residual`, `max_constitutive_residual` and per-interface
  `interface_crossings`.

None is forced to zero. Refinement breaks translation symmetry, so interface
self-force and fixed-width convergence must be measured.

## Checkpoint and archive

`save_checkpoint`/`load_checkpoint!` write schema 1 of the
`:static_composite_es` family: mesh, source and factor configuration, all
particles, E, phi, the derived right plate charge, clock, fixed `dt`, last
current and report. Only initialized states are saved; particle bins and solve
storage are rebuilt. Restore requires the same configuration and bound owners,
validates everything before publishing, and restores fields verbatim without
reinitializing. `archive_run`/`load_archive!` use the checksummed run container
and the same restore; `rng_seed` is provenance only (the model has no RNG).

## Performance and validation

The implementation prioritizes exact checks: it rebuilds the static layout to
validate caches, and field/report work allocates exact rationals. No
zero-allocation or speed claim is made.

Tests: `test/models/static_composite_electrostatic.jl`. Interface self-force,
refinement convergence, independent-code comparison and resource measurements
are open.
