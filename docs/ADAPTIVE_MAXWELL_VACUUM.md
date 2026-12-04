# Adaptive Yee vacuum Maxwell

`AdaptiveMaxwellVacuum(topology; c=1, permittivity=nothing, permeability=nothing)`
evolves a source-free, synchronized 3D electromagnetic field on a fixed
[adaptive Yee topology](ADAPTIVE_YEE_TOPOLOGY.md). Electric values are
positive-axis edge integrals and magnetic values are positive-axis face
fluxes. Reference permittivity is 1 and reference permeability is `1/c²`.
Each axis is either periodic or a homogeneous perfectly conducting (PEC) wall
with zero tangential E and zero normal B. The model owns a detached copy of
the topology; treat its geometry as read-only.

```julia
using HybridPlasmaPIC

mesh = CartesianAMRHierarchy((4, 4, 4), (1.0, 1.0, 1.0), ((0, (2, 2, 2)),);
                             periodic=(true, false, true))
topology = AdaptiveYeeTopology(mesh)
model = AdaptiveMaxwellVacuum(topology)
reference = YeeGrid((8, 8, 8), mesh.L; boundaries=(:periodic, :pec, :periodic))
cochains = adaptive_yee_restrict(topology, reference, YeeFields(reference))
init!(model, cochains.electric, cochains.magnetic)
step_maxwell!(model, 0.25 * maxwell_cfl(model))
budget = adaptive_maxwell_diagnostics(model)
```

## Metric and constraints

For scalar media each leaf builds a positive electric and magnetic Hodge.
For either cochain degree, `R` maps a constant vector to the leaf's oriented
integrals and a positive diagonal weight `D` apportions the leaf volume among
its actual edge segments or face tiles, with `Rᵀ D R = V I`. Consistent dual
rows `Q` satisfy `Rᵀ Q = V I`. With `P = I - R Qᵀ/V`, the local Hodge is

```text
M = Q Qᵀ/V + Pᵀ D P
```

which is positive and reduces to `D` when `Q = D R`.

With incidence maps `G`, `C` and `D_cell`, the evolution is

```text
Ḃ = -C E,    Ė = c² M_E⁻¹ Cᵀ M_B B
```

The electric inverse uses the free-edge block, solved by exact rational
conjugate gradients when that block is not diagonal. In exact arithmetic the
update preserves `D_cell B` and bulk Gauss `-Gᵀ M_E E`. Diagnostics report PEC
wall charge, magnetic flux through periodic cuts, and the electric pairing
with each constant direction the boundary mask admits.

## Permittivity and permeability

`permittivity` and `permeability` are relative coefficients. Each accepts a
positive finite scalar, a diagonal triple `(x, y, z)`, or a vector of either
in `topology.addresses` order, as integers, rationals, Float32 or Float64.
Omitted or all-unit profiles use the reference medium; a triple with equal
components equals its scalar.

```julia
epsilon = [level == 0 ? 1 : 3 for (level, _) in topology.addresses]
dielectric = AdaptiveMaxwellVacuum(topology; permittivity=epsilon, permeability=2)
```

With scalar profiles the electric Hodge of each leaf is weighted by `εᵣ` and
the magnetic one by `1/μᵣ`. If either profile has unequal diagonal components
on any leaf, both forms switch to Whitney (electric) and Raviart–Thomas
(magnetic) reconstructions on the conforming fan tetrahedra. On each
tetrahedron, affine components with vertex values `F_a` and `G_a` pair as

```text
V/20 * (sum(F_a)*sum(G_a) + sum(F_a*G_a))
```

weighted by the diagonal permittivity (electric) or reciprocal permeability
(magnetic) ([constitutive Hodge formulation, equations 4–10](https://arxiv.org/pdf/1409.0854#page=3)).
Bulk Gauss uses the displacement `M_E E`, so polarization is included; a
constant E can have displacement divergence at a permittivity jump.
Diagnostics include `constitutive.permittivity` and
`constitutive.permeability` when either is active (`nothing` means unit).

## Time step and restart

A step is magnetic half-kick, electric drift, magnetic half-kick. The first
positive `dt` is fixed for the run and must be strictly below
`maxwell_cfl(model)`, a rounded-down bound from `h ω < 2` using curl row sums
and positive comparison bounds for each Hodge. For uniform scalar media the
squared-frequency bound scales as `1/(εᵣ μᵣ)`.

Each step preserves the modified energy

```text
(Eᵀ M_E E + c² Bᵀ M_B B)/2 - h² c² (C E)ᵀ M_B (C E)/8
```

exactly before rounding both fields once. Diagnostics report physical
energies, the represented modified energy and the signed rounding work. A
failed step leaves fields and clock unchanged. Use `init!` to replace fields
and reset the phase.

`save_checkpoint(path, model)` / `load_checkpoint!(model, path)` and
`archive_run(path, model)` / `load_archive!(model, path)` store fields, the
fixed-step clock and last rounding work. Restore requires matching leaf
addresses, lengths, periodic mask, `c`, precision and constitutive profiles.

| Schema | Medium |
|---|---|
| 1 | Reference (unit) medium |
| 2 | Scalar constitutive profiles |
| 3 | Diagonal fan forms |

## Scope

Storage is CPU Float32 or Float64 with nearest rounding and gradual
underflow. This model has no `regrid!`; for regridding on fixed material
regions use [charge-conserving adaptive Maxwell](ADAPTIVE_MAXWELL_SOURCED.md)
or [adaptive EMPIC](ADAPTIVE_YEE_EMPIC.md). Dispersive media and distributed
or GPU execution are not implemented. There are no dedicated tests for this
model in `test/`.
