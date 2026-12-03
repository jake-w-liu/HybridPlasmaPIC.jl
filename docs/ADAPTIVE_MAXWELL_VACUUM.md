# Adaptive Yee vacuum Maxwell

`AdaptiveMaxwellVacuum` evolves a source-free, synchronized 3D electromagnetic
field on a fixed [adaptive Yee topology](ADAPTIVE_YEE_TOPOLOGY.md).
Its reference permittivity is 1 and its reference permeability is `1/c²`.
The constructor also accepts linear, piecewise-constant materials.
Electric values are positive-axis edge integrals. Magnetic values are
positive-axis face fluxes.
The topology may wrap any axis. Other axes have homogeneous perfectly
conducting walls with zero tangential E and zero normal B. The solver owns
a detached topology and treats its derived geometry as read-only.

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

For the scalar material path, each leaf builds a positive electric and
magnetic Hodge. For either cochain degree, `R` maps a constant vector into local oriented integrals. A positive
diagonal reference weight `D` apportions the leaf volume among the actual
edge segments or face tiles. Electric weights use the tile fraction of a
leaf side and each segment's fraction of its tile side. Magnetic weights use
one half of the leaf volume on each opposing side, apportioned by tile area.
Both satisfy `Rᵀ D R = V I` exactly.

The consistent electric dual rows `Q` give the common face-tile corner
integral when applied to a nodal gradient. A spanning tree on the leaf's edge
graph corrects the discrepancy of `D R` at hanging vertices. The magnetic
dual rows are signed face-centroid offsets from the leaf center, using the
local periodic image. Both satisfy `Rᵀ Q = V I`. With
`P = I - R Qᵀ/V`, the local Hodge is
`M = Q Qᵀ/V + Pᵀ D P`. It is positive because its two terms control the
reconstructed constant and its remaining local variation. When `Q = D R`,
it reduces exactly to the diagonal reference weight. The field solver
checks constant-direction Gauss and reciprocal-curl consistency on the
assembled topology, including periodic seams and conductor intersections.

For the oriented incidence maps `G`, `C` and `D_cell`, the evolution is
`Ḃ = -C E` and `Ė = c² M_E⁻¹ Cᵀ M_B B`. The electric inverse uses the free
edge block. Exact rational conjugate gradients with positive diagonal
preconditioning apply only when that block is non-diagonal. The paired curl
preserves `D_cell B` and the bulk restriction of `-Gᵀ M_E E` in exact
arithmetic. A PEC wall contributes an independently reported nodal wall
charge. Diagnostics also report magnetic fluxes through periodic cuts and
the electric dual pairing with each constant closed direction admitted by
the boundary mask.

## Permittivity and permeability

Set `permittivity` and `permeability` to dimensionless relative coefficients.
Each accepts a strictly positive, finite scalar, a Cartesian diagonal
triple ordered as `(x, y, z)`, or a vector of either ordered by
`topology.addresses`. Use integers, rationals, Float32 or Float64 for the
coefficients. The model copies the profiles. Omitted coefficients and
all-unit profiles use the reference medium. A triple with equal components
is equivalent to its scalar.

```julia
epsilon = [level == 0 ? 1 : 3 for (level, _) in topology.addresses]
dielectric = AdaptiveMaxwellVacuum(topology; permittivity=epsilon, permeability=2)
```

With scalar profiles, the electric form weights each geometric block by
`εᵣ,ℓ`, and the magnetic form weights it by `1/μᵣ,ℓ`. If either profile
has unequal diagonal components on any leaf, both forms use the actual
Whitney electric and Raviart–Thomas magnetic reconstruction on the
conforming fan tetrahedra. A scalar or omitted profile on the other form
sets equal Cartesian weights within that fan form.

On each tetrahedron, an affine component with vertex values `F_a` pairs
with another with values `G_a` through
`V/20 * (sum(F_a)*sum(G_a) + sum(F_a*G_a))`. The electric form weights
these moments by the diagonal permittivity, and the magnetic form by the
reciprocal diagonal permeability. The magnetic dual and energy also use
the reference factor `c²`. The fan forms use the same edge and face lifts
as the particle gather. The PEC constraints use the free-edge and free-face
masks, and the KDK update uses the original incidence maps. Bulk electric Gauss uses
the free charge pairing of the displacement `M_E E`. Polarization is already
included in this displacement. A constant E can have displacement
divergence at a jump in permittivity. A constant B can have magnetic dual
curl at a jump in permeability. Construction checks the underlying
geometric identities with geometric forms. Diagnostics use the configured
forms and return detached `constitutive.permittivity` and
`constitutive.permeability` when either coefficient is active. Within that
record, `nothing` means the unit profile for that coefficient.
[Constitutive Hodge formulation, equations 4–10](https://arxiv.org/pdf/1409.0854#page=3)

## Time step and restart

One step applies a magnetic half-kick, an electric drift, and a magnetic
half-kick. Positive steps retain the first represented duration. They must
be strictly below the downward-rounded `maxwell_cfl(model)`. The bound
uses the absolute curl row sum of the weighted diagonal forms, a positive
comparison bound for each Hodge, and the requirement `h ω < 2`. The positive
scalar leaf coefficients multiply both each local Hodge and its diagonal comparison.
For uniform scalar coefficients, the squared-frequency bound scales as
`1/(εᵣ μᵣ)` from the reference medium. For the fan forms, each tetrahedron's
physical edge integral provides an electric lower bound using its tangential
permittivity, volume and squared length. Magnetic absolute row sums give an
upper comparison diagonal. Both are assembled before the same curl row-sum
bound is evaluated.

The staged update preserves the exact modified energy
`(Eᵀ M_E E + c² Bᵀ M_B B)/2 - h² c² (C E)ᵀ M_B (C E)/8`.
The source-free step checks this identity before rounding both fields once.
Diagnostics report the physical energies, the represented modified energy
and its signed publication-roundoff work. Gauss diagnostics are measured
from the represented fields, so rounding defects remain visible. A failed
step leaves fields and clock unchanged.

`save_checkpoint` and `archive_run` store detached fields, the fixed-step
clock and last roundoff work. Restore requires matching canonical leaf addresses,
lengths, periodic mask, speed, precision and constitutive profiles. The unit
medium uses the original schema 1, scalar constitutive profiles use schema 2,
and diagonal fan forms use schema 3. Restore checks the exact leaf coefficients
and policy before publication. The destination builds its Hodge from its
topology and configured profiles. Checkpoint admission also
replays the represented fixed-step clock. Supported storage is CPU Float32
or Float64 with nearest rounding and gradual underflow. Field vectors retain their
identity across successful steps and restarts. Use `init!` to replace
fields and reset the phase.

Runtime qualification should compare a uniform medium with its scaled
discrete dispersion, then refine a material interface against the
normal-incidence reflection and transmission coefficients. Check Gauss and
energy through that interface, reject mismatched restart profiles even when
their product agrees, and measure whole-step cost at matched accuracy.
Sourced Maxwell and EMPIC support completed-state regridding on the same
material regions. Runtime qualification of diagonal fan forms still needs
independent tetrahedral mass and spectrum checks, polarization-dependent
interface refinement, raw and archive replay, and whole-step cost.
Dispersive constitutive laws and distributed/device execution remain open.

[Charge-conserving adaptive Maxwell](ADAPTIVE_MAXWELL_SOURCED.md) uses the
same field map with integrated prescribed current and a nodal charge state.
