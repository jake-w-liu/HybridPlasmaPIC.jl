# Adaptive Yee topology and conservative restriction

`AdaptiveYeeTopology(mesh)` builds the oriented vertex, edge, face and leaf
complex of a 2:1-balanced 3D `CartesianAMRHierarchy` in `Float32` or
`Float64`. Axes are periodic or homogeneous perfectly conducting (PEC)
walls. Neumann axes are rejected. Coarse/fine interfaces keep their actual
face tiles. Each tile is shared by both incident leaves with opposite
outward signs, and periodic seams are paired faces. An edge split requested
by one face is applied on every face that shares the edge. The object owns
its arrays; treat them as read-only.

Source: `src/meshes/adaptive_yee_topology.jl`,
`src/fields/adaptive_yee_transfer.jl`.

## Discrete operators

Electric values are line integrals along positive coordinate directions.
Magnetic values are fluxes through faces with positive-axis normals.

- `adaptive_yee_gradient(topology, node_values)` returns oriented vertex
  differences on edges.
- `adaptive_yee_curl(topology, edge_integrals)` returns face circulations.
- `adaptive_yee_divergence(topology, face_fluxes)` returns the net outward
  flux per leaf, ordered like `topology.addresses` and
  `topology.cell_volumes`.

The constructor checks that face area is complete on both sides of every
leaf direction and that face and leaf boundaries close. As a result,
curl∘gradient and divergence∘curl are exactly zero in the returned rational
arithmetic. Interior and periodic fluxes cancel between adjacent leaves. A
wall face belongs to one leaf.

## Geometry and restart

The electric mass matrix and the interior Whitney and Raviart–Thomas
shapes require choices of paths and reference faces. A periodic copy of a
vertex can have a very different global index. Each leaf therefore lifts
its vertices into its own closed box, starts the edge tree at the lowest
corner and visits neighbours in lexicographic coordinate order. Face
tiles follow the axis, outward sign and starting corner. A translation by
whole base cells carries these choices with the mesh. The
[translation checks](../benchmark/measurements/adaptive_translation_2026_12_27/README.md)
compare the resulting cochains, deposited current, path averages and work.

Earlier runs used global vertex and face indices. Changing these choices
can change stored field energy and the force on a particle even when the
leaf addresses and all the cochains agree. Continue an earlier raw
checkpoint or archive with the original geometry. For example, given a
matching mesh and single-rate vacuum checkpoint, use

```julia
topology = AdaptiveYeeTopology(mesh; legacy_numbering=true)
model = AdaptiveMaxwellVacuum(topology)
load_checkpoint!(model, "vacuum.chk")
```

Pass the same keyword to `AdaptiveYeeCoupling` for prescribed paths and
EMPIC, or directly to `AdaptiveYeeHybridPIC` and `AdaptiveYeeHallInduction`.
For sourced Maxwell, build the field from `coupling.topology`. For
multirate Maxwell, including CUDA, supply the historical topology when
creating the solver.

The outer schema numbers retain their meaning. The nested CPU Maxwell
field policy ends in `_v2` for the local convention and `_v1` for the
historical convention. Hybrid configurations and the stored multirate
origin, including the CUDA origin, carry `geometry_policy = :leaf_local_order_v2`
for the local convention. Historical configurations omit that key. A
mismatch rejects the load before publishing state. Regridding, subsequent
steps and new saves preserve the selected convention throughout the run.

## Restrict a uniform Yee field

```julia
using HybridPlasmaPIC

lengths = (2.0, 3.0, 4.0)
mesh = CartesianAMRHierarchy((4, 4, 4), lengths, ((0, (2, 2, 2)),);
                             periodic=(true, false, true))
topology = AdaptiveYeeTopology(mesh)
reference = YeeGrid((8, 8, 8), lengths; boundaries=(:periodic, :pec, :periodic))
fields = YeeFields(reference)
cochains = adaptive_yee_restrict(topology, reference, fields)
circulation = adaptive_yee_curl(topology, cochains.electric)
outward_flux = adaptive_yee_divergence(topology, cochains.magnetic)
```

The uniform grid must have the same precision, domain and boundary mask,
and its cell counts must resolve the deepest dyadic level on every axis.
Fields must be finite and satisfy the homogeneous PEC wall values
(tangential E and normal B) of uniform Yee vacuum.

Restriction sums source edge integrals along each adaptive edge and source
face fluxes over each adaptive face tile. The stored Yee spacings convert
the intensive source values into exact extensive ones. This matches the
metric of the uniform difference operators even when `L/n` rounds. Any
divergence in the source field appears in the restricted leaf flux sums.

## Users and tests

This complex underlies the
[adaptive vacuum Maxwell solver](ADAPTIVE_MAXWELL_VACUUM.md), the
[charge-conserving sourced solver](ADAPTIVE_MAXWELL_SOURCED.md),
[adaptive Yee EMPIC](ADAPTIVE_YEE_EMPIC.md) and the
[adaptive Yee hybrid PIC](ADAPTIVE_YEE_HYBRID_PIC.md).
`test/meshes/adaptive_yee_topology.jl` checks the exact Stokes and Gauss
identities on a refined complex.
