# Adaptive Yee topology and conservative restriction

`AdaptiveYeeTopology` builds the oriented vertex, edge, face and leaf complex
of a balanced 3D `CartesianAMRHierarchy`. It supports Float32 and Float64
geometry, with periodic axes and homogeneous perfectly conducting walls on
the remaining axes. Each coarse/fine interface retains its actual face tiles.
Each tile is shared by both incident leaves, which use opposite outward
signs. Periodic seams are paired faces. At shared edges, a split requested by
one face subdivides the corresponding edge on every incident face.

Electric degrees of freedom are line integrals along positive coordinate
directions. Magnetic degrees of freedom are face fluxes with positive
coordinate-axis normals. `adaptive_yee_gradient` returns oriented vertex
potential differences. `adaptive_yee_curl` sums oriented edge integrals into
face circulations. `adaptive_yee_divergence` sums oriented face fluxes into net
outward flux per leaf. Its result has the same ordering as `topology.addresses`
and `topology.cell_volumes`.

The topology constructor checks complete face area on both sides of every
leaf direction. It also checks that each face boundary closes at its vertices
and each leaf boundary closes at its edges. The gradient followed by curl,
and curl followed by divergence, therefore give exact zero in the returned
rational arithmetic. Adjacent leaves cancel interior and periodic flux
contributions when their outward sums are added. On a conducting wall the
face belongs to one leaf. Topology arrays are owned by the object and should
be treated as read-only.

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

The uniform reference must have the same precision, original domain and
boundary mask. Its cell counts must resolve the deepest dyadic grid on every
axis. The transfer validates finite fields and the same homogeneous
tangential E and normal B wall values as uniform Yee vacuum.

Restriction sums source edge integrals along each adaptive edge and source
face fluxes over each adaptive face tile. It uses the stored Yee spacings to
turn intensive source values into exact extensive quantities. This matches
the metric of the source difference operators even when division of a domain
length by its cell count rounded. Fine edges internal to a face and fine
faces internal to a leaf cancel with opposing signs. Any divergence already
present in the source field contributes to the restricted leaf flux sum.

This establishes the 3D primal geometry and transfer for a future adaptive
Maxwell evolution. The dual electric Hodge, electric Gauss and current
coupling, time evolution, subcycling, and integrator checkpoint state remain
open. Numerical convergence and measured resource acceptance are pending.
