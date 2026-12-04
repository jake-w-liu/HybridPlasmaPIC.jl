# NGP nearest-node boundary policy

For each represented logical coordinate, NGP chooses the nearest node
with ties toward the larger index and deposits or gathers with unit weight.
The periodic stencil then wraps the node index. A coordinate just below
half a cell belongs to the lower node. The same coordinate translated by
one cell moves the selected node by one cell.

The shared `_ngp_node` rounds using the ties-up rule before native integer
conversion. Evaluating `floor(s + 0.5)` would introduce an additional
rounding before the decision and can advance a point just below a tie.
CPU scalar/vector gathering, deposition and moments share the stencil.
Public Metal paths use the compatible NGP base conversion. CIC and TSC
retain their own shapes and tie policies.
[NGP stencil](../src/coupling/shapes.jl).

## Verification scope

The repair `df75656` passed recorded exact-revision CI. Independent
controls cover adjacent floats, exact ties, translation, periodic wrapping,
partition of unity and gather/deposit agreement. Actual Metal controls
cover the admitted device path. The pre-consolidation record at
`85fa93ec` retains the original failures and revision-scoped cost evidence.
[CPU controls](../test/test_ngp_boundaries.jl).
[Metal controls](../test/test_ngp_metal_boundaries.jl).
