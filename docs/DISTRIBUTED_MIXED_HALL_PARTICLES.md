# Mixed Hall particle coupling on pencils

The CPU PencilFFTs extension supplies collective CIC and TSC particle
operations on the two- and three-dimensional mixed
[Hall grid](DISTRIBUTED_MIXED_HALL_OPERATORS.md). Each rank owns whole SBP x
lines and a rectangular transverse tile. The lower-cell node determines
particle ownership for either shape. An empty rank can receive particles
and remote stencil requests. All ranks use the same shape, ordered species,
charge and mass values.

- Migration returns detached populations with positions, velocities,
  weights, IDs and tags. It wraps transverse coordinates to their canonical
  intervals before routing. The normal coordinate remains in the closed
  interval `[0, Lx]`. A particle whose x coordinate is outside that interval
  causes collective rejection. Boundary events belong to the time integrator.
- Moment deposition sends a single packet of signed charge and three
  charge-weighted velocity components to each receiving rank. The owner
  sums all contributions exactly before dividing by its nodal volume
  `Hx[i] * dy` in 2D or `Hx[i] * dy * dz` in 3D and rounding each component
  once. The caller validates the density floor and normalizes the three
  momentum densities to obtain bulk ion velocity.
- Electric and magnetic fields use one shared remote-node request and
  reply. Gathers use the same represented tensor weights as deposition.
  Both shapes fold stencil nodes onto the two physical x endpoints and
  wrap along the transverse axes. A folded entry contributes to its
  physical endpoint even when another stencil entry has the same index.
  Gather sums are exact until each component rounds to the grid precision.

The internal entry points are `_mixed_pencil_particle_layout`,
`_mixed_pencil_migrate_particles`, `_mixed_pencil_particle_moments` and
`_mixed_pencil_gather_particles`. Gather and moment deposition require
canonical positions on the actual owning rank. Operations stage their
returned arrays without modifying input fields or populations. Field and
particle payloads cover requests for remote stencil nodes, aggregated
remote contributions and migrating populations. The particle layer leaves time
advancement, wall and reservoir events, and restart to the coupled solver.

Runtime acceptance remains open. Compare owned results to the serial
mixed CIC and TSC kernels at both physical endpoints and across two-rank
periodic seams in 2D and 3D. Include a three-point stencil spanning
several transverse owners, charged particles on uneven partitions,
an empty source rank, signed momentum cancellation, repeated transverse
wraps and collective rejection of an out-of-domain x coordinate.
