# Distributed solid-torus electrostatic PIC

Construct `distributed_toroidal_solid_electrostatic_pic(model; comm)`
collectively from compatible CPU `ToroidalSolidElectrostaticPIC`
configurations. Rank zero supplies the initialized serial state. Other
ranks supply the same mesh, geometry, particle charge, mass and original
weights. Both the regular and imported conforming meridian meshes are
supported. The model admits source-free trajectories with rejecting or
elastic stationary specular facets.

```julia
using HybridPlasmaPIC, MPI

# Each rank constructs a compatible model. Rank zero supplies the initial state.
distributed = distributed_toroidal_solid_electrostatic_pic(model; comm = MPI.COMM_WORLD)
step!(distributed, dt)
local_state = toroidal_solid_local_snapshot(distributed)
global_diagnostics = toroidal_solid_diagnostics(distributed)
save_checkpoint("torus.bin", distributed)
```

Call construction, stepping, snapshots, diagnostics and checkpoint operations
on every rank of the communicator in the same order. Rank zero must be able
to access the checkpoint or archive path. The original serial model and its
particles are independent of the distributed state after construction.

## Particle ownership and the field

For the represented toroidal turn `s` in `[0, 1)`, the zero-based owner is
`floor(ranks * s)` using the exact stored value. Sector boundaries belong to
the higher sector. The periodic seam maps to rank zero. Empty ranks and
jumps across multiple sectors are supported.

Each rank performs the opening electric half kick and the meridian orbit
for its owned particles. The orbit carries exact specific axial angular
momentum. The existing solid-torus geometry resolves free flight or elastic
facet contacts. After drift, particles route directly to their closing
sector. Their original population slots keep weights and provenance
associated with the same trajectories. Their new owners deposit the
integrated P1 charge and perform the closing kick.

Each owner sends its exact charge rows sparsely to rank zero. The number of
particles, the total charge and the total angular momentum must equal
their values before the drift. Rank zero then solves the common grounded
Poisson problem. All ranks receive the same exact assembled charge, represented
potential and field receipt. Each accepted step uses the shared serial
particle and field operators. Signed kick, drift, field and wall rounding
contributions use exact arithmetic on represented state. A failed
trajectory, field solve, migration or final accounting check rejects
collectively before publishing particle state and clock. A zero-duration
step leaves the current integer-time state in place.

The local snapshot contains owned Cartesian velocity views and canonical
slots and angular momentum. The global diagnostics report integrated
charge, kinetic and field energy, axial angular momentum, cumulative
signed work and the latest interval. Rank-ordered counts and owned charge
show the decomposition. The replicated state includes mesh and immutable
population weights and provenance. Dynamic particle rows stay sector-local
while advancing. The rooted field solve and MPI serialization limit
strong scaling at large mesh sizes or rank counts.

## Portable continuation

The raw checkpoint and archive use the serial solid-torus schema for the
chosen wall and mesh family. Rank zero assembles particle endpoints in
original slot order and validates the latest interval through the serial
checkpoint replay before publication. `load_checkpoint!` and
`load_archive!` validate the portable payload on rank zero, then assign
both retained endpoints to the destination communicator's sector layout.
A file can be opened by a matching serial model or by a distributed model
with a different rank count. To start directly from a file, give the
constructor `checkpoint=path` and optionally `archive=true` using compatible
serial configurations. The replay covers the retained interval and
the stored cumulative balance. The current scope uses immutable marker
inventories and has no absorbing, thermal or dissipative wall response
or self-consistent electromagnetic evolution.

`test/mpi/toroidal_solid_electrostatic.jl` runs the torus on four ranks with
rejecting and with specular walls. It compares every stored value and the
common file with the serial run.
