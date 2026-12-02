# Rank-owned MPI/CUDA electrostatic PIC

`cuda_mpi_electrostatic_stepper` couples signed kinetic populations to a
periodic 1D electrostatic field on at least two MPI ranks. Each rank owns
its own CUDA device, contiguous mesh slab, and spatially owned particles.
The supported scope is Float64, three velocity components, CIC charge,
a matched piecewise-constant face gather, and synchronized velocity Verlet.
A uniform fixed background charge is optional. The normalized
permittivity is one.

Supply the same `(N,), (L,)`, constant timestep, background and ordered
species charge/mass pairs on all ranks. Each rank supplies only its own
initial ordinary host populations. Every population may be empty on any
rank. Rank `r` is zero-based and owns cells
`floor(r*N/P)+1 : floor((r+1)*N/P)`, where `P` is the communicator size.
The corresponding positions use `[0,L)`, with ownership defined by the
same represented CIC logical cell used during evolution.

```julia
using HybridPlasmaPIC
import CUDA, MPI

# Prepare the ordered, spatially owned Float64 host populations on each rank.
st = cuda_mpi_electrostatic_stepper((N,), (L,), local_species;
    comm=MPI.COMM_WORLD, dt=1e-3, background_charge=1.0)
init!(st)
step!(st)
budget = cuda_mpi_electrostatic_diagnostics(st)
save_mpi_checkpoint("slab-checkpoint", st)
close(st)
```

Construction duplicates the communicator to isolate its traffic. On a
shared-memory node, ranks select the node-local rank's CUDA ordinal. A
rank with one visible device selects that device. Physical parent UUIDs
must be distinct among ranks on the same node, including when a launcher
sets visibility or exposes MIG instances. Construction and all later
operations, including `close(st)`, are collective and use the same
operation order on all ranks. The owner restores the calling task's
CUDA stream and device context before publishing any successful step.

## Owned Gauss solve

Each cell and its right electric face share an owner. The nodal CIC
charge scatter contributes to the left node of the owning cell and its
next node. At the rightmost cell of a slab, that upper contribution is
accumulated into one device halo entry. Each rank sends that scalar to
its right neighbor and merges the scalar from its left into its first
node. The ordinary charge field contains the entire represented deposit
and the fixed background.

For a node `i`, the ideal periodic solve satisfies

```text
(Ex[i] - Ex[i-1]) / dx = rho[i] - mean(rho)
mean(Ex) = 0 .
```

Rank-local CUDA reductions produce the scaled charge contributions to
the mean. Actual local projected increments
`dx*(rho-mean(rho))` enter a device prefix scan. An MPI exclusive scan
of the rank-local tail values gives the integration constant of each
slab. The numerical global prefix tail is distributed linearly across
the cells to close the represented primitive at the seam. A global
scalar mean shift then fixes the electric gauge. The solve retains
all nonuniform modes, including an even-grid Nyquist. It communicates
only scalars and keeps the charge/field arrays on their spatial owners.
No global host or FFT solve is involved.

## Motion, ownership and publication

The first half kick uses the field at the old represented particle
cell. Particles drift and wrap with that velocity. A step requires
strictly less than half a cell of represented displacement and at most
one checked logical cell crossing. A departing particle can enter the
immediate left or right neighboring slab. The new owner participates
in the actual charge deposit and supplies the new field for the
second kick. Both transverse velocities retain their values.

CUDA mask scans compact stayers in original order. Only the actual
departures are packed on the GPU. Each packed particle has seven
64-bit words carrying x, all three velocities, weight, ID and tag.
The rank exchanges these records through ordinary checked host MPI
buffers and uploads arrivals to candidate device storage. Species
charge/mass are bound to the agreed ordered population index. At the
destination, the order is local stayers, records arriving from the
left, then records arriving from the right. The receipt reports
these actual particle payload counts separately from scalar control
and halo messages. The step copies no complete particle or field
arrays to the host.

Fixed step size, native normal-or-zero Float64, shape/ownership,
resident numeric range, packet lengths and species counts are checked.
Collective admission and device synchronization precede pointer and
phase publication. Expected candidate failures leave the last
accepted public fields, particles, clocks and transfer receipt intact
on all ranks. Communication, fatal resource or driver failures and
interrupts are outside this recovery contract. Displacement limits
alone provide no plasma stability guarantee. Refetch the local
`st.fields` and particle leaves after mutation.

## Diagnostics and restart

`cuda_mpi_electrostatic_host_snapshot(st)` explicitly copies only the
calling rank's owned state. The collective diagnostics likewise use
rank-local snapshots and combine scalar particle counts, energy and
means. The Gauss residual uses one accepted electric-face halo and
the global represented charge mean. Charge and field norms can vary
because atomic scatter and reduction trees round in execution order.

`save_mpi_checkpoint(dir, st)` writes checksummed rank shards into a
fresh generation on a shared filesystem. The rank-zero manifest
publishes only after all shards close. Prior generations are retained
for existing readers. `load_mpi_checkpoint!(st, dir)` requires the same
rank order, grid, slab layout, fixed timestep and species parameters.
Each rank verifies its shard and prepares changed-count replacements.
Restoring preserves its actual synchronized fields and particles
without evolving or reconstructing them. Use exclusive coordination
for checkpoint writers and trusted Julia serialization input.

The implementation needs actual multiple NVIDIA devices and qualified
MPI, cross-rank transport, restart, late-rejection, and matched-error
resource measurements. Arbitrary-distance migration, dynamic load
balancing, changed-layout restart, GPU-aware direct transport,
higher-dimensional domains and electromagnetic dynamics remain
separate capabilities.
