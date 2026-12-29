# Rank-owned MPI/CUDA electrostatic PIC

`cuda_mpi_electrostatic_stepper` couples signed kinetic populations to a
periodic 1D electrostatic field on at least two MPI ranks. Each rank owns
its own CUDA device, contiguous mesh slab, and spatially owned particles.
The implementation uses Float32 or Float64, three velocity components
and synchronized velocity Verlet. Qualification on distinct physical
GPUs is pending for both precisions. Nodal charge and face gather use
either CIC with constant
face weights or TSC with linear face weights.
A uniform fixed background charge is optional. The normalized
permittivity is one.

Supply the same `(N,), (L,)`, constant timestep, background, particle
shape, migration and source policies, and ordered species charge/mass pairs on all ranks. Each rank
supplies its own initial ordinary host populations. Every population may
be empty on any rank. Rank `r` is zero-based. Construction starts with the
uniform layout, in which rank `r` owns cells
`floor(r*N/P)+1 : floor((r+1)*N/P)`, where `P` is the communicator size.
`cuda_mpi_electrostatic_rebalance!` and checkpoint restore can replace it
with any contiguous rank-ordered layout whose slabs all have the shape's
minimum width. The corresponding positions use `[0,L)`, with ownership
defined by the same represented floor cell for both shapes. The default `shape=CIC()`
supports one or more cells per rank. The opt-in `shape=TSC()` requires at
least two owned cells on every rank.

A nonzero position whose cell coordinate `x/dx` rounds to zero is outside
the supported range for both shapes. It can carry a normal contribution to
CIC charge or to the integrated current. Ownership, motion and restart
reject such a position.

```julia
using HybridPlasmaPIC
import CUDA, MPI

# Give every local host population the same precision as L.
st = cuda_mpi_electrostatic_stepper((N,), (L,), local_species;
    comm=MPI.COMM_WORLD, dt=1e-3, background_charge=1.0)
init!(st)
step!(st)
receipt = cuda_mpi_electrostatic_rebalance!(st)  # optional, collective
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

## Precision

Choose the precision with the length, for example `L = 1.0f0` and
`ParticleSet{1,Float32}`. Empty species also need to match. Ranks check
their configuration types before any typed payload exchange. The Float32
grid can have up to `2^24` cells so every global index used in the Gauss
closure is exactly representable.

Positions, velocities, weights, charges, masses, fields, charge halos,
Verlet kicks and the clock use the grid precision. Both MPI mean reductions,
the exclusive scan and the field overlap exchange use that same precision.
The solver widens the represented coordinates to binary64 for the cell
chart, matching the checkpoint reader. On six cells over unit length,
the represented spacing is `Float32(1/6)`. The quotient of `0.5f0` by that
spacing is just below three, so cell three owns that position.

CIC and TSC evaluate weights and charge scaling in binary64. Each
contribution rounds to the field precision before accumulation, and
the gathered face field rounds before the kick. For Float32 terms of
magnitude at least 2⁻¹⁰¹, a [spacing bound](../benchmark/measurements/cuda_slab_float32_2026_12_29/atomic/README.md)
permits native atomic addition without losing a subnormal operand
or result that affects rounding. Smaller terms use compare-and-swap
with round-to-nearest addition to retain tiny differences until the
normal-or-zero check. The wider quantities include the winding
and work ledgers, optical lifetimes, Philox draws and diagnostics.

Both birth mechanisms classify and replay the rounded positions. A
position rounding to the period wraps to zero. Source weights, prescribed
drift and recoil velocities use the grid precision. Recoil speeds round
toward zero to stay within the photon budget. Bath work and momentum use
the actual stored velocity after rounding. The source clocks follow
successive additions in the grid precision.

## Owned Gauss solve

Each cell and its right electric face share an owner. The nodal CIC
charge scatter contributes to the left node of the owning cell and its
next node. At the rightmost cell of a slab, that upper contribution is
accumulated into one device halo entry. Each rank sends that scalar to
its right neighbor and merges the scalar from its left into its first
node.

TSC uses a nearest-even node center `i` with signed logical offset `δ`
in `[-1/2, 1/2]`. It deposits quadratic nodal weights
`((1/2-δ)²/2, 3/4-δ², (1/2+δ)²/2)` on nodes `i-1, i, i+1`. For a slab
with local owned nodes `1:m`, scratch contains one extra node `0` and
two extra nodes `m+1:m+2`. The rank sends the node-zero deposit left and
the two high-node deposits right. Incoming deposit from the left adds to
rows one and two, and that from the right adds to the last row. Both
incoming contributions are added at row two when the slab has two cells.
The full represented deposit and fixed background form the owned
charge field.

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

The first half kick uses the accepted opening field. Particles drift and
wrap with that velocity. The new owner participates in charge deposition
and uses the newly solved field for the closing kick. Each CIC gather
reads the face of the floor cell. A TSC gather uses weights
`(1/2-δ, 1/2+δ)` on faces `i-1, i`. Each rank exchanges its first and
last owned electric face at each kick phase to supply the left/right
halo values. The field push leaves both transverse velocities unchanged.

CUDA mask scans compact stayers in original order. Only the actual
departures are packed on the GPU. Each packet carries x, all three velocities,
weight, a UInt64 ID and a UInt32 tag. The Float64 format uses seven 64-bit
words. The Float32 format packs the five physical values and the tag into
three words, followed by one full-width ID word.
The rank exchanges these records through checked host MPI buffers and
uploads arrivals to candidate device storage. Species charge/mass are
bound to the agreed ordered population index. The receipt reports the
MPI particle payload separately from control and halo messages.
The step copies no complete particle or field arrays to the host.

Diagnostics report `last_local_particle_payload_bytes` as the MPI particle
bytes sent and received. The additional `last_local_particle_host_staging`
receipt gives packet bytes for each movement in the last accepted migration.
Direct downloads include the temporary destination word. The counts
exclude control, halo, source and diagnostic transfers.

| Precision | Neighbor download per departure | Direct download per departure | MPI send per departure | Upload per arrival |
|---|---:|---:|---:|---:|
| Float32 | 32 bytes | 40 bytes | 32 bytes | 32 bytes |
| Float64 | 56 bytes | 64 bytes | 56 bytes | 56 bytes |

Repartition and an adopted rebalance reset the migration counts.

`migration=:neighbor` is the default. It requires strictly less than
half a cell of represented displacement and at most one checked logical
cell crossing. The solver rounds the displacement and then rounds the
wrapped position once, so a crossing near the seam selects the same
cell as direct routing. Particles can enter the immediate left or right slab. At
the destination, local stayers precede arrivals from the left and then
arrivals from the right. If both exits lead to the same remote cell,
the sign of the drift selects the packet. [Single-device checks](../benchmark/measurements/slab_routes_2026_12_28/README.md)
verify the packet order and the half-period qualification reference.

Fixed step size, native normal-or-zero values, shape/ownership,
resident numeric range, packet lengths and species counts are checked.
Collective admission and device synchronization precede pointer and
phase publication. Expected candidate failures leave the last
accepted public fields, particles, clocks and transfer receipt intact
on all ranks. Communication, fatal resource or driver failures and
interrupts are outside this recovery contract. Displacement limits
alone provide no plasma stability guarantee. Refetch the local
`st.fields` and particle leaves after mutation. Keep the original
`ParticleSet` objects in `st.species`. Replacing one with a clone that
shares its arrays fails before publication.

## Direct rank routing and periodic winding

The [single-device winding tests](../benchmark/measurements/cuda_slab_rounding_2026_12_28/README.md)
include both signs at the seam and at an interior partition cut.

Set `migration=:arbitrary` on all ranks to permit a drift across any
slab and repeated traversals of the periodic domain. The device divides
the product of the normal timestep and absolute half-kicked
velocity by the periodic length using their original binary significands
and exponents. A two-word integer product recovers the quotient and
rounds the normal remainder once. The raw floating-point displacement
can exceed the particle precision’s range. A nonzero subnormal remainder rejects the
candidate. The absolute complete-domain quotient must be below `2^52`,
and the final signed winding after endpoint wrapping may have magnitude
up to `2^52`. The device combines the signed, rounded remainder with
the starting position and rounds the wrapped coordinate once. Endpoints
that round to the seam are represented at zero
with the corresponding winding correction. This arithmetic range is
separate from the physical timestep needed to resolve the motion.

Each GPU classifies the destination by a binary search of a device copy
of the slab upper bounds and compacts stayers. Only migrants enter the host routing buffer, with
one extra word carrying the destination. A checked typed MPI
exchange forwards the physical record directly to that owner. Each
rank checks arrival capacity and validates the recorded position against
its own slab before charge deposition. Arrivals follow local stayers in
source-rank order and retain their order within each source. The Gauss
solve still exchanges only its usual scalar halos and reductions.

Diagnostics add `last_winding_charge` and `last_mean_current_impulse`.
For a particle of represented charge `q*w`, signed winding `m` and
represented floor-cell coordinates `s0` and `s1` in cell units, their contributions
are `q*w*m` and `q*w*(m + (s1-s0)/N)`. The second expression is the spatial
mean of longitudinal, trajectory-integrated face current. CUDA sums each
local population's contributions and the ranks combine the scalar
reductions before publishing the step. Both values are zero after `init!`.
These diagnostics record path information beyond the endpoint charge;
the electrostatic field uses the owned periodic Gauss solve.

## Resident neutral velocity bath

At restore and snapshot, a nonzero transfer requires a positive-weight
marker in a population with an active bath on at least one rank.
The [three-reader test](../benchmark/measurements/device_source_history_2026_12_28/README.md#transfers-with-no-active-mass)
includes a positive-weight population with zero collision frequency.

Pass `velocity_bath=(frequency=(0.4, 0.0), temperature=0.1, seed=42)` to
enable a prescribed homogeneous Ornstein–Uhlenbeck bath for the first of
two species. A scalar `frequency` applies to all species. Temperatures and
frequencies are nonnegative and a zero frequency disables that species.
The bath acts on the integer-time velocity after the closing field kick.
It updates each velocity component with

```text
a = exp(-frequency * dt)
v_new = a * v_old + sqrt((1 - a^2) * temperature / mass) * G
```

`G` is a standard normal draw. The kernel keeps positions, weights, charge,
and fields at the same completed step. Zero temperature gives deterministic
damping and zero-weight markers are left at their post-field velocities.

Every particle ID must be a positive `UInt64` and globally unique across
all populations and ranks. Construction and checkpoint restore verify IDs
collectively using their host metadata. A device witness guards the accepted
IDs between these operations. The same full-width IDs pass through normal
migration and rebalancing. Do not edit the owned ID arrays.

The Philox counter uses the accepted step, both 32-bit words of the ID,
and disjoint block ranges for the species ordinals. Its key binds the seed
and accepted initialization epoch. Successful reinitialization advances that
epoch. For a fixed seed, epoch, accepted step, species and ID, the samples are
the same after changing a slab layout or rank count, even if particle rows
are reordered. The field solve and local reduction order can still change
the represented trajectories and diagnostic sums.

The stepper retains the accepted bath epoch and work and momentum totals.
Changing the live receipt on every rank still fails validation before a new
draw, reinitialization, snapshot or rebalance. Restore installs the saved
receipt as the new reference on each owner.

`cuda_mpi_electrostatic_diagnostics(st).velocity_bath` reports signed energy
and three-component momentum transferred to the particles, with last,
opening, and cumulative values. Device reductions use adjacent pairs in
the current local particle order. The ranks exchange four scalar receipts
and sum the rank contributions exactly before materializing the global
Float64 values. Ordinary stepping uses device particle storage for the
bath and its ID witness. The migration path still stages its usual packets.
If a bath proposal fails on any rank, the accepted particles, fields,
clock, ID witness, and ledger remain at the previous step.

## Distributed finite pair supply

Supply two ordered mobile populations with equal opposite charge, negative
first. The masses may differ. Original markers need positive IDs unique
across both species and all ranks. Empty owned populations are supported.

```julia
st = cuda_mpi_electrostatic_stepper((N,), (L,), local_species;
    comm=MPI.COMM_WORLD, dt=1e-3, shape=TSC(), migration=:arbitrary,
    pair_supply=(rate=2000, capacity=400, weight=0.01, seed=7,
                 velocity=(0.1, 0.0, 0.0), birth_limit=8, tag=1))
init!(st)
step!(st)
source = cuda_mpi_electrostatic_diagnostics(st).pair_supply
```

The rate is a total pair count per unit time over the domain. At each
positive accepted boundary the total is
`min(capacity, floor(rate*t))` from the exact represented rate and clock.
The optional `birth_limit` defaults to the reservoir capacity. The seed,
velocity and tag default to zero. Every rank rejects a batch above the
per-step birth limit or any owner's resident row capacity.

Each new pair uses consecutive IDs above the original global maximum.
Generator ranks enumerate disjoint birth ordinals, evaluate the Philox
position on their devices, and classify each position using the same slab
ownership as migration. Only birth ordinals and owner control values use the
host route. Each owner device replays the draw and creates both rows after the
closing half kick, with the prescribed synchronized velocity. An ordinal's ID
and birth coordinate depend on the original global maximum, seed and ordinal,
so remapping the slabs or changing the rank count preserves them.

The new rows have identical represented charge stencils and opposite charge,
so their insertion changes neither the accepted charge nor electric field.
Before later charge assembly, each rank indexes its local source IDs.
Still-coincident source pairs cancel before the signed atomic scatter.
Separated partners use the ordinary scatter and particle migration. The
native next opening half-kick acts on the newborn velocity in its correct
integer-time phase. Both particle migration policies and both shapes use
this birth and cancellation policy.

The global source diagnostic reports latest and total count, remaining
capacity, and exact prescribed number, kinetic energy and momentum transfer.
The latest birth phase and ID witnesses publish together with both particle
populations, fields and clock. Each source instance has one initialized
reservoir. A new state starts a new reservoir. This source and the OU bath
are distinct configurations.

## Photon-driven neutral reactions

Use `photoionization` in place of `pair_supply` or `velocity_bath` for a finite
stock of stationary, spatially uniform neutral markers. The two ordered
charged populations must have equal and opposite charge, negative first.
The policy works with both particle shapes and both migration choices.

```julia
st = cuda_mpi_electrostatic_stepper(
    (128,), (1.0,), local_species; dt=0.001, migration=:arbitrary,
    photoionization=(hazard=2.0, capacity=400, weight=0.01,
                     photon_energy=2.5, binding_energy=1.0,
                     seed=7, birth_limit=64, tag=3),
)
init!(st)
step!(st)
reaction = cuda_mpi_electrostatic_diagnostics(st).photoionization
```

`hazard` is the rate per neutral, and `capacity` and `birth_limit` are global
marker counts. `birth_limit` defaults to `capacity`. `seed` and `tag` default
to zero. Photon and binding energies are per neutral, with one photon
absorbed per ionization. Photon energy must reach the binding threshold.
The excess is assigned to the two recoil velocities by the reduced-mass
law and a symmetric six-axis quadrature. At threshold the recoil is zero.
The model neglects photon momentum, transport, shadowing and neutral
motion. See the [single-GPU reaction guide](CUDA_ELECTROSTATIC.md#finite-neutral-photoionization)
for the represented lifetime and energy conventions.

Each neutral gets one Philox-keyed position, optical lifetime and recoil.
Its ordinal owns two reserved product IDs above the original global
maximum. Rank `r` owns lifetime records for ordinals `r+1+k*ranks`,
independent of the particles' physical slab layout. Each device sorts its
own represented lifetimes and searches the two expired prefixes at the
opening and closing clocks. The collective sum must close the past
inventory and meet the global birth limit before particle motion. A rank
with no stock or births still participates. Each reaction batch exchanges
only the newly expired ordinals and owner controls, then an owner appends
both particles with synchronized velocities after its closing electric
kick. Their opposite colocated charge adds neither net charge nor a path
over the elapsed interval. The age and source phase advance only after
every rank admits its replacement.

During ordinary steps, no neutral lifetime table transfers to the host.
The optical shard stores 16 bytes per owned neutral plus two count words.
Before a step the GPU checks each ordinal's owner, reproduces its optical
depth and verifies strict order. This costs one pass over the local stock
and shares the field status transfer. A change can otherwise advance a
birth while leaving the opening prefix and sort order intact.
Photoionization diagnostics report latest and cumulative neutral removal,
photon absorption, binding and charged kinetic energy, and the exact
represented recoil energy and momentum rounding. The diagnostic uses a
device reduction of signed directions when rounding can leave momentum.
Stable ordinal IDs and draws carry across slab changes and rank counts
with compatible native optical replay. Field and later particle rounding
still depends on the layout and reduction order.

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
for existing readers. `load_mpi_checkpoint!(st, dir)` defaults to the
saved rank count, rank order and slab layout. Float64 saves write schema 5 (CIC,
neighbor migration), 6 (CIC, arbitrary migration), 7 (TSC, neighbor
migration) or 8 (TSC, arbitrary migration). The TSC schemas bind the
configured shape. The manifest records `layout`, the vector of each
rank's inclusive upper cell, and every shard records its owned bounds in
that layout. For schemas 1 to 4, restore reconstructs the uniform layout
from the saved cell and rank counts and validates each shard against it.
The [host test](../test/device/cuda_host.jl) reads files of all four schemas,
verifies their checksums and reconstructs their layouts. It also checks the
planned layouts and the common cells of two slabs against independent sums. Live MPI
exchange and publication on GPU require a separate device run.
The matching bath-enabled schemas 9 through 12 add the bath settings and
its accepted epoch and global ledger. The pair-enabled schemas 13 through 16
bind the source settings, global original ID namespace and latest birth
phase. They validate global ID uniqueness and counts at restore and verify
the latest births on their current owning devices. Matching source settings
are required. The shape and migration policy still have to match. With the same rank count,
the target adopts the saved layout, so a rebalanced run restarts on its
balanced slabs. The arbitrary migration schemas preserve both global winding
diagnostics. Schemas 17 through 20 add the photoionization phase and each
rank's optical records. Restore checks the represented depths bit for bit
against the newly constructed stock, verifies opening and closing inventory,
checks every issued ordinal against its authoritative optical shard, and
replays both products of the latest batch on their physical owner devices.
An incompatible native optical implementation rejects the restart before
publication.

Float32 checkpoints use schemas 21–36. Add 16 to the corresponding
Float64 schema 5–20, preserving the shape, migration and source ordering.
All Float32 layouts are explicit. The reader requires matching precision
even when changing the number of ranks.

Before creating a checkpoint generation, the writer also replays the latest
birth positions and velocities on their physical owners. It verifies the
optical depths on the GPUs that own the neutral stock. When the last step
contains reactions, the writer uses the reader's ordinal query and reply
exchange to identify the affected rows. A failed replay leaves the prior
manifest in place.

For both growth policies, checkpoint writes and restores enforce the global
`birth_limit` at every earlier step of the rounded clock. If the number of
earlier reactions exceeds that limit, optical stock owners send one 64-bit
step index per earlier reaction through a host MPI exchange. Each step has
one validator that counts expirations across all stock owners. Ordinary
stepping uses only the opening and closing prefixes. See the
[clock and batch tests](../benchmark/measurements/device_source_history_2026_12_28/README.md).

The [host source tests](../test/device/support/cuda_slab_sources.jl)
use three MPI readers and two or five saved slabs for schemas 13–20
and 29–36. They check the full-width product IDs, source phase, particle rows,
cyclic optical records and latest-batch masks. Rejection cases include a
changed tag on one rank, an exhausted ID namespace and an ID that belongs
to an unspent neutral. These tests use host-generated optical depths.
Device replay and publication require a separate GPU run.

`cuda_mpi_electrostatic_host_snapshot` uses the shard schema.
Electric and charge halos are derived from the owned state at use.
Each rank verifies its shard and prepares changed-count replacements.
Restoring preserves its actual synchronized fields and particles
without evolving or reconstructing them. Use exclusive coordination
for checkpoint writers and trusted Julia serialization input.

On a different number of ranks, construct the target with the same
grid, fixed timestep, background, species factors, shape, migration and
source policies. Both saved and target layouts must admit the shape's minimum
slab width. With `repartition=true` the target keeps its current
layout, also on the same rank count.
Each target rank can supply empty seed populations of the saved species.
Use `load_mpi_checkpoint!(st, dir; repartition=true)` collectively. The
new ranks divide the old shard reads, verify each checksum and distribute
the saved field values by contiguous geometric overlap. Each reader
routes particle records to the new owners, which verify their device
ownership before publication. Fields and particle values retain their
stored bits, with particle order determined by reader round and source.
The synchronized clock, global winding diagnostic and accepted source phase
carry over. A photoionization checkpoint also routes its optical records
to the target's cyclic neutral owners. Live slab rebalance keeps the same
neutral owners and does not move their optical records. The new layout starts
with zero historical per-rank migration counts.
Later trajectories can round differently as scatter order and the
distributed Gauss reduction change. Save the repartitioned state to a
different directory to keep the old layout's checkpoint available.

## Occupancy rebalancing

`cuda_mpi_electrostatic_rebalance!(st)` is a collective operation on an
initialized state. Each GPU counts its markers per owned cell over all
species using the solver's represented floor-cell ownership. Each rank
downloads its own Int64 histogram. A `Gatherv` assembles the global count
vector `c[1:N]` on rank zero, with total `T` and prefix
`C(j) = c[1] + ... + c[j]`. Rank zero computes and broadcasts the cuts. Cut
`k = 1, ..., P-1` is the smallest `j` with `P*C(j) >= k*T`, clamped to
`[cut[k-1] + w, N - (P-k)*w]` with `cut[0] = 0`. Here `w` is 1 for CIC
and 2 for TSC. The last upper bound is `N`. A zero total plans the uniform
layout. Without clamping, every slab load is strictly below
`T/P + max(c)`. The planner balances marker counts only. It does not
minimize the maximum load, and its layout can have a larger maximum load
than the current one.

The ranks admit the planned layout before moving state. The call adopts it
only when it differs from the current layout and strictly lowers the maximum
per-rank marker load. When `changed = false`, each rank downloads
its histogram and leaves the particle and field arrays in place. An adopted
layout downloads the owned snapshot and moves field values by geometric
overlap, preserving their bits. Particle records move to their new owners
through checked host buffers. Local stayers precede arrivals in
source-rank order. A global per-species inventory check and device
ownership validation precede publication. The clock and winding receipt
carry over along with the source phase, and the per-rank migration receipt
restarts at zero.
Diagnostics report the current `layout`. Later trajectories can round
differently as scatter order and the distributed Gauss reduction change.

The receipt holds `changed`, `previous_layout`, `layout`,
`previous_max_load`, `max_load` and `total_markers`. `layout` and
`max_load` describe the layout in effect after the call. Its
`local_host_staging` field reports this rank's host traffic in bytes.
`download` includes 8 bytes per owned histogram cell and, on adoption,
the owned snapshot. Float32 snapshots use 32 bytes per particle and
8 per field cell. Float64 snapshots use 52 and 16, respectively.
`exchange` includes only data sent to other ranks. Nonroot ranks send
8 bytes per owned count to rank zero. Field and particle sends contribute
8 bytes per field cell and 32 per particle record in Float32, or 16 and
56 in Float64. `upload` counts the
new owned state and the 8-byte-per-rank owner table after adoption.
`local_host_staged_bytes` is their sum. Rank zero temporarily holds the
global `8*N` byte histogram. Other ranks hold only their local counts.
Control and planning messages are separate from this payload accounting.

Qualification requires actual multiple NVIDIA devices and MPI to
measure cross-rank transport, same- and changed-layout restart, live
rebalancing under unequal occupancy, late rejection and resources at
matched error. Hosted acceptance of the rebalance path is pending.
The bath additionally needs multi-device qualification of full-width IDs,
duplicate-ID rejection, signed transfer, rollback, and ID-keyed draws
across live rebalancing and changed-rank restart. Pair supply additionally
needs multi-device qualification for empty local batches, uniform placement,
coincident cancellation after migration, independently measured physical
transfers, collective rollback, and matching and changed-layout replay.
Automatic rebalancing during stepping, GPU-aware direct transport,
higher-dimensional domains and electromagnetic dynamics remain separate
capabilities.

## One-device qualification on Windows

The [nonlinear slab wave](../benchmark/measurements/cuda_slab_float32_2026_12_29/wave/README.md)
checks 2, 4 and 8 unequal segments of the periodic mesh on one
GPU. The program runs the charge, Gauss, push and migration
kernels on the device and relays scalar moments, halos and
compacted departures through the host. Each CUDA version moved
4,608 records and retained winding, weights, transverse velocity,
IDs and tags. Time orders for the phase, field and energy drift
ranged from 1.999 to 2.003. The separate field and charge mesh
orders ranged from 1.990 to 2.000 and the RMS noise exponent
was 0.526 over 64 seeds. No MPI rank exchange occurred.

The [two-precision comparison](../benchmark/measurements/cuda_slab_float32_2026_12_29/README.md)
uses the same local CUDA kernels as the stepper. It checks charge and
field values, two Verlet steps, migration records, winding and the source
kernels on a single device. The [integration selection](../benchmark/measurements/cuda_slab_float32_2026_12_29/README.md#integration-repeats)
passed on Julia 1.13.5 and 1.13.6 with CUDA.jl 6.4.1 and 6.6.0.
The changed-layout MPI reader checks run on
the host. Neither experiment qualifies transport between GPUs.

[CUDA slab kernel tests](../test/device/cuda_slab_kernels.jl) ran with
device memory and scalar indexing disabled on an RTX PRO 4000 Blackwell.
The original 88 checks passed on CUDA.jl 6.4.1 and 6.6.0 with Julia 1.13.5.
The tests cover cell ownership, CIC and TSC scatter and gather, simultaneous
incoming charge on a two-cell slab, both migration directions, signed zero,
full-width IDs and tags, invalid records, the strict half-cell travel bound
and a periodic Gauss solve with three unequal local prefixes. The prefixes
are combined on the test host. These tests do not exercise rank transport.

The [source kernel study](../benchmark/measurements/cuda_slab_sources_2026_12_27/README.md)
added 1,986 checks per runtime, bringing the slab suite to 2,074.
The GPU classified pair and photoionization targets on uneven slabs,
checked the latest births and cancelled matching charges. The velocity
bath gave bitwise identical results after reassignment across five
batches. The host test assembled destination lists on one device.
Independent execution across ranks and GPUs remains open.

The stepper retains the accepted source phase separately from the
live phase. The original marker counts and the ID origin must match
even on an empty slab before the first birth. [Forty local checks](../benchmark/measurements/cuda_slab_phase_2026_12_28/README.md)
passed across both sources and shapes on each CUDA release. The
two-rank duplicate-device test passed again after this change.

The [duplicate-device control](../benchmark/cuda_mpi_topology.jl) runs
on exactly two MPI ranks with one physical GPU visible to both. With
MS-MPI, both ranks passed 20 checks each on both CUDA.jl versions.
Construction rejected the repeated parent UUID for CIC and TSC under
both routing policies. The caller's context, stream and input survived,
and both ranks completed a device reduction and a collective afterward.
Reproduce in a project with HybridPlasmaPIC, MPI and CUDA installed.

```julia
import MPI
run(`$(MPI.mpiexec()) -n 2 $(Base.julia_cmd()) --startup-file=no --threads=1 --project=$(Base.active_project()) benchmark/cuda_mpi_topology.jl`)
```

Successful multi-GPU construction, transport and scaling still require
additional hardware.

The [arbitrary routing extension](../benchmark/measurements/cuda_slab_routing_2026_12_27/README.md)
added 168 device checks for binary displacement, winding, nonlocal destinations
and packed records. The resulting 256 checks in `cuda_slab_kernels.jl` passed
on both CUDA.jl versions. Together the two device files contain 2,242 checks.
The new multi-GPU launcher rejected the one-device allocation on both versions
and returned a nonzero status.

## Running the multi-GPU checks

Run [the launcher](../benchmark/cuda_mpi_electrostatic/qualify.jl) from the
checkout root, outside MPI. Use Julia 1.13 or later in a project that develops
this checkout and includes CUDA.jl and MPI.jl. The launcher takes a new
directory on a shared filesystem and one or more rank counts. Each MPI rank
needs a distinct physical NVIDIA GPU. On a machine with two such GPUs, run

```sh
julia --startup-file=no --threads=1 --project=GPU_ENV benchmark/cuda_mpi_electrostatic/qualify.jl results-2 2
```

Replace `GPU_ENV` with the environment path. With eight GPUs and an MPI
launcher configured for the allocation, run all nine writer/reader pairs

```sh
julia --startup-file=no --threads=1 --project=GPU_ENV benchmark/cuda_mpi_electrostatic/qualify.jl results-full 2 4 8
```

To run through a scheduler, launch the [worker](../benchmark/cuda_mpi_electrostatic/run.jl)
directly with the site's MPI command. This example writes on four ranks and
reads in fresh processes on two and four ranks. The final argument
is the writer count for all three calls.

```sh
mpiexec -n 4 julia --startup-file=no --threads=1 --project=GPU_ENV benchmark/cuda_mpi_electrostatic/run.jl write results-4 4
mpiexec -n 2 julia --startup-file=no --threads=1 --project=GPU_ENV benchmark/cuda_mpi_electrostatic/run.jl read results-4 4
mpiexec -n 4 julia --startup-file=no --threads=1 --project=GPU_ENV benchmark/cuda_mpi_electrostatic/run.jl read results-4 4
```

Use the same checkout and environment on each node. Keep the output directory,
source revision, package manifest and `nvidia-smi` report. Each launch must
exit successfully and print its completion record after every rank reaches
the final barrier. A repeated parent UUID or missing device fails admission.
Two GPUs exercise a changed slab layout at fixed rank count. A changed rank
count needs at least two distinct launch sizes.

The worker exercises schemas 5–36 on 32 cells over length 16 with
`dt = 1/32`. It advances two species with unequal masses and marker weights,
including an initially empty population on some ranks. The
[reference](../benchmark/cuda_mpi_electrostatic/reference.jl) solves Gauss's
law by direct periodic convolution and compares both Verlet kicks, signed
winding and integrated current, particle IDs, source transfers and energies.
It shares the integer Philox primitive and key derivation with the solver.
It constructs the ID and birth counters, optical thresholds and recoil
independently. The [comparisons](../benchmark/cuda_mpi_electrostatic/checks.jl)
allow `4096eps(Float64) * max(1, abs(reference))` per Float64 component
for these two steps, with an absolute projected Gauss limit of
`1024eps(Float64)`. The Float32 limits are `64eps(Float32)` at the same
component scale and `64eps(Float32)` for absolute projected Gauss error.
Both precisions retain the Float64 limit for optical depth.
The extra neutral-pair control moves both partners half a period.
The [individual scatter check](../benchmark/measurements/cuda_slab_float32_2026_12_29/neutral/README.md)
requires each partner alone to overflow and the matched pair to
leave every bin zero. At spacing 1/256 the Float32 control now
uses weight 2¹²¹. A central TSC share of at least one half
then exceeds the finite Float32 range, even when computed first
in Float64. The previous weight of 2¹²⁰ allowed two ordinary
scatters to cancel. Float64 still uses 2¹⁰¹⁶.

Each writer checks the accepted and unchanged rebalance paths, saves the
nonuniform layout and advances one more step. Readers start with empty
populations. They must preserve every field and particle bit, source phase,
optical record and winding receipt across redistribution, then match both
the uninterrupted run and the reference. The suite also checks collective
rejection of duplicate IDs, a wrong timestep on one rank, an overflowing
bath transfer or a subnormal cold-bath endpoint after migration, a damaged shard and an unsupported rank-count change
without repartition.

The worker collects explicit observations on rank zero outside timed solver
calls. Logs include per-rank elapsed time, host allocations, peak process
RSS, current CUDA pool usage when available, host staging and migrant counts.
Compilation can enter these short calls. The fixed-size checks leave production
scaling, direct transfer traces and peak GPU memory measurements open. No
successful multiple-device run has been recorded yet.
