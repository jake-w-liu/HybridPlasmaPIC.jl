# Material Yee PIC in two and three dimensions

`MaterialYeePIC` couples a Cartesian conducting box to mobile particles,
fixed nodal charge, finite face injection and collecting or returning walls.
The grid and each particle population use the same Float32 or Float64
precision. Velocities have three physical components in either dimension,
including with `relativistic=true`. The model owns copies of its inputs.
Particle arrays must be independent, even in an initially empty population.
Each scheduled birth grows all components of its population.

```julia
using HybridPlasmaPIC

g = YeeGrid((16, 16), (1.0, 1.0))
ions = ParticleSet{2,Float64}(1)
ions.x[1][1], ions.x[2][1] = 0.96, 0.3
ions.v[1][1] = 0.45
ions.weight[1] = 0.01
birth = (step=2, population=1, axis=1, side=-1, position=(0.0, 0.5),
         velocity=(0.2, 0.0, 0.1), weight=0.01, id=UInt64(2), tag=UInt32(1))
walls = ((:specular, :capture),
         ((law=:restitution, coefficient=0.75), :specular))
model = MaterialYeePIC(g, ions; dt=0.01, wall_laws=walls, births=[birth])
step!(model; substeps=12)
budget = material_yee_diagnostics(model)
state = material_yee_snapshot(model)
save_checkpoint("box.chk", model)
```

## Geometry and field update

Each axis must be PEC and exactly tiled by the represented spacing.
Use a positive fixed interval below `maxwell_cfl(model)` and light speed
`c` (default one). Units have ε₀ = 1 and μ₀ = 1/c². The 2D problem uses
unit depth. The optional `fixed_charge` stores extensive signed charges at
all nodes, including wall nodes. Omit `fields` for zero magnetic field and
a longitudinal Gauss seed. This seed integrates each interior x line and
sets its mean field to zero. It need not be curl free. Supplied `YeeFields`
must obey the bulk Gauss, magnetic divergence and homogeneous PEC conditions.

A fine step applies scheduled births, an opening Boris half kick, drift,
the magnetic–electric–magnetic Yee step and a closing Boris half kick on
survivors. Each piece uses tensor Whitney interpolation. The cell at an
internal knot is the one on its positive side. The drift splits at every
intersected cell plane and physical contact. Tied crossings advance together.
The final represented position enters the last piece before deposition.
An unresolved interior point rounding onto a wall rejects the proposal.

Each event reports the exact contact point and time along the ballistic
path. This includes hits at the end of the step, when a tangential
coordinate can differ from the stored position by a fraction of an ulp.
For deposition the last piece ends at the grid-precision position, even
for collection. Internal crossings and contacts use 128 significant bits
to bound the growth of denominators in sums over particles. The rounded
pieces stay connected and each stays within one cell.

For each current edge the deposit is the signed charge times the displacement
along the edge times the average of the transverse linear weights. Simpson
integration is exact for these products along each affine piece. In 2D the
out-of-plane displacement is the third velocity times the flight duration.
Deposition rounds this product and the fractions of the flight at grid
crossings to 128 bits. The snapshot reports the extensive impulse before projection.
Every fine step checks the exact nodal identity

```text
Δ(live + fixed + transferred surface charge) + div(extensive impulse) = 0
```

The discrete divergence divides edge differences by the corresponding
spacing. At walls the exterior edge is absent. Ampère divides the impulse
by cell volume and constrains tangential E. The reported induced charge is
the remaining signed PEC flux after subtracting nodal and transferred
charge. It represents the conductor response separately from collection.
The diagnostic gives field and particle energy changes, midpoint current
work, material gain, both work defects and field constraint residuals.
This explicit coupling does not impose an exact energy invariant.

## Material and source data

`wall_laws` has one lower/upper pair per axis and defaults to specular.

- `:specular` reverses incident normals. `:capture` removes the marker.
- `(law=:restitution, coefficient=r)` scales the reflected normal by
  `0 ≤ r ≤ 1`. Nonrelativistic motion also admits `tangential=s` in that
  range. Simultaneous rough contacts share the midpoint slip law used by
  [adaptive Yee](ADAPTIVE_YEE_EMPIC.md).
- `(law=:thermal, temperature=(Tx,Ty,Tz))` requires positive temperatures
  in energy units and a model `wall_seed`. The draw key includes the fine
  step, species, stable ID and contact ordinal. In relativistic mode the
  three temperatures must agree. The first incident thermal axis supplies
  a flux-weighted Maxwell–Jüttner draw conditioned on all touching normals
  being inward. Passive relativistic restitution contracts the proper
  normals before one conversion back to velocity.
- Nonrelativistic `(law=:sheath, temperature=(Tx,Ty,Tz), wall_potential=V)`
  and `(law=:sheath_capture, wall_potential=V)` admit diffuse return or
  capture only for `m v_n²/2 > q V`. Otherwise the normal reflects.

Collection takes precedence over return. A tied collection has one
transfer and splits its extensive totals equally among collecting faces.
A simultaneous return records a joint wall reaction split equally among
participating faces as a reporting convention. The event includes its
point, fine step, elapsed time, incident and outgoing velocities and signed
wall receipts. Positive wall energy denotes a gain by the material.
Relativistic momentum uses a scaled Float64 Lorentz factor. Kinetic
energy uses `m w |v|² γ [γ/(1+γ)]` for mass `m` and weight `w`. The
two factors involving `γ` are monotone in speed. They use 160 bits
before the final reduction to at least 128 significant bits. This
avoids subtracting one from a nearly unit Lorentz factor for a cold
marker. It also keeps the reported gain nonnegative when a grazing
passive return reduces the stored speed by less than a Float64 ulp.
The budgets `max_segments` and `max_contacts` apply per marker per fine
step. Exhaustion rejects the entire call, including all earlier substeps.

Each birth row in the example consumes one item in a finite stock. Order
rows by nondecreasing fine step, starting at 1. Positions lie strictly
inside the emitting face, with inward velocity. Use Int step, population
and axis, signed side ±1, grid-precision positions, velocities and positive
weights, UInt64 IDs unique per population including retired rows, and
UInt32 tags. Birth charge, momentum and kinetic energy leave the wall.
An emitted marker participates in the entire step and may be captured
again. Stable compaction preserves survivor order.

## Endpoint Coulomb scattering

Pass `collisions=(coulomb_log=10.0, u_floor=0.001, seed=77)` to the
constructor to enable nonrelativistic self and interspecies scattering.
Use a nonnegative scalar logarithm or a symmetric matrix indexed by
population, a positive speed floor and an unsigned 64-bit seed value. A
fourth entry `angle_law=:exact_mean` selects the other
[angle law](LOCAL_COULOMB.md#angle-laws). Zero entries disable individual channels. The calculation uses ε₀ = 1,
particle count equal to stored weight and unit depth in D2.

The split is first order. After each closing kick, positive-weight
survivors, including surviving births, enter their endpoint cells. The
upper wall maps to the final cell. Self collisions exclude self density
and use half-strength triplets for odd counts. Cross collisions correct
for repeated use of the smaller population. The operator updates velocities
only. Fixed nodal charge and absorbed particles do not participate.
Resolve the collision rate separately from the Maxwell CFL limit.

The starting order in each cell is by marker ID. Philox draws depend on
the seed, fine step, global cell and population pair. Grouping substeps
does not reset the streams. MPI owners scatter after endpoint migration,
so each channel sees a complete cell. The latest grouped diagnostic
`collisions` gives each population's net momentum and kinetic energy
changes in the scattering stages. The particle work defect subtracts
this signed energy separately from the mechanical exchange with walls.
For unequal weights the stochastic update conserves in expectation.

## Restart and qualification

`save_checkpoint` / `load_checkpoint!` and `archive_run` / `load_archive!`
use schema 1 without collisions or 2 with collisions. Construct the target
with matching original inventory, grid, fixed source, schedules, material
data and budgets. The reader validates the clock, issued prefix, surviving
rows, nodal and wall charge. Without collectors, every initial and issued
marker must still be present, including neutral tracers. The reader replays
the latest grouped call, including every contact and scattering stage,
before publication. Only synchronized states can be saved. Thermal replay
needs compatible RNG and transcendental arithmetic.

For earlier transfers the reader removes every scheduled emission debit
from the face and nodal balances. Remaining charge must lie on collectors
or their nodes. The sum of magnitudes for each balance cannot exceed the
sum of the absolute charges of the retired markers. Those checks constrain
the cumulative transfers. They cannot reconstruct individual contacts from
before the saved interval.

Nonrelativistic runs record policy `pec_whitney_boris_contacts_v3`.
Relativistic runs use `pec_whitney_boris_contacts_v4`. Both serial
and MPI loaders first check older v2 and v3 files with the original
rules. For v2 they recover the exact point of a hit at the end of a
fine step from its rounded event. For earlier relativistic runs they
recompute all scheduled emission debits and the latest grouped call
with the new energy formula. The stored positions and currents stay
unchanged.

The [grazing return and migration measurements](../benchmark/measurements/material_energy_2026_12_27/README.md)
include 48 files from the previous writer. In a grazing return, v3
reported a loss of 3.98e−17 where v4 and a 256-bit reference give the
wall a gain of 4.50e−18. In three warm comparisons, step allocations
rose by 2.9–11.5% and the first v3 import allocated 1.84–1.91 times
as many bytes as a native v4 load.

Earlier returns and captures survive only in cumulative face totals.
The reader keeps those historical amounts. In a relativistic box
with only passive faces, a negative balance after undoing emissions
would mean that a wall supplied energy. If such a balance predates
the replayable interval, the reader rejects it. Resume from a file
that still contains the affected contact or from an earlier state.

`test/models/material_yee_pic.jl` compares complete steps with a second
evaluation in rational numbers, in 2D and 3D. The comparison covers fields,
currents, particles, charges, contacts, wall totals and work terms for all
wall laws, births, and relativistic motion. Further cases cover the drawn
distributions, collisions, grouped steps, restart and refused input.
`test/mpi/material_yee.jl` compares four ranks with the serial model.

### A coupled cavity mode

The [cavity test](../test/models/material_yee_pic_mode.jl) checks the
current and the two particle velocities against an independent oscillator.
In a 3 × 3 PEC cavity the four interior nodes share a common electric field
`Ez = e`. Set `e(0) = 1`, zero magnetic field, `c = 1` and cell widths
`(1/2, 1)`. Place two particles at rest in the centre of the middle cell,
each with weight 2. Their charges are −1 and +1 and their masses 1 and 4.

Let `b` be the time integral of `e`. The magnetic field stays zero in the
middle cell because the four values of `Ez` agree. The particles move only
along z. Their proper velocities are `−b` and `b/4`. Each particle deposits
a quarter of its current at each interior node. Dividing by the cell area
gives a density of one per species. The two outer magnetic gradients
contribute `−(1/dx² + 1/dy²)b` to Ampère's law. The equations reduce to

```text
db/dt = e
de/dt = −5b − v(b) − v(b/4)
dJ/dt = [v(b) + v(b/4)]/2
```

Here `J` is the extensive current integral on one node. With `v(u) = u`,
the frequency is `5/2`. The discrete phase per step is `2 asin(5 dt/4)`.
With `v(u) = u/√(1+u²)`, the reference uses fourth-order Runge–Kutta
integration. The 128- and 256-step references must agree within `1e−9`.
At time `1/2`, halving the PIC timestep from `1/16` through `1/64` must
reduce the errors in `e`, `b`, `J` and both particle velocities by a
factor between 3.8 and 4.2. This checks time refinement on a fixed grid.
The mode has no particle impacts, sampling noise or mesh refinement.

## Measurements

[`material_yee_walls.jl`](../benchmark/material_yee_walls.jl) follows a plasma
of 256 electrons and 256 ions with 16 neutral particles on the diagonals for a
time of 2 in a box of 8 cells per axis. One electron leaves a wall every 1/16.
The walls either return every particle or collect at three or more faces that
meet at edges. All [eight settings](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/51297991839)
passed at `13976816`. In each step the charge of particles and walls stays the
same number, every identifier is present once, and the walls hold the charge
of their surface. The law of Gauss is off by less than 0.2 roundings per step.
A run that continues from a file repeats every bit.

The table gives the largest error of the energy of field, particles and walls
during the run, in units of the thermal energy of the plasma. The limit is 1%
at the finest step.

| Walls | Motion | `dt = 1/16` | `1/32` | `1/64` |
|---|---|---:|---:|---:|
| 2D returning | nonrelativistic | 4.0e-4 | 1.3e-4 | 4.5e-5 |
| 2D collecting | nonrelativistic | 3.9e-4 | 1.3e-4 | 4.3e-5 |
| 3D returning | nonrelativistic | 9.8e-3 | 2.9e-3 | 7.2e-4 |
| 3D collecting | nonrelativistic | 9.9e-3 | 2.9e-3 | 7.2e-4 |
| 2D returning | relativistic | 3.3e-4 | 2.1e-4 | 6.5e-5 |
| 2D collecting | relativistic | 3.3e-4 | 1.9e-4 | 4.4e-5 |
| 3D returning | relativistic | 9.8e-3 | 2.9e-3 | 7.2e-4 |
| 3D collecting | relativistic | 9.8e-3 | 2.9e-3 | 7.2e-4 |

Every run meets edges. The returning runs have particles that meet several
walls in one step, the collecting runs captures at edges, and the
nonrelativistic runs electrons on both sides of the sheath barrier.

One step takes 57 to 63 µs per particle in 2D, 111 µs in 3D and 122 µs in 2D
with relativistic motion on a [hosted runner](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/51297250602).
The exact current of each path takes most of this time.

## Package gates

Record of P05 for the [gates of every package](OPENCODE_IMPLEMENTATION_HANDOFF.md#acceptance-contract-for-every-package).
It covers the walls of this model, of the bounded Yee line and of the adaptive Yee box. The walls
of the torus belong to P19 and P20.

| Gate | Result | Evidence |
| --- | --- | --- |
| G1 model | pass | Equations, units, wall laws, order of events and excluded combinations are in this guide, [Yee plates](YEE_TERMINAL_CAPTURE.md), [longitudinal contacts](YEE_IMPACT_LONGITUDINAL.md) and [adaptive walls](ADAPTIVE_YEE_EMPIC.md). |
| G2 architecture | pass | Serial and distributed runs use the same drift, contacts and current. Every family has one path for its wall laws. |
| G3 discriminators | pass | Seeded faults change one operation at a time: [this model](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/51293366317) 47 of 60 noticed, [adaptive walls](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/51293372322) 34 of 40, [plates of the line](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/51312422427) 48 of 60. The gaps that matter have tests since `1218df10`, `55702524`, `9ff19a27`, `adad1438`, `cb05d55d` and `455cf5bd`. The others changed a repeated check, a tolerance or an equivalent choice. |
| G4 independent result | pass | The tests replay contacts at faces, edges and corners in exact arithmetic with separately written equations. The [campaign](#measurements) follows repeated impacts, tied captures, both sides of a sheath and relativistic returns in 2D and 3D over three steps. |
| G5 failure | pass | The tests check that a refused step leaves particles, fields, stocks and events unchanged, also on every rank. |
| G6 persistence | pass | Raw and archive files continue with the same bits, before and after contacts and births, and damaged ones are refused. A serial run continues the file of several ranks. |
| G7 compiler and CI | pass | All tests, JET and Aqua in the [full CI](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/51299499703) at `4841c23f`. Its format check found two files outside of `src`, and the [next check](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/51309518043) passed. |
| G8 backends | pass for CPU and MPI | Runs on [2](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/51299442597), [4](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/51299449449) and [8 ranks](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/51299455433) agree with the serial run in every bit after each of 16 steps, in 2D and 3D. The hosted machines do not show how the time scales. There is no device version. |
| G9 resources and review | pass | MATERIAL-COST-001 in the [cost record](DEEP_DEBUG_TRACKER.md) gives paired times with equal bits. The review of the current found and removed records that grew with the number of particles. |
| G10 documentation | pass | This guide, [package status](OPENCODE_PACKAGE_STATUS.md) and [support matrix](OPENCODE_SUPPORT_MATRIX.md). |

## MPI particle ownership

```julia
using MPI
# Supply a configured serial model on every rank.
owned = distributed_material_yee_pic(model; comm=MPI.COMM_WORLD)
step!(owned; substeps=3)
shard = material_yee_snapshot(owned)
balance = material_yee_diagnostics(owned)
save_checkpoint("box-mpi.chk", owned)
```

Use identical initial species metadata, schedules, fields' grid and runtime
policies on all ranks. Rank zero supplies the actual opening phase.
The communicator may have at most one rank per x cell. Every model operation,
including diagnostics, snapshot and I/O, is collective and must be called
in the same order. Each rank owns the live positions and velocities in a
contiguous x slab. The initial metadata, birth schedule and Maxwell fields
are replicated. A marker on an interior split plane belongs to the cell on
the right. The upper conducting wall belongs to the final cell.

The opening owner handles each entire flight, including legs in remote
slabs. Emitters have exactly one owner. Live endpoints migrate directly
by MPI all-to-all before the closing kick. Owners exchange sparse exact
charge, current, wall and event contributions. The same stable inventory
order and ID-keyed draws apply after migration. A failed local proposal
signals its peers before the next transport or publication.

Snapshots return only the local particles and the replicated fields and
current. Diagnostics sum kinetic energy over live shards and report
`counts_by_rank`. Rank zero gathers endpoint and opening particles only
for I/O and writes the serial schema after replay. Serial and distributed
readers can resume those files with a changed rank count. Whole-state
setup and I/O, replicated field cost and MPI byte-count limits bound this
backend. `test/mpi/material_yee.jl` compares the four-rank state and common
file with the serial run, with and without collisions. The restart test
also splits four ranks into two independent pairs before scheduled births.
Each pair resumes from a different file format, steps across the births and
writes the other format for four ranks to read.

Run [the MPI benchmark](../benchmark/material_yee_ranks.jl) with
`material_yee_ranks.jl layouts` and eight ranks to compare two, four and
eight ranks in one launch. For each layout, half the ranks continue the
checkpoint across a scheduled birth. The original group then resumes
from their archive. Each comparison requires the ordered markers on every
slab, replicated fields and common diagnostics to match the serial values
bit for bit.

The script reports the median of the slowest rank times and the largest
allocation per rank after warm-up. It uses 15 steps and three samples each
for setup, diagnostics, saving and loading. The migration byte count covers
only particle rows that change hands. The peak resident memory includes
compilation and all earlier cases in the process.

### Measured rank changes on one host

[All 24 comparisons](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/51883307627/job/160407530791)
at `aa646fcc` matched the serial states and diagnostics through migration,
checkpoint, birth, archive and continuation. The table gives the median
step time in milliseconds. Each column used half its ranks for the
intermediate continuation.

| Wall and geometry | 2 ranks | 4 ranks | 8 ranks |
| --- | ---: | ---: | ---: |
| Returning | 27.26 | 32.36 | 38.26 |
| Collecting | 26.18 | 32.87 | 25.12 |
| Returning box | 71.89 | 85.90 | 109.38 |
| Collecting box | 71.54 | 83.63 | 105.80 |
| Relativistic returning | 77.10 | 74.14 | 63.42 |
| Relativistic collecting | 77.34 | 73.28 | 60.27 |
| Relativistic returning box | 122.55 | 134.50 | 159.55 |
| Relativistic collecting box | 117.91 | 136.13 | 134.94 |

More ranks reduced the largest per-rank step allocation in every case.
In the relativistic returning box it fell from 79.09 to 32.04 MB while
the step time increased. At eight ranks this case spent 216 ms saving
and 1,180 ms loading. No multi-host result follows from this comparison.

### Relativistic injection and complete collection

[`benchmark/material_yee_pulses.jl`](../benchmark/material_yee_pulses.jl)
launches two pulses eight fine steps apart. Each has 1,024 positive and
1,024 negative markers. Members of each pair have identical velocities
and weights, so the current, field and net charge vanish at every sample.
At speed 3/4 and light speed 5/4 the Lorentz factor is 5/4. The independent
momentum and kinetic energy per unit mass are 15/16 and 25/64.

The [four-rank run at `ce0414ee`](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/51900825567/job/160463638766)
followed all 4,096 markers across the slabs to reflection and collection.
The raw restore followed the first reflection. The archive restore
occurred when the pulses overlapped on a single rank. The run passed all
checks of event time, impulse, kinetic energy, particle identity and
ownership. The final count was zero. The six blocks of four steps took
0.70–1.92 s each, excluding file operations. The largest allocation on
one rank in a block was 481 MB.
