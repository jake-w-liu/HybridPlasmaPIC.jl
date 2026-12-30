# Distributed collisional hybrid

`distributed_collisional_hybrid` adds cell-local ion–ion
[Coulomb scattering](LOCAL_COULOMB.md) to the native periodic 3D pencil
hybrid. The inner `DistributedHybrid` may use CIC, TSC or PCS and any configuration
the [native hybrid](DISTRIBUTED_HYBRID_IMPLEMENTATION.md) admits: isothermal,
evolving adiabatic, transport, scalar, tensor or field-aligned conducting and gyrotropic
electrons, constant resistivity, and every
[antenna](DISTRIBUTED_HYBRID_ANTENNA.md) variant (prescribed, finite
reservoir, constant power and scheduled power).

```julia
H = distributed_hybrid(grid, species, HybridModel(EvolvingElectrons{Float64}(5 / 3)))
# Seed H.fields.B and the stored H.fields.pe collectively before initialization.
C = distributed_collisional_hybrid(H, species;
    dt = h, collision_seed = 0x71, coulomb_log = Λ,
    epsilon0 = 1, weight_to_number = 1)   # defaults: u_floor = 1e-3, angle_law = :takizuka_abe
init!(C, species)
step!(C, species, h; NB = 2)
report = hybrid_diagnostics(C, species)
```

Requirements:

- `collision_seed` is required (an integer in the UInt64 range); the hybrid
  has no stock-RNG option. Draws use the
  [global-cell stream](DISTRIBUTED_COLLISION_GLOBAL_STREAM.md) with family
  word 3 for the default split. The synchronized halves use words 5 and 6.
- The [Philox generator](DEVICE_COUNTER_STREAM.md) admits up to `2^32-1`
  global cells and accepted steps per epoch and 65535 species. A larger run
  needs `collision_stream=:sha256_cell_channel_counter_v1`, which is slower.
  [Choice of the generator](DISTRIBUTED_COLLISION_GLOBAL_STREAM.md#choice-of-the-generator)
- With `step_policy=:fixed`, every positive step uses exactly `dt`. Set
  `step_policy=:variable` to accept resolved positive intervals up to `dt`.
  Both the cap and each positive interval must reach `2floatmin(T)`
  before and after conversion to the grid type `T`.
  A zero step validates ownership and leaves the clock and stream unchanged.
- `epsilon0` and `weight_to_number` must be positive and equal after
  conversion. `coulomb_log` is a scalar or a symmetric species matrix.
- Construct the wrapper before the inner model steps, then call `init!`,
  `step!`, diagnostics and checkpoints only on the wrapper. Species owners,
  ion charges and masses, shape, geometry and the source policy are fixed.
- Positive-weight marker IDs must be distinct within each species and
  collision cell.

With all Coulomb logs zero, a step follows the bare native hybrid arithmetic
and still advances the source clock.

## Coupling and phase

The default is `split=:field_then_coulomb`.

1. The native Boris kick and midpoint ion deposit run.
2. After the resistive and conduction subcycle bounds are checked, `NB` RK4
   subcycles advance B and any stored electron pressure and accumulate the
   thermal work. The antenna source then acts on B.
3. Particles migrate to the owners of their endpoint cells, and Coulomb
   scattering acts over the full interval on their carried half-step
   velocities.
4. Integer endpoint moments, Ohm's law (current, gyrotropic pressure force
   and, for transport or resistive closures, the separate ion force `E_force`)
   and the forward velocity predictor are rebuilt from the scattered ions.

For a step of length `h`, the Boris kick uses half the preceding interval
plus `h/2` after priming. Coulomb scattering uses `h` and the carried velocity
keeps the nominal `-h/2` offset. Published positions, B and moments sit at the
integer time. Scattering does not change positions, markers, B,
electron pressure or antenna state. The `electron_thermal` ledger and the
antenna work and reservoir records are formed before scattering, so they
exclude the ion-only collision substep.

This is a first-order Lie composition with no exact discrete energy law.
`hybrid_diagnostics` reports the bare-hybrid quantities plus `split_policy`,
`source_time`, `source_count` and `collision_stream` (policy, seed, epoch).
The variable policy also reports `collision_time_before` and
`collision_last_duration`. The source and field share the sequentially rounded
native clock, including for pulsed or powered antenna runs.
Re-initializing an initialized wrapper increments the epoch. A failure in
collision, migration, predictor or publication preparation leaves the
published state and stream address unchanged for retry.

## Two-sided synchronized split

Set `split=:coulomb_field_coulomb` for fixed or variable intervals. The same
native field and antenna advance sits between two Coulomb halves of length
`h/2`. Both use the next accepted step index. The stream family distinguishes
the opening (5) from the closing (6), even in the same cell.

1. At the opening positions, map carried velocities forward by half the
   previous interval with the frozen ion force and B. The first step already
   has integer-time velocities. Scatter. If any rank changed a marker, every
   rank rebuilds the moments and Ohm fields from the scattered velocities and
   maps all of its ions back in the new field, which the next kick uses, too.
   [Why](COLLISIONAL_HYBRID.md#two-sided-synchronized-split) Otherwise, all
   ions retain their original bits.
2. Advance the native hybrid and migrate the endpoint population. The
   opening collision can change ion orbits, fields and pressure in this step.
3. Form the unscattered endpoint predictor and scatter in the same way in the
   integer-time frame with the new half interval. Rebuild the endpoint moments, Ohm fields
   and predictor from the scattered carried velocities.

`hybrid_diagnostics(C, species).collision_work` and
`HybridPlasmaPIC.collisional_hybrid_collision_work(C, species)` report the
global exact kinetic energy changes in both velocity frames, for each half
of the latest step and cumulatively. The work consists of signed changes
in represented mass-weighted kinetic energy. These are accepted sums.
Earlier particle operands are not retained. A rejected step leaves both
stage addresses and the accepted work unchanged. Two halves alone do not
establish second-order weak convergence.

The [direct Boris split](COLLISIONAL_HYBRID.md#direct-boris-half-kick)
uses `split=:coulomb_boris_coulomb` with the same stream addresses and
integer-time scatter. All ranks keep their synchronized velocities at the
opening for a forward half kick. They evaluate the inverse for the work
receipt when any marker changed. With all channels disabled the native
step is unchanged. The direct and joined kicks have distinct integrator
and collision policy keys. A restart or live transfer requires both keys
to match.

Set `split=:coulomb_joined_boris_coulomb` for an
[initial Boris half kick followed by joined kicks](COLLISIONAL_HYBRID.md#initial-boris-half-kick-followed-by-joined-kicks).
With active collision channels all ranks use the direct half kick on the
first accepted positive interval only. Subsequent kicks span the preceding
and current half intervals. This choice preserves the two stream families,
the endpoint map and the bare update with all channels disabled. Its
integrator key is `:initial_boris_half_kick_joined_native_hybrid_v1` and
its collision key is `:global_cell_coulomb_joined_boris_coulomb_v1`.

## Restart

Call `save_mpi_checkpoint(dir, C)` and
`load_mpi_checkpoint!(C, dir; repartition = false)` on every rank. The
collisional record is hybrid checkpoint schema 10 (see
[hybrid checkpoints](DISTRIBUTED_HYBRID_CHECKPOINT.md)). It adds the source
policy, seed, phase, source time and count, and epoch to the native
checksummed generation, which already stores the carried pressure history,
separate ion force, gyrotropic pressures and antenna history.

`base_schema` records the inner closure: 1 isothermal, 2 evolving,
3 conducting without a separate ion force, 4 transport or resistive
conducting, 7 gyrotropic. For the default split, the ideal isothermal CIC or TSC model without an antenna
keeps the original fixed-step schema-10 record with SHA-256. Other fixed SHA-256 compositions add
`collision_schema = 2` and the native identity as `composed_model`,
`composed_schema` and `composed_integrator_policy`.

With variable intervals, SHA-256 uses `collision_schema = 3`. The variable policy binds `dt` as the interval
cap, and saves the latest opening time alongside the carried interval.
Philox uses `collision_schema = 4` with fixed intervals and `5` with variable
intervals. For every two-sided split, SHA-256 uses 6 (fixed) or 7 (variable)
and Philox uses 8 (fixed) or 9 (variable). They bind the synchronized policy,
both family words and global work. Restore binds the stream and seed.
With fixed intervals, live calls and restore replay the rounded advances
from zero. For example, six additions of 0.1 end at 0.6 in Float64.
Using `6 * 0.1` would put both clocks one representable value ahead.
Restore verifies the represented opening-to-closing advance and checks the
opening against the antenna history when one is present. With variable
intervals it also bounds the opening time using the number of earlier steps,
the shortest resolved interval and the cap. Rounded addition is monotone,
so taking the cap at every earlier step gives an upper bound. For example,
four additions of 0.1 cannot exceed 0.4 in Float64. The lower bound also
requires a strict clock advance at every step. These checks do not recover
the individual earlier intervals.
With `repartition = true`, build the destination with the same physical grid
and source configuration; fields and markers are routed onto the new pencils
before publication, and the seed, epoch and next source count keep the same
cell stream. FFT results may still depend on the layout. Save a repartitioned
run into a new checkpoint directory.

## Tests

`test/mpi/pencil_collisional_hybrid.jl` repeats complete runs of 4 ranks with the
serial wrapper. The serial tests implement the SHA stream independently.
For Philox they supply the stage keys to the same generator as the solver.
The runs cover the isothermal and the
resistive transport closure, each shape, all four splits, both seeded streams,
variable intervals and a restart on another process grid. Further tests check that
the antenna acts before the ions collide, that the saved clock and work fit
together, and that a refused call changes nothing on any rank.
`test/mpi/pencil_collisional_electrostatic.jl` tests what all collisional models
share.

### Weak order of the helical wave

[The distributed Case 48 driver](../benchmark/pencil_hybrid_collision_order.jl)
measures the magnetic response of two cold ion species in a unit guide
field. Each x slice of a 4 × 2 × 4 grid holds eight separate collision
cells. The table gives the slope ± one jackknife standard error, estimated
from 16 independent seeds per step size. The two runs change both the
population per species per x slice and the MPI layout.

| Split and angle law | 2 ranks, 4,096 markers | 4 ranks, 8,192 markers |
|---|---:|---:|
| One-sided, exact mean | 1.364 ± 0.042 | 1.313 ± 0.037 |
| Direct Boris, exact mean, equal steps | 1.973 ± 0.096 | 2.063 ± 0.060 |
| Direct Boris, exact mean, unequal steps | 2.096 ± 0.062 | 2.113 ± 0.040 |
| Direct Boris, Takizuka–Abe | 0.967 ± 0.104 | 1.004 ± 0.065 |

Both populations passed all six second-order checks. For the equal
and alternating steps at mean interval 1/4, the relative errors were
0.660% and 0.942% on two ranks, then 0.645% and 0.953% on four. The
limit was 1.5%. The first run passed **8 of 10** checks overall. Its
one-sided slope exceeded 1.35 and its Takizuka–Abe standard error
exceeded 0.10. The refinement passed **10 of 10** at the same intervals
and limits. The [histories, independent checks, cost and restart](../benchmark/measurements/pencil_hybrid_order_2026_12_27/README.md)
now include [equal-load comparisons](../benchmark/measurements/pencil_hybrid_order_2026_12_27/README.md#comparing-the-same-loading-on-different-pencils).
At 8,192 markers both the original mesh on two and four ranks and a
4 × 4 × 2 mesh on four and eight ranks passed 10/10 for the direct
kick. The [joined kick](COLLISIONAL_HYBRID.md#direct-boris-half-kick)
passed 9/10 on both wider layouts. Its alternating-step error was
2.065% in each case, consistent with the failed serial check.
The [initial Boris half kick experiment](../benchmark/measurements/collisional_hybrid_opening_2026_12_27/README.md)
measures the wave in serial. The four-rank test compares the new split with
the serial steps and checks restart across process grids.
The [distributed wave](../benchmark/measurements/pencil_hybrid_order_2026_12_27/README.md#initial-boris-half-kick)
also passed all ten checks at 8,192 markers per x slice on two, four
and eight ranks. The equal-step order was 2.049 ± 0.048. With alternating
intervals the order was 2.059 ± 0.035 and the error was 1.104%.
These figures apply to the new opening policy only.

## Cost of a step

[`pencil_family_steps.jl`](../benchmark/pencil_family_steps.jl) times all distributed models on
16³ cells. These are the milliseconds per step of
[one run](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/51498169529), first with the Philox and then with the SHA-256 generator:

| Model and split | 1 rank | 2 ranks | 4 ranks |
|---|---:|---:|---:|
| electrostatic, one-sided | 27 / 68 | 14 / 35 | 9 / 23 |
| electrostatic, two-sided | 44 / 135 | 30 / 72 | 31 / 43 |
| electromagnetic, one-sided | 49 / 90 | 27 / 48 | 17 / 32 |
| electromagnetic, two-sided | 89 / 173 | 57 / 144 | 32 / 87 |
| hybrid, one-sided | 59 / 103 | 40 / 75 | 23 / 54 |
| hybrid, two-sided | 141 / 216 | 104 / 156 | 74 / 93 |

On a slower machine of the same run, a step of the [open Hall model](DISTRIBUTED_MIXED_HALL_PIC.md)
took 159, 97 and 70 ms on 1, 2 and 4 ranks. There one rank saved a checkpoint of any particle model
in 53 to 75 ms and loaded it in 37 to 43 ms.

The script also compares the fields after all steps with those of one rank. In
[a run on 1, 2, 4 and 8 ranks](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/51501032507)
all collisional models gave exactly the same fields on every number of ranks. The open Hall model
differed by at most 7e-16 of the largest value. That machine has 4 processors, so its times on
8 ranks say nothing about scaling.

This script takes only three steps of each model, and a garbage collection can fall into them. The
two-sided electrostatic step then takes much longer on one rank: in
[one run](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/51503690091) the collection
took 100 of its 161 ms. The table above comes from five alternating steps of both generators.

### Measuring a change of layout

Run `benchmark/pencil_family_steps.jl layouts hybrid` on 2, 4 or 8 MPI ranks with a shared
checkpoint directory. The same command accepts `electrostatic` and `electromagnetic`.
The [layout benchmark](../benchmark/pencil_collision_layouts.jl) uses the two-sided Philox
split and measures both a fixed 16³ mesh and 8³ cells per rank at fixed spacing. Concentrating
the markers along one axis gives the planner an uneven load. Hybrid protons remain uniform
so the fluid density stays positive.

Each timing reports the median of three slowest-rank wall times in milliseconds after warmup.
`kb` gives the smallest of the three maximum per-rank allocations in decimal kilobytes.
`start` measures initialization of an existing model. `peak_bytes` is the largest process
high-water mark through restore, including compilation and earlier cases. The particle and field
byte counts cover logical records sent to other ranks during live repartition. They exclude
serialization overhead, deposition checks and collective reductions.

The live transfer and file restore must agree exactly after sorting by ID. On four and eight
ranks, half the ranks then load the original checkpoint, advance one shorter interval and save
another generation. All ranks restore and compare with a live transfer and an uninterrupted
step. The bound is `1024eps(Float64)` for absolute particle error and relative field error,
using absolute error where the reference field vanishes. A two-rank run changes the process
grid at fixed rank count. These checks and single-node timings do not establish cluster scaling.

## Package gates

Record of P10 for the [gates of every package](OPENCODE_IMPLEMENTATION_HANDOFF.md#acceptance-contract-for-every-package).
It covers the models that go beyond the [periodic solvers](DISTRIBUTED_ELECTROSTATIC_IMPLEMENTATION.md#package-gates):
collisions in all three particle models, and the open Hall model with walls, reservoirs and heat
baths. The order of the splits belongs to P37, runs on several nodes to P11, and sources and
reactions on ranks to P39.

| Gate | Result | Evidence |
| --- | --- | --- |
| G1 model | pass | The guides of the collisional [electrostatic](DISTRIBUTED_COLLISIONAL_ELECTROSTATIC.md), [electromagnetic](DISTRIBUTED_COLLISIONAL_EMPIC.md) and hybrid models and of the [open Hall model](DISTRIBUTED_MIXED_HALL_PIC.md) state their equations, time levels, random streams, ownership and limits. |
| G2 architecture | pass | The collisional models share one owner of cells and random streams. The open Hall model uses the heat and boundary kernels of the serial one. All of them use the particle route and the checkpoints of the periodic solvers. |
| G3 discriminators | pass | Seeded faults change one operation at a time. The tests noticed 50 of 60 in the collisional [particle models](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/51475114153), 31 of 40 in the collisional [hybrid](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/51475119492) and 48 of 60 in the [open Hall model](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/51475125569). All others were read, and the real gaps now have tests. |
| G4 independent result | pass | The tests repeat runs on 4 ranks with the serial models. The SHA stream has a separate implementation in the tests. The Philox comparison shares the generator. Charge, current, energy, collision work, wall contacts, births and heat agree, also while particles move between ranks. |
| G5 failure | pass | An argument, a particle or a file that one rank refuses is reported by all ranks and changes no rank. Unsupported combinations are refused when the model is built. |
| G6 persistence | pass | Restarts continue every model on the same and on other pencils, with its random numbers, collision work, reservoirs and baths. Damaged or inconsistent files are refused. |
| G7 compiler and CI | pass | [Full CI](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/51498032466) passed at `ebe701de`. |
| G8 backends | pass | The tests run on 4 ranks with square and thin process grids. The [comparison](#cost-of-a-step) on 1, 2, 4 and 8 ranks finds the same fields, up to 7e-16 in the open Hall model. |
| G9 resources and review | pass | The table above, and COLL-COST-002 in the [cost record](DEEP_DEBUG_TRACKER.md). |
| G10 documentation | pass | The guides, [package status](OPENCODE_PACKAGE_STATUS.md) and [support matrix](OPENCODE_SUPPORT_MATRIX.md). |
