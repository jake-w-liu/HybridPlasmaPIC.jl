# Global-cell Coulomb collision streams

The actual-pencil collisional wrappers can key their Coulomb draws to global
collision cells instead of rank-local RNGs. The same physical input in a cell
then receives the same draws whichever rank owns it. Pass one shared
`collision_seed` (an integer in the UInt64 range) on every rank in place of
`rng`:

```julia
state = distributed_collisional_empic(inner, local_species;
    dt = 0.01, collision_seed = 20261202, coulomb_log = 3.0,
    epsilon0 = 1.0, weight_to_number = 1.0)
init!(state, local_species)
step!(state, local_species, 0.01)
stream = electromagnetic_diagnostics(state, local_species).collision_stream
```

| Wrapper | Diagnostics | Stream options |
| --- | --- | --- |
| [`distributed_collisional_electrostatic_pic`](DISTRIBUTED_COLLISIONAL_ELECTROSTATIC.md) | `electrostatic_diagnostics` | seed or stock `Xoshiro`/`MersenneTwister` |
| [`distributed_collisional_empic`](DISTRIBUTED_COLLISIONAL_EMPIC.md) | `electromagnetic_diagnostics` | seed or stock `Xoshiro`/`MersenneTwister` |
| [`distributed_collisional_hybrid`](DISTRIBUTED_COLLISIONAL_HYBRID.md) | `hybrid_diagnostics` | seed only |

`collision_stream` reports the selected algorithm, seed and initialization
epoch.

## Choice of the generator

| `collision_stream` | Limits | Use |
| --- | --- | --- |
| `nothing` or `:philox4x32_10_cell_channel_counter_v1` | `2^32-1` cells and steps per epoch, 65535 species | default |
| `:sha256_cell_channel_counter_v1` | none that a run can reach | larger grids, and files that were saved with it |

Both generators give each cell its own numbers on every layout. Philox is the default because
hashing with SHA-256 dominates the cost of a collision. In a profile of the two-sided electrostatic
model on one rank, 4242 of 6762 samples (63%) fell into the hash.

A model without `collision_seed` draws from the stock generator of each rank and refuses
`collision_stream`. A file restores only into a model with the same generator. Files that a seeded
model saved while SHA-256 was the default need `collision_stream=:sha256_cell_channel_counter_v1`.

## Cell ownership and particle order

Give particles stable, rank-independent IDs, for example with
`assign_global_particle_ids!` from global load indices. Use the same ordered
species and global geometry on every layout.

After migration, every positive-weight particle must be on the rank that owns
its canonical periodic floor cell; the check runs during the first binning
pass, before any draw, and also when all channels are disabled. Zero-weight
records are not binned.

At each collision step a cell's private index list is sorted by UInt64 ID
within each species. Duplicate positive-weight IDs within a species and cell
reject the step. Self and cross channels then run in canonical species order
with the unchanged pairing, weight-rejection and scattering arithmetic of the
serial operator. Public particle order is whatever the inner mover publishes.

## Counter encoding and draws

The SHA-256 stream hashes nine big-endian UInt64 words with SHA-256:

| Word | Meaning |
| --- | --- |
| 1 | Domain and version, `0x48504943434f4c31` |
| 2 | User seed |
| 3 | Solver family: 1 carried ES, 2 carried EM, 3 carried hybrid, 4 symmetric ES, 5 and 6 synchronized hybrid opening and closing, 7 and 8 synchronized EM opening and closing |
| 4 | Initialization epoch, starting at zero |
| 5 | Accepted source step or symmetric ES half-step counter |
| 6 | One-based column-major global collision cell |
| 7, 8 | One-based species ordinals of the channel, a ≤ b |
| 9 | Zero-based draw block within that cell and channel |

Each digest gives four big-endian UInt64 words; then the block advances
(overflow is an error). Each new cell and channel starts at block zero.

- Integer draws (Fisher–Yates shuffle) reject words below the residue cutoff
  before reducing modulo the range.
- Float32 and Float64 uniforms take the high 24 and 53 bits and scale by the
  matching power of two.
- Gaussian draws use the Float64 Box–Muller cosine branch with a nonzero
  first uniform, then convert to the requested precision.

No rank number, local slot, MPI packet order or Julia hash enters the key.
FFT, gather, current accumulation and field evolution can still differ
across layouts, so full coupled trajectories are not bitwise identical
across layouts.

The [Philox stream](DEVICE_COUNTER_STREAM.md) retains the same cell ownership,
species ordering and conversions of the random words. It admits at most `typemax(UInt32)` cells and positive
steps per epoch, and at most 65535 ordered species. The step limit is checked
even when all channels are disabled. The checkpoint binds the stream and epoch
across repartition. Symmetric ES interleaves opening and closing counters
from zero, which admits up to `2^31` full intervals per Philox epoch.

## Phase, rejection and restart

The carried split scatters after the inner field map at the new integer
positions. Symmetric ES scatters for half the interval at each side of
velocity Verlet. Its two counter ordinals are `2*(step−1)` and
`2*(step−1)+1` at the same epoch and accepted step count. Native ES, EM and
hybrid accept `step_policy=:variable` for intervals up to `dt`.
The accepted step count advances once per positive interval, including
steps where every channel is disabled. A rejected step leaves the count and epoch
unchanged, so a retry rebuilds the same keys. A zero interval draws nothing.
Re-initializing an initialized wrapper advances the epoch and resets the
source count, so the next step 1 uses a fresh stream.

`save_mpi_checkpoint(dir, state)` and `load_mpi_checkpoint!(state, dir)` store
and check the policy, seed and epoch with the fields and clock. Carried
ES and EM use schema 2/4 with SHA-256 and 5/6 with Philox for fixed and
variable intervals. The two-sided ES and EM policies add 16 and bind both stage keys. See the
[ES checkpoint table](DISTRIBUTED_COLLISIONAL_ELECTROSTATIC.md#checkpoint) and
[EM integer-time split](DISTRIBUTED_COLLISIONAL_EMPIC.md#two-sided-integer-time-collisions).
A fixed-step restore checks that the saved time equals the replayed sequence
of rounded steps. Variable ES and EM check the stored exact interval sum.
Variable hybrid validates the latest opening and interval against the native
field and antenna clock. [Hybrid checkpoint schema](DISTRIBUTED_COLLISIONAL_HYBRID.md#restart)
All restores need the same physical and collision configuration, Julia
runtime, and seed or stock algorithm.

Before saving or transferring a live model, the ranks apply the reader's
collision clock and work checks to the source. This catches inconsistent
histories even when every rank holds the same values. For stock RNGs they
also check the source generator and the destination's writable caches. A
rejected history or generator leaves the previous checkpoint and the live
destination unchanged.

### Live transfer on the same MPI ranks

Use `repartition_espic!(destination, source)`, `repartition_empic!(destination,
source)` or `repartition_hybrid!(destination, source)` with matching seeded
wrappers on identical or congruent communicators. Construct the destination on
its own grid, field and Coulomb workspace with the same physical configuration,
collision seed, stream algorithm and step policy. The ordered pencil boxes may
differ. The stock-RNG ES and EM wrappers also support live transfer on
identical or congruent communicators with a matching RNG algorithm. Identical
ordered ownership copies each rank's current RNG. Changed ownership requires
`rng_redistribution=:sha256_destination_rank_reseed_v1`. The in-memory seed binds
the ordered source RNG digests, the two ownership layouts, the completed
clock and the destination rank. Repeat the same transfer from the same
completed state to reproduce the same seeding. This follows the domain of
live transfer and has its own seed identity alongside the checkpoint policy.

The transfer routes detached whole particles and carried fields by global
indices. ES and EM verify the current density against the routed
particles. Hybrid carries the thermal and antenna
histories and the reservoir's field operands with the original leapfrog phase.
The destination receives the same collision epoch, source count and time,
including the exact elapsed sum for variable ES and EM and the latest interval
opening for variable hybrid. No collision draw runs during the transfer. The
next accepted source step uses the same global keys as the source.

The source stays available on its original layout. The destination publishes
its particles, fields and collision phase together after collective admission.
Both live transfer and checkpoint restore need one distinct destination
`ParticleSet` per configured species on every rank. Use an empty set when a
species has no local particles. Publication replaces the arrays in each set.

### Restore onto a different pencil layout

Build the destination on the same global grid with the saved `collision_seed`
(or the saved stock algorithm, see below), then call collectively:

```julia
load_mpi_checkpoint!(state, dir; repartition = true)
```

The destination may use a different supported rank count or pencil ownership;
all ranks must pass the same option. For ES and EM the loader:

- verifies the saved ownership cover and rank checksums, and each rank reads
  only the saved files that overlap its pencil;
- copies field samples by global index, including the EM current and both
  density endpoints;
- moves whole particle records by the shape-independent lower-cell anchor,
  which is also their collision cell;
- takes the epoch, half-step phase and clock (including the exact elapsed sum
  under variable stepping) from the same generation.

It runs no field solve, current redeposit or random draw. The state publishes
only after every check passes. Save to a new directory afterwards to keep the
original generation.

### Stock rank streams on a changed layout

A stock `Xoshiro` or `MersenneTwister` stream belongs to one saved rank and
cannot be split or merged. ES and EM therefore require an explicit policy to
repartition a stock checkpoint:

```julia
load_mpi_checkpoint!(state, dir; repartition = true,
    rng_redistribution = :sha256_destination_rank_reseed_v1)
```

| Saved policy | `repartition` | `rng_redistribution` | Destination streams |
| --- | --- | --- | --- |
| global seed | `false` or `true` | `nothing` | keyed by cell; no rank stream |
| stock | `false` | `nothing` | saved rank stream, bitwise |
| stock | `true`, identical ordered ownership | the symbol | saved rank stream, bitwise |
| stock | `true`, changed layout | the symbol | fresh derived stream, statistical |
| stock | `true` | `nothing` | rejected before any file is read |

Any other value, or the symbol with `repartition=false` or a global seed, is
rejected. Identical ordered ownership means saved rank `r` owned exactly the
cells that destination rank `r` owns.

On a changed layout each destination rank seeds the saved algorithm with `S`,
the first 16 bytes (big-endian UInt128) of the SHA-256 of:

1. the ASCII domain `HybridPlasmaPIC rank stream redistribution v1`, then `0x00`;
2. the manifest tag (`pencil_collisional_electrostatic_manifest` or
   `pencil_collisional_empic_manifest`), then `0x00`;
3. the generation directory name, then `0x00`;
4. the 32 raw digest bytes of each saved rank file, in saved rank order;
5. three big-endian UInt64 words: source rank count, destination rank count
   and zero-based destination rank.

The stream is `Xoshiro(S)` or `MersenneTwister(S)` with no draw taken; the
live and candidate streams both receive it after every physical check passes.
The rank checksums bind every saved byte and the rank word makes each
destination seed distinct. Because stdlib seeding is runtime-specific, `S`
repeats only within the same Julia runtime. Collision outcomes after such a
restore are statistically equivalent to the uninterrupted run, not bitwise
equal. The next save stores the derived streams in the ordinary stock
payload, so later matching-layout restores are bitwise again. The checkpoint
schema is unchanged.

`test/support/pencil_collisions.jl` implements the documented SHA-256 stream
independently and supplies global cell keys to the separately tested Philox
generator. The three files `test/mpi/pencil_collisional_*.jl` compare complete
four-rank runs with the serial models and continue on different process grids.
For variable intervals they also checkpoint after two steps, advance the third
step on two ranks and reload it on four ranks. The tests count each ID once per
species, including zero-weight markers, and check weights and tags by ID.
The electrostatic test also computes the seed of a stock generator from the
saved files.

### All six channels of a three-species plasma

The [channel test](../test/support/pencil_collision_channels.jl) isolates
each self and cross channel of the carried electrostatic split on CPU ranks.
Four cells each hold two positive-weight markers and a zero-weight spectator
per species. The three pairs travel along different axes. Their opposite
displacements leave the initial CIC charge cancellation intact for one drift,
so the first two electric kicks vanish.

The test uses each global cell's Philox draws to predict its partners and
deflection cosines. It checks momentum and energy per pair and requires
spectators and inactive species to retain their velocities. A second case
enables all six channels and saves the first step on two ranks. The readers
check that step and the next against a serial replay in ID order. Half the
reader ranks own no markers.

Run [the driver](../benchmark/pencil_collision_channels.jl) on one host.

```sh
gh workflow run benchmarks.yml --ref main -f ranks=8 \
    -f scripts='["pencil_collision_channels.jl"]'
```

Check the script exit status and the rows for 2, 4 and 8 ranks. In channel
order (11, 12, 13, 22, 23, 33), `counts` must be (4, 8, 8, 4, 8, 4).
`worst` is the largest absolute defect in any momentum component, twice
the kinetic energy or the deflection cosine, bounded by `64eps(Float64)`
in these units. The restored run must reach `continued_step = 2`.

The [three layouts at `e2caa915`](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/51900224908/job/160461718197)
all returned the six expected pair counts. The largest absolute defect
was 4.44 × 10⁻¹⁶. The readers reproduced both the saved positions and
velocities and the second step. One, two and four ranks respectively
owned no markers in the restored runs.

### Unequal-weight statistics on actual ranks

The [two-beam test](../test/mpi/pencil_collision_statistics.jl) starts 4096
pairs in eight cells. Every rank starts with markers in every occupied cell.
Migration leaves half the ranks empty. A light marker has charge −3, mass 1,
weight 1 and axial velocity 1/2. A heavy marker has charge 1, mass 2, weight 3
and axial velocity −1/2. Their initial fields vanish. The drift separates the
beams within each cell and produces a nonzero electric field for the next kick.

The [fixture](../test/support/pencil_collision_statistics.jl) sets the cross
channel variance to `log(2)/2` in cells of volume 1/4. With `:exact_mean` the
outgoing relative direction has axial component `2U^(1/3) − 1` for uniform U.
Every light marker scatters. The independently accepted heavy recoils have
probability 1/3 and must each match a different light partner in the same cell.
An incorrect cell volume changes the mean light kick of −1/3. Exchanging the
mass fractions breaks the recoil match. Updating every heavy marker biases
the signed total momentum and kinetic energy.

The test bounds the mean kick, both transverse second moments, acceptance,
weighted momentum change and kinetic energy change separately at six analytic
standard errors. Run `benchmark/pencil_collision_statistics.jl` with eight MPI
ranks to print the per-pair means on 2, 4 and 8 ranks. The fixed seed 20261202
uses Philox for ES and SHA-256 for EM. Different layouts replay the same draws
within each model, so they do not increase the statistical sample size. This
one-step check covers the carried split and the specified beam distribution.
Long-time relaxation, device execution and other collision laws remain separate
checks.

[The run at `510112f5`](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/51881194387/job/160400678666)
passed all six beam checks with Julia 1.13.5. The eight-rank means below
also describe the two- and four-rank means to the precision shown.

| Beam | Heavy acceptance | Light axial kick | Transverse second moments | Signed axial momentum change | Signed energy change |
| --- | ---: | ---: | ---: | ---: | ---: |
| ES | 0.31812 | −0.32841 | 0.12973, 0.13540 | −0.01616 | 0.002694 |
| EM | 0.31982 | −0.32793 | 0.13175, 0.13326 | −0.00930 | 0.001550 |

### Repartition and scaling on one machine

The [layout benchmark](../benchmark/pencil_collision_layouts.jl) at
`5643c17f` ran the Philox two-sided splits on a fixed 16³ grid and
on 8³ cells per rank. A deliberately imbalanced load moved from a grid
of `(ranks,1)` to `(1,ranks)`. The live transfer and checkpoint agreed
exactly before continuing. Every reported difference was zero after a
half-length step, including the 4→2→4 and 8→4→8 continuations.

Times are the median of three warmed steps, taking the slowest rank on
each step. Peaks are the maximum process high-water mark in decimal GB.
Columns list two, four and eight ranks in order. The linked logs include
setup, diagnostics, checkpoint and transfer costs and logical byte counts.

| Model and CPU | Fixed grid (ms) | Fixed cells per rank (ms) | Peak per rank (GB) |
| --- | ---: | ---: | ---: |
| [ES, Xeon 8573C](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/51879158349/job/160394201866) | 72.03, 70.27, 51.48 | 17.03, 21.05, 24.81 | 1.94, 1.98, 2.00 |
| [EM, Xeon 6973P-C](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/51879158349/job/160394201880) | 111.69, 97.36, 95.61 | 28.07, 34.13, 75.64 | 2.00, 2.00, 2.02 |
| [Hybrid, Xeon 8370C](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/51879158349/job/160394201539) | 600.38, 309.70, 280.61 | 89.74, 209.21, 270.14 | 1.97, 1.97, 1.97 |

All three runners used Julia 1.13.5. The per-rank workloads slowed with
more ranks. The jobs used different CPUs and shared a single host within
each row. They establish neither multi-node performance nor a speed goal.

### Comparing balanced and imbalanced steps

The [weak scaling driver](../benchmark/pencil_weak_scaling.jl) launches fresh
groups of 2, 4 and 8 ranks on one host per model. The driver starts MPI itself,
so set the [benchmark workflow](../.github/workflows/benchmarks.yml) rank
input to zero.

```sh
gh workflow run benchmarks.yml --ref main -f ranks=0 \
    -f scripts='["pencil_weak_scaling.jl electrostatic","pencil_weak_scaling.jl electromagnetic","pencil_weak_scaling.jl hybrid"]'
```

Each rank generates one 8³ slab at spacing 1/2. Each species represents one
particle per unit volume on average. Compressing both species along y leaves
half the ES and EM ranks empty. In hybrid only the second species is
compressed. The planner must move from y to z pencils and its predicted
peak must match the measured marker counts in `loads`. The mean per rank is
4096 markers in ES or EM and 3072 in hybrid. `comparison.boundaries` records
the load on every rank at the start and end of each timed interval. Physical
migration can change the distribution. Each species must keep its global
marker count.

The [worker](../benchmark/pencil_collision_layouts.jl) checks each ID and tag
once per species, the assigned weights, charge and mass, and the total
represented charge. It compares live and saved states exactly after sorting
by ID. The shorter restart interval exercises 4→2→4 and 8→4→8 ranks.
After this interval, the original and balanced runs take the same three
steps in alternating order. The worker checks the Philox seed, epoch, step
and time against the prescribed schedule. After each continuation the
maximum absolute particle error and relative field error must be at most
`1024eps(Float64)`. A zero reference field uses absolute error.

Compare `comparison.after.ms` across rank counts for balanced weak scaling.
`comparison.before.ms` gives the corresponding time on the original pencils.
Each is the median of three slowest-rank times. The log keeps the individual
samples, with garbage collection in milliseconds and allocation in decimal
kilobytes. `construction` includes the first grid and solver build. `start`
times repeated initialization. `peak_bytes` covers the run through restore
and `comparison.peaks` gives every process high-water mark through the final
diagnostics, including compilation and the smaller restart group. The byte
counts for live transfer cover remote field and particle payloads only.
Check all three rows and the script exit status in each job. These jobs
allow oversubscription and have no speed threshold.

### Single-host weak scaling at `060adedc`

The [ES](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/51893718067/job/160440903780),
[EM](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/51893718067/job/160440903510)
and [hybrid](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/51893718067/job/160440903705)
jobs passed at every rank count. The measured maximum fell from 8192 to
4096 markers for ES and EM, and from 4096 to 3072 for hybrid. The reported
live, restart and three-step discrepancies were zero in all nine rows.
The runs preserved every tested ID, tag, weight, charge and mass.

| Model | Ranks | Imbalanced step (ms) | Balanced step (ms) | Live transfer (ms) | Largest process peak (GB) |
| --- | ---: | ---: | ---: | ---: | ---: |
| ES | 2 | 15.11 | 8.10 | 3.65 | 1.90 |
| ES | 4 | 26.27 | 13.65 | 6.37 | 1.88 |
| ES | 8 | 55.98 | 29.82 | 17.30 | 1.97 |
| EM | 2 | 30.75 | 16.72 | 3.68 | 1.83 |
| EM | 4 | 54.23 | 28.83 | 11.48 | 1.91 |
| EM | 8 | 149.82 | 68.89 | 18.28 | 1.95 |
| Hybrid | 2 | 52.33 | 48.78 | 2.05 | 1.83 |
| Hybrid | 4 | 144.92 | 56.94 | 4.00 | 1.87 |
| Hybrid | 8 | 232.05 | 182.99 | 10.99 | 1.97 |

Rebalancing reduced the median step time in every pair. Even on the
balanced layout an eight-rank step took 3.7 to 4.1 times the two-rank
time at fixed work per rank. These jobs share one host within each
model. Inter-host communication and scaling still require a cluster.
