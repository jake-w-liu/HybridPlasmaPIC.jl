# Global-cell Coulomb collision streams

Actual-pencil electrostatic and electromagnetic PIC can key their Coulomb
collision streams to global cells. Pass the same `collision_seed` on every
rank in place of the rank-local `rng` keyword.

```julia
state = distributed_collisional_empic(inner, local_species;
    dt = 0.01,
    collision_seed = 20261202,
    coulomb_log = 3.0,
    epsilon0 = 1.0,
    weight_to_number = 1.0,
)
init!(state, local_species)
step!(state, local_species, 0.01)
stream = electromagnetic_diagnostics(state, local_species).collision_stream
```

For an electrostatic inner model, use
`distributed_collisional_electrostatic_pic` and `electrostatic_diagnostics`.
Use [`distributed_collisional_hybrid`](DISTRIBUTED_COLLISIONAL_HYBRID.md) and
`hybrid_diagnostics` for the native CIC or TSC pencil hybrid with any closure
or antenna it admits. The hybrid
requires a seed. The seed accepts an integer in the UInt64 range. The ES
and EM constructors accept a seed or a stock Xoshiro or MersenneTwister.
The rank-local policy uses the provided RNG and ordinary draw sequence.

## Cell ownership and particle order

Use stable rank-independent particle IDs. Build them from global load
indices using `assign_global_particle_ids!` when the same population can be
distributed in several layouts. Use the same ordered species and global
geometry. At the new positions, every positive-weight particle must be on
the rank that owns its canonical periodic collision floor cell. The local
bin owner checks that condition after PIC migration, during the first
binning pass before any draws. With all channels disabled, a separate
ownership check still runs. Zero-weight records stay outside the bins.

At the start of each collision step, a cell's private index list is sorted
by UInt64 particle ID within each species. Duplicate positive-weight IDs
within a species and cell reject the candidate. Distinct cells need no
communication for this check. A globally unique ID within each species
avoids a later conflict when particles from different cells meet. The
collision operator sorts private indices. Public particle order, tags and
IDs follow the inner mover's existing publication.

Self and cross channels run in the canonical species order. Each channel
keeps the existing self and cross pairing, weight-rejection rules and
scattering arithmetic. Earlier channels can update velocities and permute the
private lists. For identical records and their fixed initial order, these
updates are also independent of the rank and local index of each cell.

## Counter encoding and draws

The version-1 stream feeds SHA-256 exactly nine unsigned 64-bit words in
big-endian order. It uses the following input sequence.

| Word | Meaning |
| --- | --- |
| 1 | Domain and version, 0x48504943434f4c31 |
| 2 | User seed |
| 3 | Solver family, 1 for ES, 2 for EM and 3 for hybrid |
| 4 | Initialization epoch, starting at zero |
| 5 | Next accepted positive source step, starting at one |
| 6 | One-based column-major global collision cell |
| 7, 8 | One-based species ordinals of the channel, ordered with a ≤ b |
| 9 | Zero-based draw block within that channel |

Each digest supplies four big-endian UInt64 words. After those words are
consumed the block number advances, with a check against overflow. A new
cell/channel starts at block zero. Fisher–Yates integer draws discard
the incomplete residue block before range reduction. Float32 and Float64
uniforms take the high 24 and 53 bits respectively and divide by the
corresponding power of two. Gaussian draws use the Float64 Box–Muller cosine
branch with a nonzero first uniform, then convert to the requested precision.
The three forms cover shuffle, scattering-angle and unequal-weight
acceptance operations in the canonical operator.

No rank number, local slot, incoming MPI packet order or Julia hash enters
the key. Identical collision inputs for a given cell, in the same arithmetic
environment, use the same collision map when that cell changes owner. FFT,
gathering, current accumulation and field evolution can change the cell inputs
across layouts. Full coupled bitwise trajectory equality across layouts and
statistical/scaling qualification remain open.

## Phase, rejection and restart

The inner PIC map completes before collisions. Native ES and EM support
`step_policy=:variable` with each accepted interval bounded by the configured
`dt`. The collision uses that interval and the stream key advances once per
accepted positive step. Collisions use the actual staged
new positions and carried half-step velocities. The fields, EM current,
particle records and source clock publish through the existing collective
transaction. A rejected candidate leaves the source
count and epoch unchanged, so retry reconstructs the same keys. A zero
interval returns without draws. A positive accepted step advances the source
clock even when every channel is disabled. Successful reinitialization
advances the epoch and starts the source count again at zero. It therefore
supplies a fresh stream at the new step one.

The hybrid scatters after its magnetic subcycles and rebuilds carried
Ohm fields from the scattered ions. Hybrid schema 10 binds the source
policy in the native hybrid checkpoint and accepts matching or changed
layouts. Its field/particle phase is described in the
[hybrid guide](DISTRIBUTED_COLLISIONAL_HYBRID.md#coupling-and-phase).

Use `save_mpi_checkpoint(dir, state)` and `load_mpi_checkpoint!(state, dir)`
for the checksummed manifest and rank-file generation. The global ES and EM
policies use payload schema 2 with the policy, seed and initialization epoch alongside the
completed field and source clocks. Restart checks that the saved time matches
the fixed sequence of rounded steps from zero. The stock policies keep schema
1 and their full rank RNG states. All restores require the same physical and
collision configuration, runtime and seed or stock algorithm.

### Restore onto a different pencil layout

Construct the destination on the same global grid and choose the saved
`collision_seed` (or the saved stock RNG algorithm, see below). Call this
collectively on the destination communicator.

```julia
load_mpi_checkpoint!(state, dir; repartition = true)
```

The destination may use a different supported rank count, logical pencil
ownership or local memory permutation. All ranks must agree on this option.
For ES and EM, the changed-layout reader follows the checks below.
The loader verifies the saved rank ownership cover and rank checksums. It
copies field samples by logical grid index, including the EM current and both
density endpoints. It transfers complete particle records through the
canonical CIC ownership rule and checks that positive-weight particles retain
their global collision-cell ownership. It verifies that exact global particle
counts, charge, momentum and kinetic energy agree with the saved records.
The collision step checks IDs when it orders the active cells for draws.
Source epoch, half-step phase and clock come from the same
checksummed generation as the fields and particles.

The completed state publishes after all validation and neutral-charge checks
succeed. Each changed-layout rank reads the old files that intersect its
destination pencil. The loader uses no field solve, current redeposition,
random draw or rank RNG assignment for a global-cell stream. Save to a new
directory after a changed-layout restore to retain the original generation.

The field samples and particle records are remapped directly. Later FFT
evolution may differ across layouts even when collision inputs that agree
receive identical draws. Statistical qualification and resource costs remain
open. Particle growth and device streams remain separate work.

### Stock rank streams on a changed layout

A stock Xoshiro or MersenneTwister stream belongs to one saved rank and
cannot be split among, or merged into, other ranks. The ES and EM loaders
therefore require an explicit policy for a stock checkpoint:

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

Any other value, or the symbol with `repartition=false` or a global seed,
is rejected. All ranks evaluate the rule inside the configuration agreement.
Identical ordered ownership means saved rank `r` owned exactly the logical
cells that destination rank `r` owns; memory permutation does not matter.

On a changed layout each destination rank constructs the saved algorithm from
a seed `S`. The loader builds SHA-256 input bytes from these parts in order:

1. The ASCII domain `HybridPlasmaPIC rank stream redistribution v1`, then `0x00`.
2. The manifest tag (`pencil_collisional_electrostatic_manifest` or
   `pencil_collisional_empic_manifest`), then `0x00`.
3. The generation directory name, then `0x00`.
4. The 32 raw digest bytes of each saved rank file, in saved rank order.
5. Three big-endian UInt64 words: source rank count, destination rank count
   and zero-based destination rank.

`S` is the first 16 digest bytes read as a big-endian UInt128, and the
stream is `Xoshiro(S)` or `MersenneTwister(S)`. No draw is taken. Live and
candidate streams receive the same value after every physical check passes.
The rank checksums bind every saved stream, particle and field byte, so a
different saved state or a different destination layout yields different
streams. The destination rank word makes the ranks' seeds distinct. The
stdlib seeding hash makes `S` repeatable only within the bound Julia
runtime. Collision outcomes after a changed-layout restore are statistically
equivalent to, not bitwise equal with, the uninterrupted run. The next save
records the derived streams in the ordinary stock payload, so later
matching-layout restores are bitwise again. No checkpoint schema changes.
