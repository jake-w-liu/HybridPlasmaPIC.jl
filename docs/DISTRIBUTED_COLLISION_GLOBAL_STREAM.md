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
The seed accepts an integer in the UInt64 range. Both constructors require
either a seed or a stock Xoshiro or MersenneTwister. The rank-local policy
continues to use the provided RNG and its ordinary draw sequence.

## Cell ownership and particle order

Use stable rank-independent particle IDs. Build them from global load
indices using `assign_global_particle_ids!` when the same population can be
distributed in several layouts. Use the same ordered species and global
geometry. At the new positions, every positive-weight particle must be on
the rank that owns its canonical periodic collision floor cell. The local
bin owner checks that condition after PIC migration. Zero-weight records
stay outside the bins.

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
| 3 | Solver family, 1 for ES and 2 for EM |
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

The inner PIC map still completes first. Collisions use its actual staged
new positions and carried half-step velocities. The fields, EM current,
particle records and source clock publish through the existing collective
transaction. A rejected candidate leaves the source
count and epoch unchanged, so retry reconstructs the same keys. A zero
interval returns without draws. A positive accepted step advances the source
clock even when every channel is disabled. Successful reinitialization
advances the epoch and starts the source count again at zero. It therefore
supplies a fresh stream at the new step one.

Use `save_mpi_checkpoint(dir, state)` and `load_mpi_checkpoint!(state, dir)`
for the existing checksummed manifest and rank-file generation. The global
policy uses payload schema 2 with the policy, seed and initialization epoch
alongside completed physical and source clocks. Restart checks that the saved
clock equals the fixed sequence of rounded steps from zero. The destination selects the
same seed, configuration and MPI layout. No stored rank RNG is needed for
the counter policy. Loading deliberately resumes the saved epoch and source
clock. The stock policies keep schema 1 and their full rank RNG states.
The checksummed generation remains the distributed archive interface.

Source review covers the local collision stream, same-layout restart
contract, and ES/EM transaction integration. Actual MPI execution, switched
layout experiments, performance and statistical validation remain pending.
Changed-layout checkpoint restore, particle growth and device streams remain
separate work.
