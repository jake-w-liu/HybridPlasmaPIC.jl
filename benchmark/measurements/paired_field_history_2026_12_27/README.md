# Preserving the accepted physical fields in paired EMPIC

[Paired EMPIC](../../../docs/PAIRED_EMPIC.md) accepts electric and
magnetic seed fields before initialization. Once the solver has accepted
the physical state, its diagnostics, advance and restart writers use
those field values. The [measurement contract](contract.txt) covers
the two restart formats and both versions of the paired state.

## A four-cell field probe

The [probe](../reaction_order_2026_12_27/fields.jl) places two opposite
unit charges at rest at `x = 1/4` on a periodic line of length 1. It
takes one step of length 1/8 with the source rate set to zero. No
newborn witnesses the accepted fields. The deposited charge and
current vanish. Replacing only `Eₓ` in a schema 1 checkpoint leaves
the current continuity residual at zero. It changes the next kick.

On this grid the spectral derivative is
`(D E)[j] = π (E[j+1] − E[j−1])`, with periodic indices. A constant
and the Nyquist mode have zero derivative. The sine mode has a
nonzero derivative, so it changes the Gauss defect even though the
continuity equation still holds. The electron starts at the second
node and its charge-to-mass ratio is −1. Its next velocity is the
electric value there multiplied by −1/8.

| Saved longitudinal E | Maximum absolute Gauss defect | Next electron velocity |
|---|---:|---:|
| [1, 1, 1, 1] | 0 | −0.125 |
| [1, −1, 1, −1] | 0 | +0.125 |
| [0, 50, 0, −50] | 100π | −6.25 |

## Limits of an absolute Gauss check

The earlier projector can itself produce a nonzero Gauss residual
from finite, highly scaled input. For the same neutral initial pair,
set `Eₓ = [0, A, 0, −A]` before calling `init!`. The active mode should
vanish. The following [earlier observations](legacy.txt) were valid
outputs of the solver and passed an unmodified save and restore.

| Precision | Input amplitude A | Projected second node | Peak absolute defect | Defect divided by 2πA |
|---|---:|---:|---:|---:|
| Float32 | (1 + 70/256) × 2²⁸ | 32 | 64π | 9.36 × 10⁻⁸ |
| Float64 | (1 + 76/256) × 2⁵⁷ | −32 | 64π | 1.71 × 10⁻¹⁶ |

These examples isolate cancellation of the initial field correction.
An absolute bound based only on the stored closing state would lack
the input scale. Earlier records contain no independent evidence of
the original field values. Schema 1 imports retain the existing
validation of the clock, populations, source, endpoint charge and
latest births. A successful import establishes a new field digest
for subsequent operations.

## What schema 2 checks

The candidate carries a SHA-256 digest over the physical arrays in
native order. The solver hashes E, B and J in Cartesian component
order, then `rho_n` and `rho_np1`. It hashes the stored bits including
signed zeros. The grid and precision have their own structural
checks. Initialization and each accepted step compute this digest
from the staged arrays before publication. Live reads recompute
it before using the fields. The reader checks the incoming record
before replacing any accepted values. A valid restart can replace
damaged live fields.

The [tests](../../../test/models/paired_empic.jl) compare the result
with a single digest over the concatenated bytes. They edit each of
the eleven arrays, including zero-valued components, and exercise
rejected writes, raw reloads and an archive with a valid outer checksum
but a changed field. The digest cannot detect coordinated changes to
data and digest or verify the physics of the accepted solution.

For both precisions the [schema 2 probe](checks.txt) rejected all three
field edits above. It then loaded the same physical values via schema 1
and reproduced the tabulated kicks. On the unchanged projector, changing
the checkpoint format alone preserved the two large-amplitude examples.
A [separate working-tree run](projector.txt) with the revised projector
found no nonzero defect among the 255 amplitudes tested at each
precision. The SHA-256 of the local `src/models/electrostatic.jl` there
was `10d537a522032564a3cc4032398ff02032b58b24f94811da3494436b07152190`.
The [combined live tests](combined.txt) passed all 691 assertions for
paired EMPIC and ionizing recombination with the projector recorded
in `f8ec78e5`. Its file hash was
`c7f913b022c8c691ab2059d6dfc39cc2921d6748f43afda0cdae37c77f52f0c7`.
The timing and migration comparisons below keep the earlier projector
in both builds.

## Restart and cost

The [migration comparison](migrate.jl) uses the production line,
plane and box trajectories after six steps, with 3,072 pairs
already added and another 256 due on the resumed step. All three
models reproduced their saved physical values, diagnostic records
and next states from raw and archived schema 1 and 2 files. The
cross-version comparison removes only the new digest and restores
the old schema number before comparing the physical records. After
import, every schema 2 leaf including the digest agrees.

The [digest measurements](digest.tsv) use one warm-up and seven
batches of 1,024 calls per model. The values below are medians per
call, including construction of a new SHA context. A positive step
checks the live state and hashes the staged endpoint, for two passes.
In the [uninterrupted trajectories](trajectories.txt), the raw state
gained 154 bytes per model, including the serialized field name and
type information. Rewriting a restored line changed the raw file size
by up to eight further bytes in each schema without changing its values.

| Grid and precision | Bytes read per pass | Time per pass, µs | Allocated bytes | Raw schema 1 bytes | Raw schema 2 bytes |
|---|---:|---:|---:|---:|---:|
| 128, Float64 | 11,264 | 27.36 | 416 | 758,641 | 758,795 |
| 16 × 16, Float32 | 11,264 | 26.80 | 768 | 529,175 | 529,329 |
| 8 × 8 × 8, Float64 | 45,056 | 106.23 | 768 | 1,021,869 | 1,022,023 |

The [operation trials](repeated.tsv) had one warm-up and seven
measured continuations per model. The [summary](paired.tsv) uses
median times and minimum allocations. The table shows the resumed
step. Peak resident memory across each process, including compilation
and all three grids, reached 2,278.0 and 2,304.1 MiB respectively.

| Model | Schema 1 ms | Schema 2 ms | Schema 1 allocated bytes | Schema 2 allocated bytes |
|---|---:|---:|---:|---:|
| Line | 12.58 | 12.37 | 8,377,248 | 8,377,904 |
| Plane | 51.10 | 51.40 | 36,877,645 | 36,879,069 |
| Box | 1091.60 | 1230.38 | 340,996,832 | 340,998,128 |

Two of the 21 median ratios exceeded 1.5. On the box, raw load time
rose from 242.12 to 649.77 ms and archive restore from 236.91 to
662.79 ms. Subtracting each sample's garbage collection time before
taking the median gave ratios of 1.574 and 1.742. In the old build,
two raw loads and one archive restore included collections. In the
new build four loads and five restores did. On the two writes, the
number of samples with collection fell from ten of 14 to four of 14.
The median sum of the four file operations within each trial was
1797.26 ms for schema 1 and 2009.26 ms for schema 2.

The [isolated check](box_io.jl) reverses the build order and runs
each file operation in a separate block after replaying the trajectory.
The destination retains the same population count between reads. In
the interleaved test the archive reader also removes the final 256
pairs from the destination. Each [block](box_io.tsv) has one warm-up
and 15 measurements. Every file and restored state matched the
reference for that schema.

| Box operation | Schema 1 ms | Schema 2 ms | Ratio | Schema 1 allocated bytes | Schema 2 allocated bytes |
|---|---:|---:|---:|---:|---:|
| Raw write | 279.42 | 262.54 | 0.940 | 114,007,208 | 114,009,672 |
| Raw load | 317.55 | 285.26 | 0.898 | 116,485,219 | 116,490,890 |
| Archive write | 368.10 | 390.48 | 1.061 | 116,470,712 | 116,473,624 |
| Archive restore | 317.13 | 305.99 | 0.965 | 117,510,675 | 117,518,577 |

The two large read ratios did not repeat. Six of 15 reads in every
block included collection. These serial CPU measurements on a shared
workstation leave the cause of the original timing differences uncertain.

## Reproduction

Both builds used Windows, Julia 1.13.5, FFTW.jl 1.10.0 with FFTW_jll
3.3.12+0 and SpectralOperators.jl 0.1.10. The [source hashes](sources.txt)
identify the two builds. The reference contains the clock correction
in `765221de` and the reaction checks in `73622f12`. The two paired source
files in `c1a4622f` provide the schema 2 implementation. The remaining
Julia sources in the isolated comparison are identical. Each command
ran at the repository root in its own process with
`julia +1.13.5 --startup-file=no --threads=1` and the corresponding
project. Use two empty directories `old` and `new` for the restart files.
In the commands below, `MODELS` stands for the three separate arguments
`pair_line pair_plane pair_box`.

1. Run [the field probe](../reaction_order_2026_12_27/fields.jl) with
   `-O0` on both builds. In schema 2 the script requires the altered
   records to fail before retrying their schema 1 equivalents.
2. Use [the electromagnetic benchmark](../../empic_restart.jl) with
   `measure old MODELS` and then `measure new MODELS` on the respective
   builds. On the revised build run [migrate.jl](migrate.jl) with
   `old replay new MODELS`. It first replays both schema 2 files. It
   then compares every physical value, imports both historical files,
   advances once more and measures digest creation.
3. Run [repeat.jl](../reaction_order_2026_12_27/repeat.jl) with
   `replay old MODELS` and `replay new MODELS` on the respective builds.
   The isolated operation trials ran the new build first. Both copies
   ran outside Git, so the archive metadata used the same revision
   placeholder. The uninterrupted schema 1 trajectory and files come
   from the [earlier measurement](../reaction_order_2026_12_27/README.md)
   on the clock-corrected checkout.
4. Run `test/runtests.jl models/paired_empic` with
   `-O0 --check-bounds=yes` on the revised build.
   For the combined check add `integrators/ionizing_es_recombination`.
5. Run [box_io.jl](box_io.jl) with `replay old pair_box` on the
   reference build, then with `replay new pair_box` on the revised
   build.
