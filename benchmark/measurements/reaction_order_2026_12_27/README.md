# Reaction order, scalar random streams and paired source time

The [contract](contract.txt) specifies the controls. The [recorded
checks](checks.txt) include the original failures, the revised outcomes
and 5,475 passing CPU assertions. The measurements cover the serial
ionizing electrostatic and paired electromagnetic owners with the
paired checkpoint at schema 1.

## A row swap changes the radiated energy

The [first experiment](verify.jl) places stationary ions of mass 4
and electrons of mass 1 at the same point of a unit line. The single
electron has transverse speed 2. Two steps of length 1/1024 create
one pair and exhaust a unit stock. Its newborn electron is at rest.
The primary now has speed `v` equal to the represented square root
of 3, since ionization costs 1/2. Recombination scans the two electrons
in storage order.

Reversing all electron rows in the saved state preserves the species
counts, IDs, weights and deposited charge. The original reader accepted
the edit. With recombination seed 3 the next step of length 1/8 removed
the newborn in place of the primary. The atom moves at one fifth of the
removed electron's speed, so the energy of the radiation should be
`1/2 + v²/2 − 5(v/5)²/2 = 1/2 + 2v²/5`, about 1.7. The changed state
released only 1/2 in both Float32 and Float64.

Stable deletion preserves the relative order of the survivors. Pair
creation appends larger identifiers. In each population, any seed must
therefore precede every remaining birth, and the surviving births must
have increasing IDs. [The regression](../../../test/integrators/ionizing_es_recombination.jl)
allows unsorted seeds and checks each population and swaps of older
births. The file reader and both writers now refuse those impossible
orders. The evidence does not recover a permutation of the seeds
themselves or prove the entire history of earlier deletions.

## Competing reactions and the fifth Xoshiro word

Julia 1.13.5 compares all five words of a Xoshiro state for equality.
Its scalar draws use the first four. In the [second experiment](streams.jl),
changing only `s4` reproduced the first scalar draw on all 256 seeds.
The earlier recombination setup accepted those generators as separate
streams.

Take one colocated pair in a cell of volume 1/4, unit weights, a
recombination coefficient of 1 and a time interval of 1/8. Ionization
has speed 2, cross section 2 and unit neutral density. Both reactions
have optical depth 1/2 and probability `p = 1 − exp(−1/2)`. A birth
requires the electron to survive recombination and then ionize. With
independent draws its probability is `q = (1 − p)p`. The expected
count over 256 seeds is 61.0947 with standard deviation
`sqrt(256q(1 − q))`.

| Scalar recurrence | Fifth word | Accepted setups before / after | Births before / after | Original deviation |
|---|---|---:|---:|---:|
| Seeds 1…256 and 1001…1256 | Same | 256 / 256 | 77 / 77 | +2.332 |
| Identical | Different | 256 / 0 | 0 / unavailable | −8.958 |

Each row holds separately for common and unequal weight policies,
using the same seeds. Identical draws cannot both exceed and fall
below the same threshold. Rejecting them at setup removes that
failure. The four-word check also runs on live values, candidate
closing streams and incoming records. In the late-failure control,
one recombination draw and zero ionization draws would bring the
two channels to identical states. The solver rolls back the trial.
Checkpoints retain all five words. Distinct instantaneous states alone
cannot establish statistical independence or detect every shifted copy.

## Opening time of a paired electromagnetic step

Each earlier macro step used `n_sub` strictly advancing additions,
each by at least `2floatmin(T)`. The [clock probe](verify.jl) chooses
the earliest first macro step with one or two additions and then
advances by 1/8. The rounded endpoint is exactly 1/8. The original
reader accepted both the smallest positive value and the predecessor
of the earliest opening as the second batch's start. The revised
reader rejects all eight edits across the two precisions. The same
check runs before stepping, reporting and writing. The legal earliest
case restarts and continues. Earlier durations cannot be reconstructed
from a closing clock. [The tests](../../../test/models/paired_empic.jl)
also exercise a damaged step count at the integer limit.

## Continuation and cost

The [uninterrupted trajectories](trajectories.txt) cover five measured
steps after one warm-up. Ionization is disabled in `equal_pairs` and the
last step removed 540 pairs. The paired electromagnetic models add
512 pairs per step, leaving 256 to add on the seventh, resumed step.
[Cross-build comparison](cross.jl) found all four saved states, diagnostic
records and next states identical down to signed zeros. The revised
solver also reproduced all 18 earlier electrostatic models from
`70d64be6`, each from both the raw checkpoint and the archive.

Each [repeated trial](repeat.jl) used the same reference files for both
builds, one warm-up and seven timed observations. The [observations](repeated.tsv)
record wall time, garbage collection, allocations, file sizes and
process peak. The [comparison](paired.tsv) reports time medians,
minimum allocations and median ratios. Time excluding collection
subtracts the observed GC duration in each trial before taking the
median. The table below covers the resumed step.

| Model | Before ms | After ms | Before bytes | After bytes | Raw file bytes |
|---|---:|---:|---:|---:|---:|
| Equal pairs | 23.01 | 20.94 | 19,919,229 | 19,919,197 | 6,709,113 |
| Line | 12.12 | 13.53 | 8,377,264 | 8,377,264 | 758,641 |
| Plane | 50.05 | 49.49 | 36,877,661 | 36,877,677 | 529,175 |
| Box | 1091.27 | 1124.31 | 340,996,864 | 340,996,864 | 1,021,869 |

One of the 28 operation medians exceeded the 1.5 ratio. The box
archive write rose from 303.71 to 626.84 ms. Collection occurred in
two earlier and four revised samples. Excluding collection, the ratio
was 1.381. Minimum allocation rose by 384 bytes. Peak resident memory
in the repeated electrostatic processes was 1124.8 and 1121.9 MiB.
The paired processes peaked at 2349.5 and 2378.9 MiB, including
compilation and preceding models. Concurrent jobs on the workstation
limit timing attribution.

The [isolated archive check](box_archive.jl) repeated the box writes
15 times per build after a warm-up, in reverse build order and with
both source snapshots outside Git. It opened the same original file,
replayed the saved step, then verified the state in every new archive.
The [isolated samples](box_archive.tsv) had medians of 504.79 ms before
and 353.48 ms after, with collection in ten and six samples. Excluding
collection the medians were 372.78 and 353.48 ms, a ratio of 0.948.
Minimum allocations were 116,466,769 and 116,470,520 bytes. The earlier
slowdown did not repeat. The two runs show the sensitivity of this
measurement to the timing of collections and concurrent work.

## Reproduction

The [source hashes](sources.txt) identify the relevant files. The
reference is a saved source copy at `1012fa76`. The revised checkout
contains the clock correction in `765221de` and the electrostatic changes
in `73622f12`. Other work proceeded on this shared Windows host. Both
environments used Julia 1.13.5, FFTW.jl 1.10.0, FFTW_jll 3.3.12+0 and
SpectralOperators.jl 0.1.10. All 141 manifest entries matched after
removing the local package path.

Start at the checkout root with `julia +1.13.5 --startup-file=no --threads=1`
and `--project` pointing to the chosen build. Use one process per
command. Put the two sets of output files in empty directories named
`prior` and `current`.

1. Run [verify.jl](verify.jl) and [streams.jl](streams.jl) with `-O0`
   and argument `prior` or `current` according to the build.
2. Run [ionizing_electrostatic.jl](../../ionizing_electrostatic.jl)
   with `measure prior equal_pairs` and [empic_restart.jl](../../empic_restart.jl)
   with `measure prior pair_line pair_plane pair_box`. Repeat with
   `current` and the revised build. Run [cross.jl](cross.jl) with
   `prior current` on the revised build.
3. On each build run [repeat.jl](repeat.jl) with `replay prior equal_pairs`
   and separately with `replay prior pair_line pair_plane pair_box`.
   For the older electrostatic histories use both the `measure` and
   `replay` modes of the standard benchmark, generating the 18
   [historical cases](../reaction_sampling_2026_12_27/README.md)
   on their reference build and replaying them on the revised build.
4. Run `test/runtests.jl` with `-O0 --check-bounds=yes` and path prefixes
   `particles/ionization_bounds particles/collisions particles/migration
   integrators/ionizing models/paired_empic models/electrostatic`.
5. For the isolated comparison run [box_archive.jl](box_archive.jl)
   with `replay prior pair_box`, first on the clock-corrected snapshot
   and then on the reference snapshot.
