# Keeping a finite Maxwellian target after a large thermal draw

The [sampling code](../../../src/integrators/ionizing_es_maxwellian_target.jl)
takes three normal draws from the source RNG before computing the
relative collision energy. A single component of the thermal velocity
can exceed the floating point range even when the velocity in the lab
frame fits. Both the homogeneous and the per-cell baths used to stop
at that component.

## Independent velocity and conservation check

Let `v` be the largest power of two below `floatmax(T)` and `a` be
`floatmin(T)`. The [regression](../../../test/integrators/ionizing_es_maxwellian_target.jl)
places one electron and one ion of mass 1/1024 and weight `2a` together at
rest. A populated bath contains neutral weight `128a`. Each neutral has
mass 1/512. The total neutral mass is `M = a/4` and internal energy is
`Θ = 3v/4`. Consequently `2Θ/(3M) = v²`, so the target component has
thermal speed `v`.

The first standard normal draw from Xoshiro seed 121 is about 2.34934.
With drift `−v`, its exact lab component is about `1.34934v`. The test
converts all operands to rational numbers and rounds only the exact
sum to the requested precision. The [records](checks.txt) show the
expected targets and the four previous rejections. The collision
sampler now uses the [neutral scattering helper](../../../src/particles/collisions.jl).
It keeps the original expression on a finite result. When an intermediate
overflows with a finite draw, a fused multiply-add uses that same draw.

The four-cell unit box has cross section 8, binding energy 0 and
interval 1/8. Each corrected run created one pair at the predicted
velocity with both charge and momentum accounted for. The primary
lost zero kinetic energy, as required for this zero-binding example.
Both checkpoint and archive restored all stored values. Changing
the drift to `+v` makes the final velocity unrepresentable. The solver
then rejected the step without changing the state or the RNG. The
tests cover Float32 and Float64 with a homogeneous bath and with
per-cell baths. See [the public restart check](range.jl) for the
independent destinations. This extreme range is a numerical control, outside
typical operating conditions for the model.

The example separates several possible mistakes. Dropping the drift
or using its opposite sign would leave the first component outside the
range. Dropping the thermal contribution would give a negative first
component and two zeros. Counting both charged masses twice would
divide the thermal speed by `√2` and give a representable but incorrect
first component of about `0.661v`.

## Reaction statistics

[Case 49](../../../validation/49_reaction_statistics/README.md) passed
all [64 checks](reactions.tsv). Its independent integrals for five beams
in a warm gas gave a largest difference of 1.822 standard errors for
the target velocity and 1.534 for the fraction ionized. The single-batch
limit is 4.5. The largest absolute error in an avalanche population was
0.00330, rounded up. The largest relative error in an evolving quantity
was 0.00369, also rounded up. Both limits are 0.01. All exact controls
passed. The CSV had SHA-256
`86e1aa85ae0b84130216be798e44627dc57a57089e199f0a1fcefaef8ca097d0`,
identical to the [earlier result](../reaction_history_2026_12_27/README.md).
The force in this experiment is negligible. It isolates the collision
law from the accuracy of charged field evolution.

## Timestep refinement for depletion

[A second calculation](depletion.jl) gives 32,768 primaries the same
speed `v = 7/4`. Each starts with energy 49/32 and loses one unit per
ionization. A product at rest cannot ionize, and the remaining 17/32 of
the primary's energy is below threshold. The intact beam and neutral
stock therefore have equal densities `y`. Both start at 1. With unit
cross section the continuous equation is `y′ = −v y²`, so `y(1) = 4/11`.

Within one step of length `h` the gas density stays at its opening
value. The survival probability is `p = exp(−h v y)`. The deterministic
recurrence uses `y ← y p`. In the particle calculation with `m` intact
electrons the conditional survivor count has mean `m p` and variance
`m p (1 − p)`, evaluated at the measured opening density `m/32768`.
All 63 batches were within 2.452 standard errors of these conditional
means, below the same limit of 4.5. Birth counts, neutral depletion,
binding work, charged population sizes and identifier checks passed.

| Steps to time 1 | Observed intact fraction | Absolute error | Deterministic error |
|---:|---:|---:|---:|
| 1 | 0.173401 | 0.190235 | 0.189862 |
| 2 | 0.286926 | 0.076710 | 0.074181 |
| 4 | 0.332306 | 0.031330 | 0.032440 |
| 8 | 0.351868 | 0.011769 | 0.015353 |
| 16 | 0.357117 | 0.006520 | 0.007488 |
| 32 | 0.360626 | 0.003010 | 0.003700 |

[The measured errors](depletion.tsv) decrease with the interval for
these fixed seeds. This controls the time discretization of the cold
source at a single particle count. Sampling noise remains, and these
six observations do not establish an order for self-consistent fields.

## Unequal weights and primary order

The [ordinary benchmark](../../ionizing_electrostatic.jl) runs its
ionizing and recombining atom models with one weight. [The additional
run](mixed.jl) gives alternating electrons half or three halves of the
nominal weight. A moving gas has stock 4, cross section 1, drift 0.2
and binding energy 1/8. Unequal recombination has rate 5/2. This
exercises the scan over the available primaries in every mixed birth
batch, including survivors of earlier removals.

| Steps | Mixed batches | Births | Removal events | Live electrons | Live ions |
|---:|---:|---:|---:|---:|---:|
| 6 | 6 | 9,410 | 5,193 | 72,713 | 71,847 |
| 48 | 48 | 57,140 | 55,698 | 92,060 | 89,296 |

A removal can leave a residual marker. The two live weights agreed
exactly, despite different row counts. Each equaled the original unit
weight plus the sum of birth weights minus the sum of debits. Binding
work equaled the sum of birth weights divided by eight. Live IDs were
unique and below the shared next ID.

| Steps | Step ms | Raw save ms | Raw restore ms | Checkpoint bytes |
|---:|---:|---:|---:|---:|
| 6 | 35.38 → 34.34 | 279.73 → 236.44 | 258.15 → 270.96 | 10,382,981 |
| 48 | 42.30 → 45.44 | 1,400.10 → 1,473.74 | 1,767.08 → 1,574.65 | 18,716,625 |

The [reference](mixed-prior.txt) and [current](mixed-current.txt)
runs measured all steps after the first, then five warm saves and
restores per endpoint. [The comparison](mixed.tsv) reports median
times, minimum allocated bytes and process peaks. The peaks reached
1,362,755,584 and 1,371,811,840 bytes. No time or allocation ratio
exceeded 1.5. At 48 steps both builds allocated about 952 MB per
save and 996 MB per restore for an 18.7 MB file. The history processing
cost is substantial. These two histories leave the asymptotic cost of
longer mixed batches open.

## Ordinary histories

[The reference](prior.txt), [intermediate checkout](before.txt)
and [revised sampler](current.txt) each ran 18 models with 65,536
markers per species and 1,024 cells. Each starts with a fresh generator
and an interval of 1/256. The reported step time is the median of five
consecutive steps after one warm step. Allocation is the least of the
five measurements. Setup, diagnostics, raw save and raw restore each
have one warm measurement per model. The peak resident size includes
compilation and all earlier models in the process.

[Before the sampler change](before.tsv) the median step ratio to the
reference was 1.021 and the largest was 1.192. Nine service times
exceeded the 1.5 screen. [With the revised sampler](paired.tsv) the
median step ratio was 1.041. Minimum step allocations differed from
the reference by less than 0.04% and raw sizes were unchanged. The
three process peaks were 1,887,092,736, 1,722,519,552 and 1,870,483,456
bytes. The host ran other work throughout.

| Model | Reference step ms | Revised step ms | Ratio |
|---|---:|---:|---:|
| Moving cold gas | 15.45 | 27.01 | 1.748 |
| Moving cold cells | 29.60 | 51.06 | 1.725 |
| Maxwellian gas | 18.28 | 20.63 | 1.128 |
| Maxwellian cells | 40.34 | 43.20 | 1.071 |
| Transported Maxwellian cells | 129.77 | 111.03 | 0.856 |

The first two models exceeded the step screen. Neither uses the
Maxwellian target sampler. The other three models exercise the changed
function. There were also eleven service flags. They affected setup
for `atoms`, diagnostics for `gas` and `mixed_atoms`, saves for
`warm_cells` and `atoms`, and restores for `gas`, `unequal_pairs`,
`atoms_in_cells`, `warm_cells`, `cells` and `elastic`. The largest
setup and restore ratios were 7.972 and 4.640.

For all 18 models [the replay checks](replay.txt) restored the
checkpoint and the archive in a fresh process for each build, including
the intermediate checkout. All saved values, diagnostics and the
next step matched across builds. The comparison checks each numeric
leaf, including the sign of zero. Raw and archived states also
continued exactly for the two mixed-weight runs. The separate field
recomputation on the revised build took 1.090–3.280 ms over the 18
models, using the median of nine trials per model. Its minimum
allocation was 12,624 bytes in every case.

The [file sizes](sizes.tsv) show 34 extra bytes per archive across
all 20 models. The [archive comparison](archives.jl) found identical
physical states. The [metadata records](archives.tsv) account for the
full size difference. The source copy stored `unknown` for its git
revision and the checkout recorded a commit. Apart from that field
and the timestamp, all metadata values matched.

A different transform can change the last bits. A 64 × 9 PCS grid
written with FFTW SIMD disabled was restored under the default plan.
The largest differences between the stored and recomputed fields
were 3.7253 × 10⁻⁹ in Float32 and 6.9389 × 10⁻¹⁸ in Float64. Both
formats retained the stored values exactly and agreed after the next
step. The independent enumeration of ordered birth histories agreed
with all 3,528 classifications for up to three seeds, five earlier births
and three earlier intervals, including 894 realizable histories.

## Reverse-order repeat

[The revised build](repeat-current.tsv) ran first and [the
reference](repeat-prior.tsv) ran second. Both read the reference
checkpoints and archives. After one warm-up for each model, each of
seven trials constructed a fresh model, saved and restored the same
state, ran diagnostics and took one more step. This step includes
preparation of fresh work arrays. All 252 measured trials matched
the reference diagnostics and next state.

The [paired results](repeat-summary.tsv) use the median time and
minimum allocation per operation. Across models the median ratios
were 0.824 for setup, 0.955 for diagnostics, 0.970 for save, 1.038
for restore and 0.983 for the step after restore. The largest
allocation ratio was 1.076. The peak resident size was 2,106,105,856
bytes in the reference and 2,199,670,784 bytes in the revised run.

Two timings exceeded the 1.5 screen. Saving Maxwellian cells took
249.34 → 381.17 ms (1.529×). Restoring a finite-mass collision
model took 176.85 → 393.29 ms (2.224×).

### Isolated save and restore

The [revised](service-current.tsv) and [reference](service-prior.tsv)
processes repeated just these two operations 31 times each after
warm-up. The save wrote the same historical state and the restore
read an original checkpoint into a fresh model. The last sample of
each repeated the exact state, diagnostics and next step.

| Operation | Median ms | Ratio | Median GC ms | Median ms excluding GC |
|---|---:|---:|---:|---:|
| Maxwellian cells save | 338.47 → 322.78 | 0.954 | 76.13 → 71.00 | 278.45 → 248.71 |
| Finite-mass restore | 223.90 → 334.33 | 1.493 | 0.00 → 116.24 | 193.27 → 214.13 |

The [comparison](service.tsv) subtracts garbage collection time within
each sample before taking the last median. The minimum allocation
increased by less than 0.02% on both operations. The restore ratio
is close to 1.5. Its sensitivity to garbage collection and the change
in timing between the two workloads leave sustained restart performance
uncertain.

## Uninterrupted steps

To check the original step flags, [the revised](steps-current.tsv)
and [reference](steps-prior.tsv) runs repeated the same first six
steps on fresh models, first to warm up, then three times for
measurement. Each trial checked the complete state after six steps,
its diagnostics and the seventh step against the earlier run.
The [summary](steps.tsv) takes all 15 timed steps per model,
excluding the first step of each trial. Ratios for the cold gas and
moving cold cells were 1.373 and 1.103. Those for the Maxwellian gas,
Maxwellian cells and transported Maxwellian cells were 1.097, 1.029
and 1.202. None reached 1.5. All five medians were slower on the
revised checkout, while minimum allocations stayed within 0.01%.
Concurrent machine load limits the attribution of these differences.

## Reproduction and remaining checks

All jobs used Windows on an Intel Core Ultra 7 265K, Julia 1.13.5,
FFTW.jl 1.10.0 (FFTW_jll 3.3.12+0), SpectralOperators.jl 0.1.10 and
one Julia thread. The reaction benchmarks set FFTW to one thread.
The two environments contained
the same 141 manifest entries except for the local package path.
[The contract](contract.txt) and [source hashes](sources.txt) identify
the measured files. The reference is the saved source from the earlier
measurement at `70d64be6`. The intermediate checkout included the
subsequent changes to clock, donor and field checks. The sampler is
the only change since that intermediate run among the listed production
sources. These are local working-tree measurements. Unrelated changes
continued during the runs.

Start each operation at the checkout root in a fresh Julia process with
`--startup-file=no --threads=1`. Select the environment for the source
being tested with `--project`. Create empty `prior`, `current`,
`mixed-prior` and `mixed-current` subdirectories of a common work
directory.

1. Run [the standard benchmark](../../ionizing_electrostatic.jl) with
   `measure`, the corresponding subdirectory and the 18 names from
   [the table](paired.tsv) in order. Repeat with `replay`. Run
   [verify.jl](../reaction_history_2026_12_27/verify.jl) with `prior`
   then `current`, followed in each case by the common directory.
2. Run [mixed.jl](mixed.jl) with `measure` then `replay` and the
   corresponding `mixed-prior` or `mixed-current` path. Run `mixed.jl`
   with `cross` and the common directory. In the revised environment,
   also call `replay` on `mixed-prior`. Pass the `prior`, `current`,
   `mixed-prior` and `mixed-current` paths, in that order, to
   [archives.jl](archives.jl).
3. Use the revised checkout for [range.jl](range.jl),
   [depletion.jl](depletion.jl) and the [case 49 runner](../../../validation/49_reaction_statistics/run.jl).
   Supply `--artifact-dir` and an empty output directory to case 49.
4. In each environment, revised first, run
   [repeat.jl](../reaction_history_2026_12_27/repeat.jl) with `replay`,
   the original `prior` path and the same 18 names. For the independent
   step samples run [steps.jl](steps.jl) with just the `prior` path,
   again running the revised build first. The [isolated measurements](service.jl)
   take `replay`, the same `prior` path and `warm_cells finite_mass`.
5. For the [5,439 focused tests](checks.txt), add `-O0 --check-bounds=yes`
   to the Julia options and run `test/runtests.jl` with
   `particles/ionization_bounds particles/collisions particles/migration integrators/ionizing models/paired_empic models/electrostatic`.

These runs address the changed serial sampler. The focused checks
include serial migration, charge deposition and paired EMPIC.
The helper passed concrete inference for both precisions. The
changed Julia files use JuliaFormatter 1.0.62. The
[previous four-rank run](../reaction_history_2026_12_27/README.md)
covered migration of rows produced serially. This measurement did
not run distributed or device jobs. Package-wide tests, Aqua, JET,
exact-revision CI and independent review of the integrated measurements
remain separate qualification work.
