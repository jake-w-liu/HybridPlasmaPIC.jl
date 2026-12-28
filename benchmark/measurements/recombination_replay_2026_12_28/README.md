# Checking the most recent source interval

The first pass at `1aab6da7` verifies that surviving parents retain
their collision position and velocity, except where a later birth
accounts for the change. [The tests](check83.txt) passed 5,855 checks.
[All 18 cases](replay83.txt) continued from both file formats.

## Reconstructing the field before removal

[Three source histories](phases.jl) use an exactly neutral pair, a
target with a represented zero probability and two pairs with partial
removals. Run in the source project with Julia 1.13.5, one Julia,
OpenBLAS and FFTW thread, `-O1 --check-bounds=yes --startup-file=no`
and a 1050M heap hint. Each run tests both Float32 and Float64.
The argument selects the expected result at that revision.

- With `before` at `1aab6da7`, [all three changes were accepted](basephases83.txt).
- With `fields`, [only the two primary histories were accepted](energyphases83.txt).
  The common position and charge imply exactly zero field work.
  Charging the field one unit of energy on removal now fails replay.
  [All 375 recombination checks](energy83check83.txt) passed, including
  a second control in which the parents have distinct positions.

Run `test/runtests.jl integrators/ionizing_es_recombination` for the
recombination tests. The wider run includes `models/paired_empic`,
`particles/collisions`, `integrators/collisional_electrostatic`,
`integrators/ionizing_e` and `particles/ionization_bounds`.

## Checking a single primary

A tabulated neutral can remove kinetic energy 12 from an electron of
unit mass at speed 5, leaving speed 1. The change from 7 to 5 would
lose the same energy, but the recombination event fixes the incoming
speed at 5. An unchanged row previously bypassed this comparison.
The replay now checks the original velocity even on that row.
A second case has positive area but represents the probability of a
birth over 1/16 unit of time as zero. The cold-target replay uses the
opening stock and cross section at the inferred incoming energy.
It evaluates the hazard without advancing the RNG.

With `after`, [both precisions rejected all three changes](finalphases83.txt).
The [wider run](final83check83.txt) passed 5,884 checks. The
[field-only](energy83replay83.txt) and [combined](final83replay83.txt)
implementations each replayed 18 checkpoint and archive pairs from
`1291924a` and repeated the next step. The [earlier measurements](../ionization_history_2026_12_27/README.md#reproduction)
describe the workloads. These checks do not identify every earlier
primary when a file omits its ID.

## Integrated costs and continuation

Use the [original 18 cases](../ionization_history_2026_12_27/README.md#reproduction)
in their original order. Each starts with 65,536 markers per population
on 1,024 cells. The parent is `1291924a`. The candidate includes the
replay changes through `e63c8ef1` before the JET type restriction.
The [independent reaction job](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/52206879462/job/161448286311)
passed all 64 checks at this revision.
The workstation ran Julia 1.13.5 on one Julia and one BLAS thread,
with `--startup-file=no --heap-size-hint=2500M -O2`.

[Five full steps](bench83measure.txt), [fresh-process replay](bench83replay.txt)
and [31 timed restarts](bench83isolated.txt) used
`benchmark/ionizing_electrostatic.jl measure`, then `replay` and
the earlier `isolated.jl replay` respectively. Pass the candidate
directory and case names to the first two and the parent directory
and names to the last. Both formats agreed on the next physical
state for all 18 cases. Raw file lengths stayed identical.
[Whole runs](whole.tsv) give a median step time ratio of 0.876
and a maximum of 1.274 rounded up. The process peaks were
1,754,136,576 and 1,602,359,296 bytes. For the 31 repeats the peaks
were 2,170,904,576 and 2,110,537,728 bytes.

The table uses median step times, minimum allocated MB per step
and minimum allocated MB per [raw restore](restart.tsv).
Each pair gives the parent then the candidate. MB denotes 10⁶ bytes.

| Case | Step ms | Step MB | Restore MB |
| --- | ---: | ---: | ---: |
| equal_pairs | 21.27 → 14.12 | 11.44 → 5.17 | 61.44 → 16.89 |
| unequal_pairs | 27.65 → 21.25 | 14.97 → 5.23 | 162.21 → 40.38 |
| atoms | 30.75 → 16.51 | 15.09 → 5.35 | 191.27 → 88.65 |
| mixed_atoms | 56.22 → 48.57 | 19.19 → 11.02 | 187.67 → 99.90 |
| atoms_in_cells | 57.58 → 61.74 | 22.47 → 14.30 | 188.41 → 100.68 |
| atoms_on_paths | 103.53 → 69.94 | 27.64 → 19.48 | 381.76 → 294.23 |

The added history checks increase the cost of reading `atoms`
relative to the [summation change alone](../recombination_moments_2026_12_28/README.md).
Its restore now allocates 88.65 MB, up from 69.35 MB in that
separate comparison. Its save allocation here is 63.89 MB, down
from 185.60 MB on the original parent.

The 1.5× screen flagged four setups, two diagnostics and the
`cells` restore on the first run. The 31 repeats flagged two
restores, `warm_cells` at 1.635× and `elastic` at 1.509×.
We followed [the follow-up plan](plan.md) with the type restriction
from `b4be6f98`. Run [repeat.jl](repeat.jl) with the candidate
directory before the parent replay arguments under each build.
The largest ratios in the [new samples](services.tsv) were 1.204,
1.192 and 1.010 respectively, rounded up. Each process also
checked exact equality of all saved states, diagnostics and next
states between builds. The [new](services83current.txt) and
[parent](services83prior.txt) samples retain GC and memory data.
The machine was shared. The differences in elapsed time do not
establish a general speedup. Run `python cost.py` to reproduce all
three tables.
