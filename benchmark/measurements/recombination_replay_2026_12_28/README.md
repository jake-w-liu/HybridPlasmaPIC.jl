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
