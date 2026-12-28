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
