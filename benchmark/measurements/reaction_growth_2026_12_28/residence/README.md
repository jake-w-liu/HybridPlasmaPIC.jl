# Replaying the ballistic residence budget

A primary can visit a neutral product without causing a birth.
The live solver charges each donor trajectory against the segment
budget whenever the cross section is active, older stock is available
and an electron survives recombination. The prior reader replayed
withdrawals but could miss these other visits.

The [raw and archive comparison](residence_files.jl) exposed
[12 incorrect restores](r504before.txt) across both precisions.
A first correction missed [four further restores](r504middle.txt)
on [two trajectories](late.jl). The per-step totals were 3, 3, 3,
4 and 2. A cap of three permits the first three steps and fails on
the fourth. Bounding each donor separately misses that overlap.

## Exact counts in a compressed run

Split on duration changes, new donors and withdrawals. Replay a
withdrawal with its existing batch check. For each intervening run,
count face hits strictly between consecutive step boundaries.
Inclusion and exclusion within a trajectory counts an edge or
corner once. Hits on separate donors still add.

The [reader](../../../../src/io/ionizing_es_residence_budget.jl)
represents a crossing count by an integer part and intervals of
residues. It groups donors by fractional speed, tests mandatory
overlaps, then looks for a simultaneous excess. When a search
exceeds its work budget an exact sweep advances to the next possible
change. The sweep can take linear time in the length of an adversarial
run. It never expands the history into one record per step.

[The integrated run](r498all.txt) includes 40,000 independent
one-axis counts and 12,000 overlap comparisons. The [direct face
oracle](oracle.jl) computed 531,302 step totals from 10,000 donor
sets. Tests cover several speeds, coincident corners, repeated
durations, activation, depletion, final recombination and both file
formats. With 65 distinct speeds, the reader accepted a prefix of
2⁴⁸ steps and rejected the next step. The median costs were 82.9 and
253.0 μs for those two inputs.

## Costs and compatibility

A [bounded integer sweep and mandatory pair check](fallback.jl)
reduced the 65-speed, 4,098-step valid case from
[311.72 ms and 82,952,557 bytes](r492prior.txt) in the first exact
implementation to [205.7 μs and 130,525 bytes](r498revision.txt).
These are medians of five warm evaluations on one host. Each
implementation passed all 60 checks. The [validation comparison](budget-cost.jl)
alternated earlier and revised full readers for 13 pairs per case.
All 12 cases passed the predeclared 1.5 ratios. Maximum ratios of
medians were 1.146 for time and 1.061 for allocation.

The [initial JET run](jet-initial.txt) reported a possible field
lookup on Bool inside a generic partial sort. A direct scan now
keeps only the two narrowest compulsory intervals, comparing widths
by exact cross products. [JET](r498jet.txt) returned to zero package
reports and 86 external reports. The limit is unchanged.

- [Julia 1.13.5](r498tests.txt) and [1.13.6](r499tests.txt) each
  passed 7,210 registered reaction, collision and paired EM assertions.
- [Case 49](r498full.txt) passed [all 64 metrics](case49/49_reaction_statistics.csv).
  [Independent references](crosscheck.txt) agreed within 6.96 × 10⁻¹⁴.
  The [compound source](r498science.txt) passed 18 threshold checks
  and 170 paired injection checks.
- [Two](r495r2.txt), [four](r495r4.txt) and [eight](r495r8.txt) local
  Microsoft MPI ranks passed 57,890 checks after serial growth. These
  runs used the exact reader before the pair selection rewrite. They
  measure transport of the resulting populations on a single node.

## Reproduction

Use a checkout-specific test project, one Julia, BLAS and FFTW thread,
`--startup-file=no --threads=1,0 --compiled-modules=existing -O1 --check-bounds=yes`.
Use Julia 1.13.5 unless specified. From the checkout root, point
`REACTION_PRIOR` at the prior reaction sources of `7e831042` and
run [run.jl](run.jl) and [fallback.jl](fallback.jl) by absolute path.
The before run uses residence_files.jl in that earlier tree. The
intermediate results predate the exact overlap search and its
acceleration respectively.

Use [the elastic campaign](../thermal/cold/elastic/README.md#cost-and-reproduction)
for the registered selectors, science and Case 49 drivers. Run a copy
of [check49.py](../check49.py) beside this case49 directory. Use
[the migration procedure](../transport/README.md) for the rank tests.
Local paths were normalized in the records.
