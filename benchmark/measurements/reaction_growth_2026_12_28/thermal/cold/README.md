# Cold ionization after partial recombination

An electron cannot ionize a target at zero relative speed or where the
tabulated cross section vanishes. With zero binding its stored velocity
is the incoming velocity. More generally, if total loss in the target
frame is exactly zero, positive weights and componentwise cooling
toward the target leave all velocities unchanged, even with a positive
binding energy below the rounding threshold.

Recombination records the incident velocities of partial survivors.
If every available primary is known, or the changes account for all
births, sum their recoil and lab-frame loss with **surviving** weights.
Two unit-weight primaries cooling from five to one require a recoil of
eight and a loss of 24 at unit mass. A stream also requires its
recorded work to convert target-frame loss to lab-frame loss. An
unrecorded incident velocity cannot always be recovered.

## Independent file decisions

* [First probe](before.txt) admitted 24 of 48 impossible records.
  After the initial eligibility correction a [second probe](morebefore.txt)
  still admitted 60 of 64 impossible records. All valid files survived.
* The [integrated run](r458combined.txt) retained the 80 physical cases
  and refused all 112 impossible cases, in both precisions and both
  file formats. It checked the saved state after each refusal. The
  842 independent assertions include 328 checks on positive subnormal
  probabilities at two zero draws, including both historical policies.
  The adjacent registered tests passed 6,804 assertions.
* The [lattice count and publication checks](r458support.txt) passed
  15,076 assertions. A separate [Julia 1.13.6 run](r463tests.txt)
  passed 6,287 checks. The [combined compiler check](r460jet.txt)
  reported zero package errors and 86 reports in Base and dependencies.
* [Six previous cases](../donors/partners/r440before.txt) and the
  [new process](r458after.txt) agree on all twelve file lengths and
  continuation checks. The second process peaked at 1,087,729,664 bytes.
  Those times are unpaired on a shared machine.

## Cost and reproduction

The [first attempt](explore.txt) repeated the table-knot calculation
for every birth, allocating over 30 MB for 4,096 markers per sign.
The reader now reuses a successful eligibility check only when the
target and the two velocities are identical within one batch of fixed
hazards. The [final benchmark](finalbench.txt) has 65,536 markers per
sign on 1,024 cells. All electrons ionize. It includes both precisions,
fixed and moving cold targets, a scalar area, table interior and knot.
For each case it compares the full validator with itself, twice the
same work and the new implementation using 11 alternating pairs.

Both ratios must be at most 1.5 for unchanged and changed work and
exceed 1.5 for doubled work. [All 36 comparisons](results.txt) passed.
Maximum changed ratio of medians was 1.209 and median of paired ratios
1.155. Minimum host allocation rose at most 0.97%. Many distinct
velocities at exact table knots remain a different workload.

Use Julia 1.13.5, one Julia, FFTW and BLAS thread,
`--startup-file=no --threads=1,0 --compiled-modules=existing -O1 --check-bounds=yes`.
Run [integrated.jl](integrated.jl) by absolute path from the package
root using a test project targeting the checkout. It includes
[cold.jl](cold.jl), [cold_full.jl](cold_full.jl) and [extra.jl](extra.jl).
The exploratory failures preceded the final changes on the partner
selection branch. For [bench.jl](bench.jl) set `REACTION_PRIOR` to a
checkout of `f84d064b` and pass `check`. It loads the earlier validator
under separate names. The original benchmark used the same file in
a private directory and formatted before timing. Repeat the
[partner tests and file protocol](../donors/partners/README.md)
with the new source and use [compare.py](compare.py) to reduce the logs.

## Post-reaction migration

The integrated reader also passed the [two](r462r2.txt),
[four](r462r4.txt) and [eight](r462r8.txt) rank tests on the same
Windows host. Each of the 14 processes passed 147 migration assertions
and 3,988 additional population checks. Peak process RSS ranged up to
1,309,020,160 bytes. This test advances the source serially before
migration. It gives no distributed reaction or multi-node timing claim.

Follow the [Microsoft MPI procedure](../../transport/README.md) with
the cold reader applied to the partner selection sources, using
the tags r462r2, r462r4 and r462r8. Run with a single Julia and BLAS
thread per rank, bounds checking on and `-O1`.
