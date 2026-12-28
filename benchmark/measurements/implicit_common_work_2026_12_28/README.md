# Raw and corrected currents must share the same electric midpoint

At `e8053169`, a charged pencil step reported raw and corrected work
−0.03529461008030325 and −0.03367152388905191 in Float64. Replacing the
raw current by the corrected one left both independent bounds satisfied.
Their difference in work would require two different electric midpoints.
The original current correction was nonzero.

[The spectral history check](../../../docs/IMPLICIT_EM.md) now uses the
current inner product as well. Its two diagonal inequalities and one
determinant inequality together test every linear combination. Ranks
include a sixth field sum in the existing reduction. The history remains
a set of necessary conditions. It cannot identify a unique opening field.

## Evidence

The [two-dimensional construction](proof.py) uses rational arithmetic.
[An independent solve](direct.jl) checks the stored moments against
the shortest vector giving two prescribed inner products. It includes
zero, proportional and nearly parallel currents, subnormals and large
exponents. All 2,912 assertions passed. The projection cases included
786 admissible and 462 inadmissible pairs per precision.

[The continuation experiment](history.jl) used one and two ranks, Float32
and Float64. It checked identical currents, doubled current and a change
to one component of a multiple on one rank. Live diagnostics, step zero,
save and restore accepted all 48 inconsistent cases before the fix and
rejected all 48 afterwards. The test also checked rollback and reentry.
Across all 24 same-layout replay trials the field and particle values
matched exactly. For 24 changes of rank count (one to two and two to one),
the largest absolute changes were as follows.

| Precision | Field | Particle |
| --- | ---: | ---: |
| Float32 | 9.50e−8 | 5.97e−8 |
| Float64 | 4.45e−15 | 2.18e−14 |

The serial run passed 1,815 checks covering spectral and Yee implicit
EM and their clocks. The pencil suite gained four checks per rank. The
two-rank wave and refinement studies passed 27 and 1,648 checks per rank.
The 144-step ensemble passed 724 checks per rank with maximum errors
1.342e−11 in fields, 6.251e−12 in particles and 9.537e−13 in work.
See [the serial log](log/final1.txt) and [the pencil log](log/final2.txt).
The source changes from the archived run match the staged diagnostic,
documentation and test changes. Host paths in logs are abbreviated.

## Cost

[Five warm trials](log/metrics.tsv) took the maximum over ranks for each
operation, then the median across trials. At two ranks the largest
per-rank step allocation rose 0.13% in Float64 and 0.25% in Float32.
Diagnostics rose from 678,957 to 688,973 bytes and from 687,496 to 701,040.
Step time rose from 13.63 to 19.86 ms and from 10.99 to 12.65 ms.
Maximum process memory in that sample rose from 1.107 to 1.133 GB,
including compilation. Separate runs on this shared workstation have
considerable scheduling variation, including a 4.76-fold median slowdown
in one-rank Float32 diagnostics. We retained that measurement.

[The repeated run](log/paired.tsv) alternated versions in A, B, B, A
order on a single rank. For each process and precision we discarded
trial zero, grouped the 49 remaining observations into sevens and took
the median of the 14 group medians per version. The step ratios were
0.919 and 0.845. Float32 diagnostics gave 0.812 while Float64 saving
took 1.369 times as long. The extra allocation was repeatable. Timing
changes varied in direction. No speed improvement is established.

## Reproduction

Use a scratch copy of this directory, independent of both checkouts.
From each package root run Julia 1.13.5 with
`--startup-file=no --threads=1,0 --heap-size-hint=1G -O0 --check-bounds=yes`
and one BLAS thread. Activate the corresponding development project with
MPI, MPIPreferences, PencilFFTs and PencilArrays. The logs list versions
and the Microsoft MPI runtime. Use the same scratch directory for both
versions so the new reader sees the original writes.

1. With the original source at `e8053169` run `history.jl write 1` on
   one rank and `history.jl write 2` with `mpiexec -n 2`.
2. Include the common midpoint changes to the spectral diagnostics
   and pencil reduction and their regression tests. Run `history.jl check 1`
   on one rank, `history.jl check 2` on two, then `complete1.jl` on one
   and `complete2.jl` on two for rank changes and additional checks.
   Run `direct.jl` on one. The small analytic test runs with Python 3
   as `python proof.py`.
3. For the longer repetition, run `paired.jl LABEL 1` with labels
   A1, B1, B2, A2 using the original checkout for A. Each launch is
   a fresh process. Use `python metrics.py 1 2` and `python paired.py`
   to recompute the medians from the archived logs.
