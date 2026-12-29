# Shared launch density and power bounds

An independently reconstructed C-Mod split had electron dose
0.000189792299 on the transmitted leg. Moving its birth from before
absorption to 0.0139698223 after absorption at 0.0139646122 and
omitting the optional geometry changed the accepted annular share
from 0.223539 to 0.242818 under midpoint deposition. A separate
two-split case admitted three times the available power after
removing the intermediate log powers.

The amplitude launch now fixes the birth even without geometry.
Each split propagates the largest surviving power in the absence of
damping. Recorded incoming power still requires exact equality at
a split. When only parent indices survive, the incident sample at or
before launch bounds the transmission. Missing absolute launch powers
can leave that upper bound uninformative. [Before](lineage-before.txt),
12 of 38 checks failed. [After](r384joint.txt), all 38 and all 15
parent-only checks passed.

## Density on coincident surfaces

Outside the profile blend, doubling the density and halving the
electron temperature left both pressure and the reproduced trace
unchanged. Either that substitution or an inconsistent ion number
replaced step 2 with step 1 in eight [raw restores](density-before.txt).
The ion history supplies the exact charge-weighted number on a
quadrature row. For grid precision T the bound on twice the nodal
rounding error is eps(T) times that number plus the smallest positive
grid value. Positive normalized averages preserve the bound. After SI
conversion allow half a Float64 spacing at the represented density.
The two histories must agree within that bound on every shared row.

The [rerun](r384joint.txt) passed 64 common-density checks, 10
reversed-mixture archive checks, 156 rounding cases and 33 pressure
and projection checks. The bound cannot recover every nodal history.

## Why the total-velocity screen still fails

The [joint writer](write.txt) passed its 366 controls and 38/40
convergence checks. The [reader](read.txt) passed 276 restart checks
and 95 mechanism checks. Let E be the electron-only difference
between successive resolutions and I the corresponding change in
the combined solution after subtracting the electron-only result.
The total difference is E + I. For any angle the norm is between
the absolute difference of the two norms and their sum. With a
relative margin of one part per million on each [measured norm](norms.txt),
the first lower bound divided by the final upper bound is at least
7.6436 for helium and 15.7611 for deuterium. The [ten checks](bounds.jl)
include an exact fifth-power comparison against the 1.3 order limit
over two halvings.

| Species | Lower bound on order | Total velocity | Isolated response |
| --- | ---: | ---: | ---: |
| He | 1.467 | 1.855 | 0.949 |
| D | 1.989 | 2.001 | 0.949 |

Both total orders exceed the required 0.7–1.3 interval even under
the most favorable relative direction on these grids. The isolated
response diagnoses the mixture of errors. The two failures remain
open.

## Reproduction

Use Julia 1.13.5 on Windows with `--startup-file=no --threads=1,0
--check-bounds=yes -O1`, one BLAS thread and one FFTW thread.
From the source root run [verify.jl](verify.jl), then [packages.jl](packages.jl).
The first command includes the stored norm calculation. The
[package run](r384packages.txt) passed 2,056 assertions in addition
to the standalone controls. The first [local checks](r384verify.txt)
only printed the parent-only comparisons. The final driver asserts
all 15. The [JET run](r385jet.txt) also included the in-progress
implicit shape extension. It reported no package errors and 86
reports in dependencies.

The original probes used `7a1be2ef` and the follow-up used `0183f2fb`
plus the changes in this study. For the independent [science run](campaign.txt)
use [science.jl](../../branches/science.jl). To repeat the paired
writer and reader set RAYCON_STUDY to a fresh empty directory.
Run [dual.jl](../dual.jl) with `write` and [followup.jl](../followup.jl)
with `read` in a fresh process. The writer exits with the two rate
failures after creating the records.
