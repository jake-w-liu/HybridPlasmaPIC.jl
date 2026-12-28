# Oblique elastic events and their reaction histories

In a cold gas the centre velocity and the outgoing relative component
can nearly cancel. In a second failure, rounding the velocity difference
before squaring it could change whether a zero draw produced an event.
Both affect the next physical decision, including the number of newborns.

| Probe | Before | With the correction |
| --- | --- | --- |
| 512 oblique residuals per precision | 47 Float32 and 59 Float64 erased | 1,024 matched rounded high-precision vectors |
| Four ionization decisions after scattering | Two missed births and two extra | All four matched |
| 1,350 rational threshold comparisons | 40 missing and 65 extra events | All matched |
| Modified depth tags on mixed beams | Four accepted | Four rejected before publication |

The [original vectors](base.txt), [thresholds](frozen_stress.txt) and
[coupled runs](coupled_before.txt) used the elastic code that shipped in
fb7d0429. The [independent checks](rel137combined.txt) and
[coupled repeats](rel137coupled_after.txt) include a separate 1,722-case
midpoint sweep. The cold-gas control gave the same 25,664 events out of
65,536 in each precision. The largest absolute standardized discrepancy
was 2.90. All [3,959 package checks](rel137suite.txt) and
[64 Case 49 checks](rel137case49_check.txt) passed. After conversion of
commas to tabs the output agreed byte for byte with [the earlier
workstation record](../rc110case.tsv).

A [warm control](rel137ordinary.txt) used 65,536 particles with workspace
supplied. The repeated velocity hashes and next RNG words matched for
both precisions. Neither invocation allocated after warmup. The median
of 35 trials changed from 2.993 to 2.985 ms for Float32 and from 3.490
to 3.375 ms for Float64. Shared machine load limits timing conclusions.

## Restart and reproduction

Use Julia 1.13.5 with `--startup-file=no --threads=1,0 -O1 --check-bounds=yes
--heap-size-hint=1G` and single-threaded BLAS and FFTW. Copy the Julia
drivers here into one fresh directory. Run each in a separate process
with its package checkout as the working directory and a matching test
environment. The writers share a checkpoints directory next to the drivers.

1. Run [history_write.jl](history_write.jl) with the elastic code before
   fb7d0429. The [first writer](rel137old.txt) used 368f388f with the
   unrelated pencil optimization. Run [intermediate.jl](intermediate.jl)
   and [typical_after.jl](typical_after.jl) with the elastic code of
   fb7d0429. The [second writer](rel137mid.txt) used that change over
   60e6b186. Its exact depth used the rounded velocity difference.
2. Run [combined.jl](combined.jl), [coupled_after.jl](coupled_after.jl),
   [suite.jl](suite.jl) and [case49_check.jl](case49_check.jl) with the
   correction over 2fc827a7. The 116 history checks cover the old laws
   and the new tag for the difference of the two represented velocities.
   They include raw and archive reads, diagnostics, a zero step and
   positive continuation. Changing the tag on a distinguishing record
   must fail without changing the destination.

This experiment covers serial CPU Float32 and Float64. It does not
qualify other backends or the complete P36 performance envelope.
