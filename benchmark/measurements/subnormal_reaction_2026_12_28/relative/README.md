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

## Hosted Case 49 repeats

Both GitHub jobs ran Julia 1.13.5 and passed 64 of 64 checks. In each
artifact the case CSV and summary agreed on all numerical values.

| Job | Artifact | Result table | Rows differing numerically from workstation |
| --- | ---: | --- | ---: |
| [fb7d0429](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/52254439785/job/161600225540) | 18034432445 | [TSV](host49-fb7d0429.tsv) | 16 |
| [9a3f622f](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/52257731217/job/161610978290) | 18035122645 | [TSV](host49-9a3f622f.tsv) | 17 |

The first table reproduced the earlier b7234019 CSV and the second
reproduced 04d6362c after conversion to commas and LF. The same two
numerical results occurred before both elastic repairs. Eleven rows
differed between the hosted tables. Absolute differences reached
1.12 × 10⁻¹⁵ for a measurement, 2.78 × 10⁻¹⁷ for an expectation and
6.19 × 10⁻¹⁴ for an error. All tables agreed on metric names, error
conventions, tolerances and decisions.

## Repeats with translated impulses

The [moving-target revision](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/52261291023/job/161624656629)
at c383debe passed 64/64. [Its table](host49-c383debe.tsv) from
artifact 18037685923 reproduces the 9a3f622f variant exactly. After
the normal-drift correction, the [916c16b1 run](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/52269856164/job/161652284744)
also passed 64/64. [That table](host49-916c16b1.tsv) from artifact
18039858920 reproduces the fb7d0429 variant exactly. The case CSV and
validation summary agreed on all numerical entries for each run.
These repeats check the wider reaction statistics. Direct probes of
the extreme impulses are in [the translated drift study](../moving/translated/README.md).
