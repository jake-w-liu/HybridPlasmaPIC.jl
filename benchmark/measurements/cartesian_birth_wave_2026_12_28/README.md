# Coupled electrostatic response to pair creation

Starting from a cold wave on the physical RTX PRO 4000 Blackwell, the
CUDA stepper accelerated both signs and solved the evolving electric
field after every drift. The new particles start responding in the
interval after their birth. The independent [equations and acceptance
limits](contract.md) were fixed before the runs. SHA-256 with LF
endings was `fb3b5ee835ec2540ee916e88885223d6775d81dcb93fe59634bb6610445e1c08`.

[All 80 decisions passed](scores.txt). The table shows slopes with
one jackknife standard error, computed over seeds. J is measured
directly from the particle positions and currents. The final column
is the maximum absolute discrepancy across the four held-out means.
The 0.006 limit also rejected each of the three erroneous responses.
An early half kick alone changed at least one mean by 0.01199 or
more in every case.

| Case | Time order | Mesh order | Sampling exponent | Largest held-out error |
| --- | ---: | ---: | ---: | ---: |
| D2 Float32 supply | 0.974 ± 0.031 | 1.8834 ± 0.0002 | 0.385 ± 0.071 | 0.000951 |
| D3 Float64 supply | 0.969 ± 0.031 | 1.8850 ± 0.0002 | 0.387 ± 0.071 | 0.000987 |
| D2 Float32 photoionization | 1.029 ± 0.096 | 1.8921 ± 0.0003 | 0.525 ± 0.072 | 0.001239 |
| D3 Float64 photoionization | 1.013 ± 0.092 | 1.8943 ± 0.0003 | 0.525 ± 0.072 | 0.001192 |

The largest absolute mean current errors at the last time and mesh
levels were 0.009321 and 0.009892. The field to charge harmonic errors
were at most 1.66e−7 and 3.41e−16 in Float32 and Float64 respectively.
The mean charge magnitude never exceeded 2.43e−9. The runs used the
same seeds on both CUDA versions and dimensions. For each dimension,
all 336 observations reproduced across runtimes, excluding time,
allocation and memory columns. These repeats add no independent seeds.
The results cover cold TSC growth and one longitudinal mode. Finite
recoil, arbitrary perturbations and other shapes need separate studies.

## Reproduction

Run [wave.jl](wave.jl) in a CUDA-enabled project with Julia 1.13.5
outside MPI and one Julia and BLAS thread. Use dimension 2 or 3 and
a new TSV path as the two arguments. The source was the direct-write
implementation of `c273f4d6`. The synchronized first runs include compilation.
Device memory is the live value sampled after the snapshot, and RSS
is the high-water mark for the whole process. Use
`python score.py birth2v6.tsv birth3v6.tsv birth2v641.tsv birth3v641.tsv`
to recompute [the decisions](scores.txt).

| Runtime | D2 | D3 |
| --- | --- | --- |
| CUDA.jl 6.6.0 | [2,688 checks](birth2v6.txt) · [data](birth2v6.tsv) | [2,688 checks](birth3v6.txt) · [data](birth3v6.tsv) |
| CUDA.jl 6.4.1 | [2,688 checks](birth2v641.txt) · [data](birth2v641.tsv) | [2,688 checks](birth3v641.txt) · [data](birth3v641.tsv) |
