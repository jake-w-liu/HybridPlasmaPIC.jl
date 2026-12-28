# Single-node strong scaling of the charged wave

Each job ran [the same driver](../../../pencil_implicit_wave.jl) on the
9³ mesh. A uses the implicit solve in `22c6f19d` and B uses the solve in
`34cf965c`, including the projection and weak Boris increment repairs.
The A checkout differs from that revision in one unused device collision
file. The B checkout differs in two unused Raycon files. Both use the
same benchmark, deposition, field and solver parameters.

Use Julia 1.13.5 with MPI.jl, PencilFFTs and PencilArrays, one OpenBLAS
thread, and a project pointing at the selected checkout. Set N to 2, 4
or 8 in the command below. We ran one group at a time on the Core Ultra 7
265K in the order B2, A2, A4, B4, B8, A8. Other applications remained
active on the workstation.

```
mpiexec -n N julia --startup-file=no --threads=1,0 --heap-size-hint=1G -O1 --check-bounds=yes --project benchmark/pencil_implicit_wave.jl cost
python summarize.py
```

After compilation each run checks convergence with 2, 4 and 8 steps.
The six temporal orders per run span 1.890 to 1.971. Five further
eight-step trials provide the [cost estimates](summary.txt). Each entry
is the median of the five maxima over ranks. The time and Julia allocation
counts exclude setup and diagnostics. The logs include setup time,
diagnostics time and maximum process resident size in bytes.

| MPI ranks | A ms/step | B ms/step | A MB/step | B MB/step | B speed relative to 2 ranks |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 2 | [52.66](se175A2.txt) | [54.71](se175B2.txt) | 25.67 | 26.01 | 1.00 |
| 4 | [37.83](se175A4.txt) | [40.10](se175B4.txt) | 20.52 | 21.02 | 1.36 |
| 8 | [37.33](se175A8.txt) | [40.11](se175B8.txt) | 17.88 | 18.86 | 1.36 |

The corrected solve used more allocated bytes per step at each rank
count. Four ranks reduced the median step time on this problem. Eight
ranks reduced the maximum allocation further with no measurable timing
gain over four. Time ranges overlap between A and B at each rank count.
Larger meshes and runs across nodes remain open.
