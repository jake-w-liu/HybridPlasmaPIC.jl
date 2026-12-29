# A neutral pair that distinguishes matched deposition from two scatters

The endpoint of the half-period migration in the MPI/CUDA qualification
case is about 0.006288424 in Float32. With 256 cells, weight 2¹²⁰
gives a charge density of magnitude 2¹²⁸. The TSC kernel evaluates
the individual terms in Float64 before storing them in Float32.
At this endpoint the peak was only 2.0341143 × 10³⁸. Depositing
the opposite charge next restored each bin to zero. The old control
could therefore pass even if ordinary deposition replaced matching.

Doubling the weight puts the smallest possible central contribution
at 2¹²⁸, above the largest finite Float32. The Float64 case retains
2¹⁰¹⁶. Both signs must return status `[5, 1, 1]` on an ordinary
scatter, while matched deposition must finish with status zero
and leave the bins exactly zero. Solver code and tolerances are unchanged.

| CUDA.jl | Checks | Old Float32 ordinary scatters accepted | Revised controls rejected | Matched scatters with empty bins |
| --- | ---: | ---: | ---: | ---: |
| [6.4.1](r688neutral641.txt) | 58/58 | 6 | 12 | 18 |
| [6.6.0](r688neutral6.txt) | 58/58 | 6 | 12 | 18 |

[physical.jl](physical.jl) ran on an RTX PRO 4000 Blackwell on Julia
1.13.5 with the benchmark and regression edits applied to `fe27fc8b`.
The script selects all three weights explicitly. Run at the package
root using a project that resolves the checkout, MPI.jl and each
CUDA.jl release in turn.

```powershell
julia +1.13.5 --startup-file=no --threads=1,0 --project=$project benchmark/measurements/cuda_slab_float32_2026_12_29/neutral/physical.jl
```

Each launch used one device outside MPI. Widths correspond to 2, 4 and 8
equal logical slabs. No messages crossed devices. The [wave study](../wave/README.md)
uses separate, unequal partitions. Neither experiment establishes physical
multi-rank migration, restart or scaling.
