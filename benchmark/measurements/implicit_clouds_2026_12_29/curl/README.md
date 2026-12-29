# Uniform axial fields in the distributed midpoint curls

A uniform field is a stationary solution of the vacuum equations. On a
7 × 11 × 3 odd grid, the distributed transform of the large constant
term contaminated transverse derivatives. With zero relative tolerance,
the [two-rank control](r411before.txt) accepted four altered endpoints.
At h = 1/4 and c = 2 the electric seed probes Faraday's equation and
the magnetic seed probes Ampère's equation. Differentiating the
represented midpoint by the odd trigonometric cardinal formula at
256 bits gives the following maxima.

| Type | Reported defect | Actual defect | Limit of 128 ε | Actual / limit |
| --- | ---: | ---: | ---: | ---: |
| Float32 | 1.094e-5 | 8.995e-5 | 1.526e-5 | 5.895 |
| Float64 | 2.771e-14 | 8.792e-14 | 2.842e-14 | 3.094 |

Another 28 inputs at larger amplitudes failed before publication.
The control ends with the failed collective assertion (MS-MPI exit −3).
The corrected results on [two](r411steady2.txt), [four](r411steady4.txt)
and [eight](r411steady8.txt) local ranks preserve all 32 equilibria on
each layout. The four moderate fields agree exactly with serial and
have zero independent residual. Both signs of the larger fields have
zero spurious curl, residual and iterations. The MPI suite also places a
unit jump across pencils over a large background. It differentiates the
jump directly and checks that the force still sees the unmodified field.

| Ranks | Suite checks summed over ranks | Largest process RSS, bytes |
| ---: | ---: | ---: |
| [2](r411mpi2.txt) | 3,879 | 1,444,708,352 |
| [4](r411mpi4.txt) | 6,915 | 1,423,269,888 |
| [8](r411mpi8.txt) | 12,987 | 1,446,506,496 |

## Cost and reproduction

The [plan](plan.md) uses two concurrent two-rank processes with
alternating measurements in the charged circular wave driver.
[Control](r413waveA.txt) and [candidate](r413waveB.txt) passed all
69 checks per rank, including orders from 1.890 to 1.971. Six
measurements per build give median step time 50.28 → 51.07 ms and
20.538 → 20.624 MB allocated per step. No individual or median
comparison crossed 1.5 in the [reduction](comparison.txt). The new
collective reduces four times the sum of the grid lengths in floating
point values per residual. It reuses the divergence scratch. These are
shared-host timings with local communication only.

Use Julia 1.13.5, one Julia and BLAS thread per rank, MS-MPI on
Windows and the CPU pencil test environment. The control was
`037db446`, the candidate `950be543` with the accompanying solver
and MPI test changes. Set the working directory to the corresponding
checkout and use the same absolute path to [independent.jl](independent.jl)
and [uniform.jl](uniform.jl) in both builds.

```text
mpiexec -n N julia --startup-file=no --threads=1,0 -O1 --heap-size-hint=1250M --check-bounds=yes --project=ENV DIR/independent.jl
mpiexec -n N julia --startup-file=no --threads=1,0 -O1 --heap-size-hint=1250M --check-bounds=yes --project=ENV DIR/suite.jl runN mpi/pencil_implicit_empic
mpiexec -n 2 julia --startup-file=no --threads=1,0 -O1 --heap-size-hint=1250M --check-bounds=yes --project=ENV benchmark/pencil_implicit_wave.jl ROLE SHARED
python DIR/compare.py
```

The [suite wrapper](suite.jl) writes one stream per rank to the active
environment directory. The transcript concatenates them in rank order.
For the wave runs use roles A and B with one new empty directory.
[compare.py](compare.py) skips the three order measurements on each
side and pairs subsequent trials in collection order.
