# Multi-cell implicit Yee measurements

The [solver guide](../../../docs/CUDA_IMPLICIT_YEE_EM.md#multi-cell-periodic-paths)
defines the trajectory and the two restart policies. Julia 1.13.5 ran
outside MPI on an RTX PRO 4000 Blackwell. Only one device workload ran
during the synchronized cost measurements. The CUDA changes were tested
in an isolated tree based on `f30c3c6e`.

| Experiment | CUDA.jl 6.4.1 | CUDA.jl 6.6.0 |
| --- | --- | --- |
| Implicit Yee, 770 assertions each | [log](mpfull641.txt) | [log](mpfull6.txt) |
| Direct quadrature and beam, 52 each | [log](mphys2641.txt) | [log](mphys26.txt) |
| Changed counts and continuation, 60 reads and comparisons | [write](mphistory2-write.txt) | [read](mphistory2-read.txt) |

From a Julia project containing CUDA and this checkout, run these
commands in the repository root. For cross-process replay follow the
instructions in the guide for each duration policy.

```sh
julia --startup-file=no test/runtests.jl device/cuda_implicit_yee_em
julia --startup-file=no benchmark/cuda_implicit_multicell.jl
julia --startup-file=no --threads=1 benchmark/cuda_implicit_multicell.jl --cost
```

The [cost run](mpcost1.txt) passed 108 checks. A slow beam at speed
0.25 uses the default or six-crossing path. The fast beam at 4.5 uses
the six-crossing path only. Each cell has eight markers, dx = h = 1/8,
and each run checks the oscillator phase, continuity, Gauss and work.
Medians in milliseconds pool two complete repetitions in opposite
orders after the first pass. Each repetition has three setup samples,
twelve steps after three warmups and three service calls after trial
zero. Peak process memory including compilation reached 1.758 GB.

| Cells | Path | Setup | Step | Diagnose | Save | Load | Archive | Resume | Host B/step | GPU B/step |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 64 | Default | 2.145 | 7.817 | 1.747 | 25.480 | 10.207 | 72.593 | 11.762 | 275,672 | 280 |
| 64 | Six, slow | 2.318 | 9.090 | 1.536 | 25.298 | 10.848 | 72.773 | 11.493 | 275,936 | 280 |
| 64 | Six, fast | 2.597 | 9.275 | 1.221 | 27.299 | 12.674 | 76.378 | 14.674 | 304,552 | 304 |
| 1,024 | Default | 3.416 | 11.100 | 1.902 | 28.824 | 13.190 | 79.910 | 13.867 | 382,088 | 1,488 |
| 1,024 | Six, slow | 3.381 | 12.955 | 1.861 | 29.590 | 15.296 | 80.696 | 15.653 | 382,248 | 1,488 |
| 1,024 | Six, fast | 2.998 | 13.540 | 2.334 | 34.360 | 16.586 | 83.882 | 19.119 | 416,552 | 1,632 |

The wider stencil cost 16–17% more on the same slow trajectory. CUPTI
recorded 71 device-to-host copies totaling 1,144 bytes for either slow
path and 78 totaling 1,264 bytes for the fast beam at either size.
One eight-byte host-to-device copy and three device-local copies
occurred per step. The device-local total rose from 12,288 to 196,608
bytes across the two sizes. All trajectory data remained resident.
