# CUDA implicit Yee residuals and transfers

These runs used the RTX PRO 4000 Blackwell on Windows, one Julia 1.13.5
thread and CUDA.jl 6.4.1 with scalar indexing disabled. Run
`julia --startup-file=no benchmark/cuda_implicit_wave.jl --cost` with
the checkout developed in the CUDA environment. Each process warmed
three steps at each size, synchronized 15 measured steps and traced
step 19 with CUPTI. All cost runs passed the twelve unchanged 10⁻¹⁰
checks against the transverse discrete wave. Each step took six trials.

The baseline is `ee576580`. Each subsequent source was applied to that
revision. The driver and wave are identical. The first change combines
absolute maxima and status. The next lets the opening velocities serve
as the first trial. The final change shares the orbit error check with
current deposition and both transverse right-hand sides. The files
below give all measured medians in process order. Other jobs were
active and the machine was shared.

| Run | Change | 256 cells, 4,096 markers, ms | 4,096 cells, 65,536 markers, ms |
| --- | --- | ---: | ---: |
| [ip0a](ip0a.txt) | Baseline | 11.1553 | 13.4059 |
| [ip2a](ip2a.txt) | Norms | 8.3429 | 11.2911 |
| [ip2b](ip2b.txt) | Norms | 12.2414 | 26.8237 |
| [ip0b](ip0b.txt) | Baseline | 17.6298 | 22.7165 |
| [ip3a](ip3a.txt) | Norms and seed | 9.8568 | 10.0440 |
| [ip3b](ip3b.txt) | Norms and seed | 8.6696 | 10.4986 |
| [ip4a](ip4a.txt) | Final | 11.8234 | 15.2292 |
| [ip0c](ip0c.txt) | Baseline | 13.3886 | 21.4283 |
| [ip4b](ip4b.txt) | Final | 8.5902 | 14.4973 |

Both final runs were faster at both sizes than the intervening
baseline. At 4,096 cells both were slower than the first baseline.
Timing alone does not resolve the effect of the final change. The
transfer and allocation changes reproduced across runs.

| Per measured step | Baseline | Norms | Norms and seed | Final |
| --- | ---: | ---: | ---: | ---: |
| Device to host, calls | 71 | 41 | 41 | 35 |
| Device to host, bytes | 1,144 | 1,288 | 1,288 | 1,048 |
| Host to device, bytes | 8 | 8 | 8 | 8 |
| Device to device, bytes at 256 | 98,304 | 98,304 | 0 | 0 |
| Device to device, bytes at 4,096 | 1,572,864 | 1,572,864 | 0 | 0 |
| CUDA allocations, bytes at 256 | 712 | 232 | 232 | 232 |
| CUDA allocations, bytes at 4,096 | 7,720 | 2,536 | 2,536 | 2,536 |
| Pool high water, bytes at 256 | 1,364,440 | 1,320,392 | 1,320,392 | 1,320,392 |
| Pool high water, bytes at 4,096 | 21,775,480 | 21,107,912 | 21,107,912 | 21,107,912 |

The host allocation medians for the last three processes were
276,776 / 318,664 / 276,712 and 365,400 / 439,768 / 365,400 bytes,
respectively. The pool reserved 32 MiB throughout. The high water
marks exclude driver and external library memory. There are no claims
for a different GPU, convergence history or number of species.

## Numerical checks

An [early run](ip1reg-excerpt.txt) failed both checks for the original
error label on a rejected transverse right-hand side. It reported the
correct category and component. The original label now survives with
the expanded list of participating kernels. The unchanged failure
checks passed [after correction](ip2reg.txt), after the [seed
change](ip3reg.txt) and in the [final bounds-checked suite](ip4reg.txt).
The latter passed 1,573 assertions covering periodic CUDA implicit Yee
and the electrostatic origin checks. The suite includes both species
orders for a rejected force and four successive one-trial acceptances
with distinct public endpoints, retained opening velocities and restart.

On CUDA.jl 6.6.0 the [charged waves](ip4wave.txt) passed 70 assertions.
The reader also passed 480 checks on files saved with the earlier
CUDA.jl 6.4.1 solver. Run `benchmark/cuda_implicit_restart.jl read DIRECTORY`
with `HPIC_CUDA_IMPLICIT_ALL=1` for [schemas 1–8](ip4rdall.txt), or
`HPIC_CUDA_IMPLICIT_TURNS=1` for [schemas 19, 20, 23, 24, 27, 28, 31
and 32](ip4rdturns.txt). Each case reads raw and archived states and
compares continuation with the saved reference apart from provenance.
