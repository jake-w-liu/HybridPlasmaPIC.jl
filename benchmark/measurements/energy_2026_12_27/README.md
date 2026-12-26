# Energy diagnostics on the December workstation branch

[The paired benchmark](../../energy_budget.jl) compared the code at
`8afe400d` with `af1cff8b` on GitHub-hosted Linux with Julia 1.13.5.
All 614 profiles passed on this single candidate revision. Each job
also passed 60 same-work and four doubled-work controls. The three
large-field jobs used `MALLOC_MMAP_THRESHOLD_=1048576`.

| Matrix and hosted log | Profiles | Highest ratio of medians | Highest median paired ratio |
|---|---:|---:|---:|
| [Ordinary](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/51968290209/job/160677099548) | 324 | 1.249 | 1.246 |
| [Mixed closure precision](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/51968290209/job/160677099760) | 54 | 1.102 | 1.103 |
| [Large particle population](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/51968290209/job/160677099839) | 88 | 1.008 | 1.008 |
| [Signed field](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/51968290209/job/160677099902) | 16 | 1.035 | 1.035 |
| [32³](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/51968302557/job/160677139019) | 44 | 1.140 | 1.142 |
| [80³](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/51968307816/job/160677156592) | 44 | 1.106 | 1.105 |
| [128³](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/51968312658/job/160677171741) | 44 | 1.212 | 1.213 |

[The tab-separated record](ratios.tsv) includes every profile and
control. Matrix name is part of the profile identity. For example,
the mixed matrix deliberately reverses the closure precision for a
given grid. Each row contains the medians of 48 calibrated batch times,
the ratio of those medians, the median of the paired ratios and
the two per-call allocation measurements. Absolute batch times depend
on calibration. Compare ratios within each row.

A second reduction of all 50,976 timing pairs from the job logs checked
that each printed energy tuple, byte count and allocation count matched
within its pair, and each measured call had zero reported compilation
time. Both statistics reproduced the recorded ratios to a relative
tolerance of 10⁻¹⁴. The benchmark also compares every result with the
reference value and checks requested allocation sizes for large grids
with inertia. The largest candidate ratio exceeded one, so passing
the existing 1.5 regression limit does not establish a speedup.
The release revision still needs its own run.
