# Serial and resident CUDA cold waves at matched error

On both branches only the 32-cell variants met the frozen component
limits. All 18 trials at that resolution qualified. All 18 trials at
16 cells exceeded the magnetic error limit. Every process completed
within its resource limits. At 32 cells there are only 512 markers
and eight magnetic subcycles per step. The single-thread CPU runs
finished first for both waves, including startup, and spent less
time in evolution as well. These timings cover a small wave on a
shared workstation. They cannot predict a crossover size.

The [launch record](launch.txt) starts with both campaign hashes
before any measurements. Absolute output paths are shortened. Source
`b63d5be8` ran on Windows with Julia 1.13.5, one Julia thread and
one BLAS thread. The [hardware record](whistler/hardware.toml) identifies
the Intel Core Ultra 7 265K and one NVIDIA RTX PRO 4000 Blackwell.
[Build](whistler/build.toml) and [package inventory](whistler/packages.toml)
identify CUDA.jl 6.4.1, FFTW.jl 1.10.0 and the dependency trees.

The limit is 2 × 10⁻⁶ separately on the real and imaginary magnetic
components, including the reference uncertainty. The error column
takes the largest of both upper bounds over all 33 sample times and
three repetitions. Each fresh process has a 300 s wall limit and a
4 GiB host limit. The CUDA pool reservation limit is 1 GiB and total
host–device traffic is limited to 16 MiB. All copy traces report zero
dropped records. The CPU and CUDA runs used identical quiet starts
before conversion to storage precision and the same continuum oracle.

Times are medians across three launches. The range gives the shortest
and longest launch. Host and pool memory and traffic are maxima.
Wall time includes startup, imports, compilation, measurement and
output. The other columns measure compilation inside setup and
evolution, setup excluding that compilation, and evolution plus
sampling excluding that compilation. They need not sum to wall time.
The CUDA runs include synchronization and CUPTI. Traffic includes
construction and all samples in both directions, excluding internal
copies. Pool reservation excludes context and non-pool storage.

## Whistler

[Score report](whistler/report.json) and [pinned inputs](whistler/campaign.toml).

| Solver | Cells | Pass | Largest absolute error | Wall, s | Range, s | Compile, s | Setup, s | Steady, s | Host, MiB | Pool, MiB | Traffic, MiB |
| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| CPU Float64 | 16 | no | 4.07423e-06 | 11.860 | 11.851–33.896 | 4.5495 | 0.0026 | 0.0186 | 722.883 | — | — |
| CUDA Float32 | 16 | no | 4.07425e-06 | 44.763 | 40.819–93.845 | 13.3851 | 2.4991 | 8.0330 | 1812.152 | 32.000 | 7.878 |
| CUDA Float64 | 16 | no | 4.07423e-06 | 48.723 | 47.852–49.157 | 12.6555 | 2.4942 | 10.6438 | 1803.211 | 32.000 | 5.698 |
| CPU Float64 | 32 | yes | 1.02647e-06 | 11.953 | 11.446–13.206 | 4.6803 | 0.0032 | 0.0490 | 718.707 | — | — |
| CUDA Float32 | 32 | yes | 1.02652e-06 | 47.511 | 46.672–55.074 | 13.4782 | 2.6501 | 14.7950 | 1819.883 | 32.000 | 9.109 |
| CUDA Float64 | 32 | yes | 1.02647e-06 | 52.279 | 50.557–53.817 | 11.9984 | 2.5423 | 18.0958 | 1938.289 | 64.000 | 7.261 |

## Ion cyclotron

[Score report](ioncyclotron/report.json) and [pinned inputs](ioncyclotron/campaign.toml).

| Solver | Cells | Pass | Largest absolute error | Wall, s | Range, s | Compile, s | Setup, s | Steady, s | Host, MiB | Pool, MiB | Traffic, MiB |
| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| CPU Float64 | 16 | no | 2.98329e-06 | 11.235 | 10.267–12.799 | 4.5629 | 0.0026 | 0.0167 | 721.547 | — | — |
| CUDA Float32 | 16 | no | 2.98328e-06 | 41.905 | 41.547–42.161 | 13.8061 | 2.7789 | 8.1038 | 1732.375 | 32.000 | 7.883 |
| CUDA Float64 | 16 | no | 2.98329e-06 | 44.433 | 41.590–48.437 | 12.3205 | 2.6559 | 9.2509 | 1794.598 | 32.000 | 5.704 |
| CPU Float64 | 32 | yes | 7.48934e-07 | 11.815 | 10.053–12.339 | 4.5491 | 0.0030 | 0.0557 | 729.312 | — | — |
| CUDA Float32 | 32 | yes | 7.48885e-07 | 47.652 | 47.338–49.075 | 13.6689 | 2.5531 | 14.0566 | 1841.320 | 32.000 | 9.121 |
| CUDA Float64 | 32 | yes | 7.48934e-07 | 57.709 | 53.547–58.391 | 12.3232 | 2.5466 | 17.5397 | 1940.066 | 64.000 | 7.272 |

## Reproduce and verify

Run the [campaign driver](../../matched_cuda_wave.jl) from the clean
source revision using the [campaign instructions](../../../validation/ERROR_MATCHED_CAMPAIGN.md#serial-and-nvidia-cold-waves).
The measurements are preserved under each branch and include the
observations, logs, receipts, limits and references for failed
configurations as well as successful ones.

To rescore the stored records, run the following from this directory
using Python 3.11 or later. The two printed reports should match the
stored JSON after parsing.

```sh
for branch in whistler ioncyclotron
do
    python -B ../../../validation/error_matched_campaign.py "$branch/campaign.toml" --sha256 "$(cat "$branch/campaign.sha256")"
done
```
