# Frozen magnetic stability bounds

A Cartesian transport step first checks the maximum absolute ion speed
component, maximum absolute magnetic component and maximum reciprocal
density. This comparison isolates those checks. The old path in
[cost.jl](cost.jl) performs seven reductions. The new path reduces the
three quantities together, alternating two pairs of idle FFT arrays
between blocks. It reuses the four-element decision vector and flags
invalid density or field samples. No array grows with the number of
steps.

## Paired measurements

On an RTX PRO 4000 Blackwell, Julia 1.13.5 with one thread, each
precision, grid and CUDA.jl release had 31 warm, synchronized pairs.
The first implementation alternated between trials. Every return value
had to equal the separate reduction result exactly. Median times are in
microseconds. Ratios use the two medians. Times include host waiting
and can vary with other work on the machine.

| CUDA.jl | Precision | Cells | Separate | Fused | Ratio | Faster pairs |
| --- | --- | --- | ---: | ---: | ---: | ---: |
| 6.4.1 | Float32 | 8 × 4 × 3 | 520.6 | 117.1 | 4.45 | 31 |
| 6.4.1 | Float32 | 32 × 16 × 8 | 1069.7 | 226.8 | 4.72 | 31 |
| 6.4.1 | Float64 | 8 × 4 × 3 | 1918.7 | 315.4 | 6.08 | 31 |
| 6.4.1 | Float64 | 32 × 16 × 8 | 1415.0 | 233.6 | 6.06 | 31 |
| 6.6.0 | Float32 | 8 × 4 × 3 | 1086.8 | 376.5 | 2.89 | 30 |
| 6.6.0 | Float32 | 32 × 16 × 8 | 660.6 | 179.5 | 3.68 | 31 |
| 6.6.0 | Float64 | 8 × 4 × 3 | 4647.8 | 243.7 | 19.07 | 30 |
| 6.6.0 | Float64 | 32 × 16 × 8 | 641.4 | 135.8 | 4.72 | 31 |

The CUDA profiles show seven device-to-host copies of one scalar each
falling to one transfer of four scalars. Total payload fell from 28 to
16 bytes for Float32 and from 56 to 32 bytes for Float64. Median
device allocation fell from 28–336 bytes to zero. Median host
allocation fell from 14,200–27,512 to 7,464–9,816 bytes. The
[tabulation](r790cost.txt) covers only the stability check. The full
step still has other reductions and transfers. The separate whole-step
runs lack paired controls.

## Reproduction and scope

Run the following from the package root in each standalone CUDA project.
The archived r742 measurements used an earlier transport candidate with
the same reduction kernels. Each file includes both timed functions,
profile events and 284 passing checks. The prior-only r741 runs and
r743 transport tests record that earlier experiment. The r790 transport
rerun on top of `b69cd4b2` passed 643 checks on each build, including
block tails, more than two levels of reduction, invalid samples and
restart. The speed measurements do not cover subsequent force changes.

```
julia --startup-file=no --threads=1,0 --compiled-modules=existing -O1 --check-bounds=yes benchmark/measurements/cuda_transport_2026_12_30/rates/cost.jl current
python -B benchmark/measurements/cuda_transport_2026_12_30/rates/paired.py
```

[paired.py](paired.py) reads the archived r742 logs. It checks the
profiled copy counts and the complete trial numbering independently of
the time comparisons.
