# Small spline weights on negative periodic images

In a five-cell unit-spacing grid, adding a short negative remainder to
the period can round the point onto a knot. [splines.jl](splines.jl)
places a large but finite value at a node whose true contribution
is one. It checks both gather and deposition.

| Shape | Coordinate | Source or field magnitude |
| --- | --- | --- |
| CIC | −δ | 1/δ |
| TSC | prevfloat(−1/2) | 2 divided by the squared distance to −1/2 |
| PCS | −δ | 6/δ³ |

Here δ is one eighth of the spacing above one in the particle precision.
[All six prior CPU cases](r713before.txt) produced zero. [All six revised cases](r713after.txt)
produced one. The stencil uses the signed offset from the last periodic
node whenever adding the period would lose bits. It accounts for the
difference between the period and the number of cells times the stored
width. The [registered group](r711cpu.txt) passed 4,768 assertions on
Julia 1.13.6, including multidimensional gathering, serial and threaded
deposition, moments, thermal exchange and host chart arithmetic.

## Ordinary points

These paired workloads use identical seeded positive positions on a
257-node grid. Each sample gathers and deposits 65,536 markers. Both
versions allocated zero bytes per pair after warmup. All eight sums
of gathered values matched between versions. The table gives medians
in microseconds from 25 samples per run on a shared CPU.

| Shape | Float32 earlier | Float32 revised | Float64 earlier | Float64 revised |
| --- | ---: | ---: | ---: | ---: |
| NGP control | 919.1 | 966.4 | 908.9 | 891.0 |
| CIC | 1362.4 | 970.7 | 1028.1 | 896.5 |
| TSC | 1671.2 | 1115.1 | 1728.4 | 1115.9 |
| PCS | 2182.5 | 1492.8 | 1751.8 | 1602.1 |

The [first measurement](r712before.txt) failed the Float64 NGP work
comparison. The difference of two long Float64 reductions was
1.819×10⁻¹¹ against 1.455×10⁻¹¹. Repeating the reductions at 256 bits
on the same samples gave exactly zero. Both revised logs retain the
plain difference alongside the higher precision check with the
original limit. Neither reduction is in the timed code.

Run `splines.jl before` on the CPU midpoint version (the measurement
used `7968c3f0` plus the CPU changes in `aad3a7af`) and
`splines.jl after` on `26c48418` plus these spline changes.
Use Julia 1.13.6, the project resolving each checkout and
`--startup-file=no --threads=1,0 -O1 --check-bounds=yes`.
No physical Apple hardware was available. Host checks do not
establish Metal compilation or execution.

## Metal source checks

The [host arithmetic runner](r717host.txt) passed 1,740 rational NGP
comparisons and six signed spline coordinate controls on Julia 1.13.6.
It ran `test/coupling/metal_ngp_chart.jl` on the CPU. The corresponding
gather, vector gather, deposition and wide-axis checks in
`test/device/metal_particles.jl` require an Apple GPU and remain open.
