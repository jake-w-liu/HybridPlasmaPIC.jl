# Cartesian offsets, metric cancellation, clocks and whole windings

The [original run](r697before.txt) and [revised run](r697after.txt)
used Julia 1.13.6 with bounds checks on one CPU thread. The affected
sources in the reference checkout at `82f41824` were identical to
`7968c3f0`. The latter supplied the base for the five geometry,
restart and integration changes in this study. All runs used one
BLAS thread.

* A force-free ion drifting by ±2^precision periods should return
  to its starting point. Rounding the absolute RK stage first gave
  position errors up to 1.33334 and density changes up to 4.0625.
  The revised stage reduces the full weighted displacement before
  rounding when the largest input displacement can span half a
  period. The signed tests returned exactly to their starting points.
* For r Aᵣ = 315 the radial divergence away from the axis at θ = 0
  is Aᵣ/(R₀ + r). Taking the difference of rounded metric factors
  produced zero or even the wrong sign. All eight values on rings
  2–5 in the two precisions now match. A separate [512-bit study](crosscheck.jl)
  includes independent Lagrange derivatives, angular neighbors and
  exact Cartesian wall and axis offsets. It passed 1,696 assertions.
* Six damaged material clocks had no possible history of exact
  half intervals. The old reader accepted all six. The new reader
  rejected each. The [boundary tests](boundary.jl) include short
  clocks, a model without a material wall and failed raw and
  archive replacements.
* The [original writer](history.jl) produced schema 3 toroidal states
  in Float32 and Float64. The new reader restored each format,
  republished the original state and wrote schema 4 after a step.

The [registered group](r697registered.txt) passed 6,533 assertions.
[Fresh readers](r697fresh.txt) passed 52 continuation and 1,296
unequal-rate RK assertions. The Hall wave showed orders 3.9998–4.0017
in time and 1.8879–1.9408 in space. These short checks leave the
long gas trajectory and broader performance qualification open.

## Costs

Seven warm samples per operation gave 1.85× and 1.74× for shear
and annular raw restore. Both missed the 1.5× time screen. The
25-sample checks below used the same eight steps and retained all
original measurements. [Before](r709before.txt) and [after](r709after.txt)
logs for the additional shear restore repeat include every sample.
The other rows are in the two main run logs.

| Median over 25 warm samples | Earlier µs | Revised µs | Earlier bytes | Revised bytes |
| --- | ---: | ---: | ---: | ---: |
| Shear step, 27 ions and tracer | 682.4 | 597.6 | 280,731 | 266,139 |
| Shear step, 216 ions and tracer | 3112.4 | 3049.6 | 905,971 | 891,395 |
| Shear raw restore | 1774.3 | 1855.9 | 163,085 | 163,101 |
| Annular raw restore | 16124.6 | 17775.3 | 7,989,445 | 7,989,333 |

The step rows use stationary particles. Reduced allocations apply
to the tested ordinary path. The slow path resolves errors in large
windings, so the original times for those cases lack matched accuracy.

## Reproduction

Use absolute paths for the project, this study and a new scratch
directory. Run from the corresponding checkout with
`--startup-file=no --threads=1,0 -O1 --check-bounds=yes`.
Run [study.jl](study.jl) with arguments `before $scratch` on the
original package and `after $scratch` on the revised one. Use a
new process for `fresh $scratch` on the revision. Run
[restore.jl](restore.jl) on both, then run this registered group.

```powershell
julia +1.13.6 --startup-file=no --threads=1,0 --project=$project -O1 --check-bounds=yes test/runtests.jl meshes/curvilinear_mesh meshes/toroidal_annulus_mesh models/sheared_hybrid models/toroidal_annulus_hybrid models/toroidal_hybrid_pic
```
