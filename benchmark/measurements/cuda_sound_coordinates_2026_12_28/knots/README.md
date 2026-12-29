# Float32 motion near a shape knot

The rounded sum of a public coordinate and its Float64 remainder can
place a particle on the wrong grid node. A small remainder can also
carry the entire weight at the edge of a spline.

* The previous stencil formed a cell quotient before subtracting
  a knot. Among 5,124 node weights, 57 NGP, 119 CIC, 118 TSC and
  123 PCS comparisons failed on [6.4.1](r404old641.txt) and
  [6.6.0](r404old6.txt). Locate a nearby knot and subtract it with
  a fused operation in physical units before adding the remainder.
  All weights pass the original relative limit of eight Float64
  epsilons with zero absolute tolerance. The maximum was 1.5 epsilons.
* A rounded drift could still land on the wrong side. With spacing
  Float32(1/5), x = 1/2, v = (1 + 2⁻²³) 2⁻¹² and h = (1 − 2⁻²³) 2⁻¹⁵,
  the endpoint lies 2⁻⁷³ below an NGP tie. The first candidate gave
  density [5,5,5,10,5] in place of [5,5,10,5,5] and gathered zero
  instead of one. The [39 failures](flights/r430before6.txt) cover
  both directions and all four shapes. Retaining addition errors at
  midpoint and endpoint passed [39 on 6.4.1](flights/r429flight641.txt)
  and [39 on 6.6.0](flights/r429flight6.txt).

## Physical verification on the RTX PRO 4000 Blackwell

| Check | CUDA.jl 6.4.1 | CUDA.jl 6.6.0 |
| --- | ---: | ---: |
| First stencil, four Cartesian suites | [8,482](r404test641.txt) | [8,482](r404test6.txt) |
| Scoped stencil, coordinate and implicit suites | [3,149](r424cases641.txt) | [3,149](r424cases6.txt) |
| Both fixes, weights and historical files | [60](flights/r429knots641.txt) | [56](flights/r429knots6.txt) |
| Both fixes, simultaneous D2 and D3 displacements | [260](flights/r429tensor641.txt) | [260](flights/r429tensor6.txt) |
| Both fixes, histories, shapes, coupled motion and transfers | [566](flights/r432study641.txt) | [566](flights/r432study6.txt) |

The [tensor test](tensor.jl) uses both signs of a 2⁻⁶⁰ displacement
on each axis. A stationary lattice exposed [ten range errors](r412tensor641-excerpt.txt).
For example the CIC corner moment scales as 2⁶⁰ × 2⁻⁵⁷ × 2⁻¹⁸³ =
2⁻¹⁸⁰. The test retains all ten category-5 refusals with exact rollback.
A co-moving lattice keeps the totals in range and permits all 16 cases
including raw and archive continuation.

An intermediate change altered the quotient in implicit spectral EM.
[Ten earlier files failed and two continuations changed](schemas/r424probe6.txt).
Schemas 1–4 keep the original rounded quotient and negative seam rule.
The [6.4.1](schemas/r429legacy641.txt) and [6.6.0](schemas/r429legacy6.txt)
readers each recovered 24 implicit files with 16 exact next steps.
An older hybrid file whose density actually lost a contribution can
still fail the density check.

Each final reader also recovered 48 ordinary hybrid and CAM-CL states
with 32 exact next steps after changing the destination count. An
independent oracle checked 65,132 spline samples. A dense spectral
reference for 16 D2 and D3 trajectories found maximum error
2.160 × 10⁻⁷ against a 2 × 10⁻⁵ limit. Fields and particles evolve.
Every trajectory includes negative-interval rollback. DeviceMemory
array counters observed only 4- and 24-byte downloads on measured
steps. Snapshot controls saw 2,040 and 2,744 bytes. These counters
exclude driver-internal copies. Earlier [CUPTI traces](r404cross641.txt)
on [both builds](r404cross6.txt) saw 54 × 24 and 27 × 4 bytes downloaded,
one 8-byte upload and three device copies of 256 bytes per D1 step.

Seven synchronized D1 step samples gave medians 8.635 → 7.802 ms
and 9.189 → 7.235 ms respectively. Device allocation stayed at 108
and 216 bytes. Host allocation changed from 276,295 to 276,615 and
157,783 to 158,535 bytes. These shared-host runs establish no scaling
or throughput guarantee. See also the [continuum study](orders/README.md).

## Reproduction

Use Julia 1.13.5 with CUDA.jl 6.4.1 and 6.6.0 in separate environments
pointing at each checkout, outside MPI. Run by absolute script path from
the package root with startup disabled, a single Julia and BLAS thread,
-O1, bounds checks and a 1 GiB heap hint. Keep each output directory
separate except where a reader needs earlier files.

1. The control used `c56fec97` with the drift files of `db6fc584`.
   The CUDA sources match `b89dbc31`. Use [interior.jl](interior.jl)
   with an output directory on both versions. It loads
   [images.jl](images.jl) and [cost.jl](cost.jl). Repeat on the patched
   builds. The totals vary with the number of earlier files available.
   Run [continuation.jl](continuation.jl) after both initial writes.
2. For the intermediate stages the first stencil was built on
   `b89dbc31`. The scoped chart was built on `93102b53`. The final
   tests used `d0a589bf` with the accompanying hybrid changes and
   concurrent implicit constraint fixes. Run [fractional.jl](flights/fractional.jl)
   with `test` and run [tensor.jl](tensor.jl) without arguments.
3. Use [legacy.jl](schemas/legacy.jl) and [ordinary.jl](flights/ordinary.jl)
   with `write DIR` on the 6.6.0 control. Use `verify DIR` on both
   patched versions in [legacy.jl](schemas/legacy.jl) and
   [all.jl](flights/all.jl). The latter includes [shapes](flights/chart.jl),
   [trajectories](flights/trajectories.jl) and [copy counters](flights/transfers.jl).
