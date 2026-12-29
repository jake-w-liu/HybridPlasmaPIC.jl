# Elastic scattering at a shared velocity

Let g be the incident relative velocity and r its magnitude. With
outgoing unit vector u and masses m and M, the particle gains
M (r u − g)/(m + M). A component with zero gain must keep its
original value. Summing the two rounded contributions to the centre
of mass could change a shared component of 7/8 by one spacing. A
subsequent cold interaction with that velocity then had nonzero rate.
A target one spacing away could instead appear to be at rest.

The sampler now uses the existing joint rounding when any relative
change is small on the incident speed scale or when a provisional
output is nonfinite. It uses the same random draws. Tests cover
binary32 and binary64. They do not prove correct rounding at every angle.

## Independent checks

* [Before the change](r479probe.txt), 138 of 630 shared components
  changed. Twelve coupled trials had four missed births and four
  spurious births. The [new run](r475verify.txt) matched all direct
  and coupled controls. [The probe](probe.jl) checks the outgoing
  value and the number of births.
* The [neighboring angles](neighbors.jl) compare independently rounded
  results with the actual angular draws. The [prior run](r479neighbors.txt)
  failed its first precision. The new run agreed on 4,320 comparisons.
* At the top of the finite range, the [old sampler](r479range.txt)
  rejected 60 of 144 finite results. The [extreme velocity test](range.jl)
  now retains all 144 and rejects all 144 unrepresentable results.
* [Persistence](files.jl) passed 256 checks including exact continuation
  in both formats, exhausted-ID rollback and unchanged RNG state on
  rejection. [The registered selection](r475tests.txt) passed 7,171.
  [The charged threshold and paired current tests](r475science.txt)
  passed 18 and 170. [Case 49](r475full.txt) passed all
  [64 recorded metrics](case49.csv).

## Cost and reproduction

[Thirteen alternating pairs](cost.jl) of 8,192 markers per workload
used identical streams and preallocated scratch. Every changed value
was compared with an independent higher precision evaluation. The
eight revised median times ranged from 1.000 to 1.064 times the prior
ones. Ordinary, streaming and aligned workloads allocated zero bytes.
Tiny Float32 velocities used a median 19,208 bytes in both revisions.
The corresponding Float64 runs allocated zero. These local sampling
costs do not cover the full coupled solver.

Use Julia 1.13.5, one compute and BLAS thread, `--startup-file=no
--threads=1,0 --compiled-modules=existing -O1 --check-bounds=yes`
and the package test dependencies. Start in the package root and set
`REACTION_PRIOR` to a checkout with the collision code of `0ff28325`.
Run [run.jl](run.jl) by absolute path. The earlier failing probes use
the three scripts separately in that older tree. The integrated run
uses the reaction sources of `ff94f238` with this change.

Run [science.jl](../../../science.jl) and [full49.jl](../../../full49.jl)
with a fresh output directory for the latter. [physical.jl](physical.jl)
selects just the elastic rows. The registered selection uses
`test/runtests.jl particles/collisions particles/ionization_bounds
integrators/ionizing_ integrators/collisional_electrostatic models/paired_empic`.
Logs normalize the local paths.
