# Exact receiver observations

A diagnostic rebuilds the current endpoint and checks it against
the stored receipt before reporting any field. For the detached
observation, sum the stored Cartesian field squares and densities
on each toroidal ring before multiplying by its common volume.
Accumulate the magnetic flux products with the radial weights
before applying the angular spacings. The wall traces use the
exact sections and turns already built for the endpoint.

For each marker in a circular section the axial moment uses
`R₀ + r cos θ` before rounding the major radius. Accumulate the
expanded binary products with reusable integers. Shaped grids
keep their represented major radius and exact unit direction.
Ions with material contact use the Cartesian position recorded
in their wall phase. The linear momentum uses the common exact
species reduction.

## Diagnostic alone

On Julia 1.13.5 use [snapshot.jl](snapshot.jl) with the same
[affinity and thread settings](../affinity/plan.md) as the history
study. Run `write D` with `9a964c1d`, then `read D` in a separate
process with the current changes on `b47ecc9e`. The directory D
must be new. Use the same driver in both processes. At each size,
advance four steps, save or compare the complete result and then
measure five diagnostic calls, collecting garbage before each.
[The control](r392a.txt) passed 36 checks and
[the candidate](r392b.txt) passed 40, including equality of every
field with the control.

| Radial cells | Receiver | Median before (ms) | Median after (ms) | Allocation reduction |
| ---: | --- | ---: | ---: | ---: |
| 8 | electron | 151.1 | 110.3 | 41.68% |
| 8 | ion | 230.7 | 89.7 | 69.80% |
| 16 | electron | 787.5 | 524.4 | 42.44% |
| 16 | ion | 1,305.9 | 436.4 | 70.20% |

Regenerate the [table](snapshot.txt) with `python -B snapshot.py`.
These shared-machine timings exclude the checkpoint and continuation.
The [full comparison plan](plan.md) retains the 1.5 thresholds and
the two writer targets, including GC.

The [annulus tests](r392annulus.txt) passed 5,506 assertions on
`test/runtests.jl models/toroidal_annulus meshes/toroidal_annulus raycon/annulus`.
The new exact references cover both precisions, circular and
shaped sections, zero weights and products that exceed or fall
below floating-point range. [JET](r392bjet.txt) reported no
package errors.
