# A completed amplitude must account for the whole geometric ray

A supplied C-Mod trace with the transmitted branch truncated to its
launch changed the calibrated in-mesh electron fraction from
0.28734871349039354 to 0.27229308067495345. With no split, retaining
only three samples changed 0.29974209295624055 to 1. The standalone
solver produced the original valid histories. These failures required
editing the supplied amplitudes.

The three heating readers now check that completed amplitude transport
covers the geometric span to the integrator's endpoint resolution.
At each conversion the parent must resume at the converted point with
the preceding cumulative dose. When log powers are supplied, the
parent's new value and the child's first value must follow from the
same incident power and conversion coefficients. Removing both a
conversion and its child still leaves an unexplained restart. A child
cannot be unpowered on grounds of a later parent extinction. The old
terminal split rule is confined to replay of its historical interval.

## Reproduction

Use Julia 1.13.5, one Julia and BLAS thread, startup disabled, a 1 GB
heap hint and optimization level one. Run [attempt.jl](attempt.jl)
on `c12fad74` and after the repair. Compare [the original values](first.txt)
and [the six refusals](formatted.txt). The latter run also verifies
formatting after a line wrap. The edited cases are now permanent tests.

| Check | Result |
| --- | --- |
| [Original source with new tests](red.txt) | 273 passes and 15 missing refusals |
| [Raycon, electron and ion heating](green.txt) | 1,856 passes |
| [Standalone launch accounting](../conversion/standalone.jl) | 108 passes in the same run |
| [Three-population writer](subset-original.txt) | 109 passes |
| [Two fresh continuations](subset-fixed.txt) | 154 passes |

Run [subset.jl](subset.jl) with `write DIR` on the original revision
and `read DIR` on the repaired revision in separate processes. The
published copy accepts the scratch directory as its second argument.
The launch selects two ion populations with a third left unheated.
The electron channel comes third in the ray calculation. Unequal
steps exercise depletion, rollback, field refresh and both file formats.
Wall exchange is zero in this example. The ordinary tests exercise
nonzero contact separately. No new experimental calibration follows
from these checks.
