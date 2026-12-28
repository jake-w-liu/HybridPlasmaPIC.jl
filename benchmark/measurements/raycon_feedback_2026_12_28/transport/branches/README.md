# Branch endpoints and remaining power

Matching amplitude to geometric span does not catch a branch cut
short in both arrays. In one C-Mod example the child retained only
its launch point and both statuses still declared completion.
The electron share fell from 0.28734871349039354 to 0.27229308067495345.
An alternative edit left the geometry intact and marked the child as
absorbed before it lost power. A finite increase of tube power within
a segment was also admitted.

On the source with the [first span check](../README.md), the
[standalone probe](probe.jl) had [36 missing refusals in 80 checks](probe-before.txt).
All completed geometric branches target the same span. The updated
reader compares their endpoints using the solver's terminal resolution.
Within each current segment it checks the monotonicity of supplied
tube power. An absorption stop must follow a sample and leave at most
machine epsilon of the initial segment power. A split establishes a
new initial power. Replay of a historical map still requires its exact
stored shares.

The [new run](repair-final.txt) passed 80 probe checks, 300 package
heating checks, 108 standalone launch checks and the 29 checks in
[Case 33](../../../../../validation/33_raycon_paper_validation/README.md).
The initial driver stopped after the 80 probe checks when a dependency
of the test support module was missing from the private checkout.
The full run used the repository tools as well. The paired code used
`281dabe9` with the span and receiver changes subsequently published
in `cb224f94` and `65c10ac5`, plus this repair on the second run.

## Numerical and history checks

Use Julia 1.13.5, one Julia and BLAS thread, startup disabled,
optimization level one and a 1 GB heap hint. Run the drivers from
the checkout root in a project with the test dependencies. For the
[history driver](lifecycle.jl), set `RAYCON_STUDY` to a new scratch
directory and pass `write` and then `read` in separate processes.
The published scripts use this location for output.

* [Before repair](suite.txt), 7,086 package assertions passed despite
  the missing refusals. The [independent checks](science.txt) passed
  1,620 assertions with [three wrong-method controls](science.jl).
* The [writer](lifecycle-write.txt) and [reader](lifecycle-read.txt)
  passed 88 and 12 checks for the separate 128-step histories. The
  [paired pulsed launch](pulses.jl) passed 202 writer and 280 reader
  checks across the Float32 resolved and Float64 midpoint cases.
  Both raw and archive records were continued in a new process.

The supplied-trace errors require edited inputs. They have not been
observed in the self-generated histories in this study.

The [independent repeat](verify.txt) passed 119 historical-policy
and resonance checks, 245 spatial checks and all 1,620 independent
assertions. [verify.jl](verify.jl) locates the end of the historical
tests by name so that added cases in the section also run.
