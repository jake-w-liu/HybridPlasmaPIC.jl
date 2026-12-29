# Two independent integrations must describe the same launch

A187 paired a geometric solve to σ = 0.02 with two independent
amplitude solves. Both amplitude solves reached their requested
end and balanced their launch to one. Ending the second at 0.006
instead of 0.02 changed the electron power assigned to the annulus
from 0.29974209 to 0.41049183. The [previous receiver](regression-before.txt)
accepted both pairs when no parent was supplied. Omitting the
conversion list also allowed [increasing tube power and early
absorption](power.txt).

The [fixed receiver](regression-formatted.txt) kept the matching
pair and rejected the shorter history for both receivers. It
requires the same initial position and wavevector when supplied,
uses the integrator's interval floor and checks attenuation on
each segment between repeated times. Two separate integrations
that both stop at the plasma boundary can still locate the
crossing at slightly different times. Repeated times alone do
not encode a full conversion tree. Where a tree is supplied,
all existing parent, child and split checks still apply.

[The driver](pair.jl) includes the sampling-grid and absorption
tests from the checkout. Twelve refusals were missing before the
fix and 279 assertions passed after it. The previous run used
the new tests against the earlier reader. [power.jl](power.jl)
shows the effects of omitting each optional field independently.

## Timing and conservation

[Two prescribed budgets](dual.jl) use the same triangular envelope,
different energy caps, a half step between full steps and a
240-marker annulus. Integrated gains, outside power, pressure,
kinetic and momentum increments, a zero-budget control, failure
and restart were checked in both precisions. The [writer](dual-write.txt)
passed 256 checks and a [new reader](dual-read.txt) passed 304.
The initial pressure errors were 1.55 × 10⁻⁴ in Float32 and
1.48 × 10⁻⁸ in Float64. A [separate rerun](science.txt) passed
1,620 SI, receiver, refinement and noise assertions.
[Whole-package JET](jet351.txt) on the combined source with A186
gave no package reports and 86 external reports.

From the checkout root run these files with Julia 1.13.5,
the test environment, `--startup-file=no --threads=1,0 -O1`,
a 1,750 MB heap hint and one BLAS thread. Define `RAYCON_STUDY`
as a fresh scratch directory and run `dual.jl write` then
`dual.jl read` in separate processes with that directory.
The other numerical study uses [science.jl](../branches/science.jl).
These results cover serial receiver behavior only.

On the integrated CPU source at `b9aacc41`, [8,598 package
assertions](jet351test.txt), [the paired solves](r353pair.txt)
and a second [writer](r353dual.txt) and [reader](r353read.txt)
passed. These runs predate the partial power history review.
