# Available power after a split without a log history

On a traced 60 MHz ray the transmitted branch started with 0.555202
units of power. Removing its log history let two channels jointly
claim 0.694002. A second split could also spend the opening power
again after half had already been absorbed. In the [paired study](r444split.txt)
the earlier validator accepted all four inconsistent histories.
The changed validator refused all four. The test includes both
transmitted and converted continuations, with and without logs.

The bound uses only deposition *since* the last split. Earlier
deposition remains on the cumulative ledger. At an unlogged split
subtract the later dose before applying each fraction. Unknown
absolute scale stays unknown until a recorded power supplies a bound.
The [independent calculation](stress-tree.jl) includes underflow,
overflow and nearly complete absorption. It passed 6,568 checks.
The split controls passed 30 and all 11 historical policies passed
22 full-trace comparisons.

## Package and operation checks

The [package study](r442physics.txt) passed 75 public input checks,
387 pulse checks and 7,418 package assertions. Equal work alone
does not fix the impulse within a step. In particular a quarter-step
exhaustion gave the steady response instead of 1.75 times that
response. This is a time-resolution limitation of the single step.
[Earlier files](r442history.txt) passed 564 reader and 40 time checks.
The [neighboring suites](r442verify.txt) include 5,144 package assertions.
The [physical checks](r442science.txt) passed 1,620 assertions.

The [six paired medians](costs.txt) for 1,024 native tree checks
changed from 1.87 to 1.91 ms with 98,736 bytes on either version.
Partial and two-split inputs took 30.2% and 26.3% longer respectively.
The largest allocation ratio was 1.00174. These are shared-host samples.

## Reproduction

Start with `f9464d05` and a checkout with this change. Use Julia
1.13.5, one Julia and BLAS thread, startup disabled, bounds checking,
`-O1 --compiled-modules=existing`, FFTW and the candidate package.
Run [physics.jl](physics.jl) from the candidate root using an absolute
driver path. For [split-ab.jl](split-ab.jl) set `RAYCON_OLD` to the
absolute control root. The isolated comparison reads the original
and revised tree routines from source. The control used the same
Raycon tree at `2f34b620`. Save the output as r444split.txt and run
[reduce.py](reduce.py). The span, history and science checks use
the [earlier procedure](../../spans/README.md).
