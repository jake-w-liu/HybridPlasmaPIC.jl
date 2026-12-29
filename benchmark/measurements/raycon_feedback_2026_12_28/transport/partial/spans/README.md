# Linked Raycon histories without a conversion list

A C-Mod transmission starts at σ = 0.013969822258604884. Both the
incident and transmitted rays end at 0.02. Truncating the child to
its launch sample and marking it complete removes its absorption.
In a second case the incident ray loses its remaining power at 0.02.
Marking the child unpowered at launch discards power while the parent
is still active.

With the event list the original checks rejected both changes. Without
it the [earlier preparations](r399before.txt) accepted both. At
midpoint deposition the first edit reduced annulus power from
0.287349 to 0.272293 and the second from 0.005921 to 0.005497.
Resolved deposition showed the same loss. The 30 failed checks
span both deposition policies, electron heating, one or two ion
receivers and four choices of which geometric sample arrays to
retain for the truncation.

## Bounds

Each linked group has a separate latest possible span constraint.
A reverse pass propagates the latest known geometric sample up the
tree. A forward pass shares this lower bound on the end of the
span with each branch. The original 32-spacing allowance covers
the two geometric integrations. If geometric samples are absent,
a powered amplitude supplies a lower bound from its launch and
final time, allowing the amplitude integrator's 16-spacing step
floor. An early plasma exit or absorption need not reach the
geometric endpoint. Independent launches can have different spans.

For an unpowered branch the earliest possible birth follows from
the absorbed ancestor and intermediate launches. If the immediate
parent has a geometric history, its end also bounds the birth.
Two earlier synthetic inputs violated these conditions. We retained
both as negative cases and added valid controls at absorption, at
the end of the span and with missing geometry.

The [repeat](r399verify.txt) passed 92 linked-branch assertions,
77 earlier controls, 5,117 package assertions, 12 boundary checks,
seven amplitude cases and 16 cost checks. Three alternating
measurements of 2,048 validations each allocated exactly 950,272
bytes on two branches and 5,046,272 bytes on twelve branches for
both revisions. Ratios of median time were 1.261 and 1.012.
Median paired ratios were 1.261 and 1.007. These timed loops cover
preparation checks on supplied traces.

## Reproduction

Use Julia 1.13.5 with `--startup-file=no --threads=1,0 -O1
--check-bounds=yes`, one BLAS and FFTW thread and a project
pointing to the tested source. Run in the package root with
absolute paths to each script. Set `RAYCON_CONTROL` to the
source with the [ramp change](../ramp/README.md) before this
repair. The control used the code of `c56fec97` with the three
ramp and history changes. The coupled solver and preparation
files match `f5a31ee4`. The candidate added the linked span
checks to that revision.

1. Run [lineage.jl](lineage.jl) on the control. Expect 62 passes
   and 30 failures. Run [verify.jl](verify.jl) on the candidate.
   This also runs [sibling.jl](sibling.jl) and [cost.jl](cost.jl).
2. Generate the earlier and corrected histories following the
   [ramp instructions](../ramp/README.md#reproduction). Keep the
   corresponding `RAYCON_PRIOR` and `RAYCON_STUDY` directories.
   Run [histories.jl](histories.jl) on the candidate. The [fresh
   process](r399history.txt) passed 276 current and 288 earlier
   history checks including damaged restores and exact continuation.
   The six fully coupled observables passed all 40 original time
   checks again.
