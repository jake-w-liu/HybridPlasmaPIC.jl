# Absorbed power belongs to the chord where it was lost

A ray that loses power on an early chord can report less absorption
than that loss. A cumulative bound alone then allows a later chord to
deposit the unused amount at a different location. In the constructed
[spatial test](check.jl) the first loss is inside the annulus and the
last chord is outside. Relocating the loss changes the actual heat map.

The revised reader checks both the cumulative increase since the split
and the increase across each chord. A segment with no representable
launch power cannot make a positive deposit. For high powers it scales
each channel before summation. An independent profile without a
conversion list retains its previous calibration.

## Rounding and independent checks

For a fully logged native trace, the amplitude solver computes an
increment by subtracting the previous dose from the cumulative lost
power. After strong damping the difference of two near-unit totals can
have a large relative error. When the dominant species changes, the
error can appear in a previously empty channel. A first attempt to
bound each increment by just its local loss [failed 20 of 144 native
cases](pairfixed.txt). The new check permits that subtraction error
only within the segment's rounding bound and only when the preceding
dose accounts for the earlier loss. Inherited doses do not count
toward that earlier loss.

* The [old reader](r557before.txt) accepted all 18 impossible heat maps.
  The [new reader](r557after.txt) rejected all 18 and accepted all 12
  valid maps. The six receiver and deposition combinations cover
  electrons, one ion and a shared launch under midpoint and resolved
  deposition.
* All [144 native switches](book.jl) passed. The [independent study](local.jl)
  compared 4,674 finite cases with 320-bit exponential differences.
  It checked deposits of 15/16 and 17/16 of the local loss whenever
  the cumulative test alone allowed them. The 96 native traces used
  two dispersion models, 192 rays and 6,053 chords.
* Julia 1.13.6 passed [5,311 registered assertions](r557tests.txt).
  [Julia 1.13.5](next.txt) passed the same selection plus a narrower
  3,438-case loss study, the native tests and the previous power checks.
  Both trees include the [persistent tracer correction](../../../../../radiation_receiver_2026_12_29/tracers/README.md).

## Coupling and resources

The [independent RF run](rf-write.txt) passed 366 physical and state
checks and 40 temporal checks. The six measured orders were 0.92125
through 0.94898 for 2, 4, 8 and 16 steps. A [fresh reader](rf-read.txt)
passed 276 checks on both raw files and archives in the Float64
resolved and Float32 midpoint cases, including variable continuation.

The [timing pairs](perf.jl) alternate the original and revised
validators in one process. After a warm pair the ten measured pairs
used 4,096 calls each. The ratio of medians was 1.132 for complete
logs, 1.022 for partial logs and 1.139 without logs. Allocated bytes
were unchanged within each pair. Both statistics remained below 1.5.
See the [reduction](summary.txt) and [script](verify.py).

The [radiation control](rr-measure.txt) gave temporal orders 0.944–0.973
for carried velocity and 2.001–2.003 for the full-time solver. All six
receiver histories and both 512-step beams [continued exactly](rr-replay.txt).
From 16 to 512 steps the sealed history stayed at 992 bytes. The cooled
history grew from 4,616 to 127,632 bytes and its first momentum
denominator grew from 4,044 to 127,057 bits. Bounded long-run storage
for this case remains open.

## Reproduction

Use one Julia, BLAS and FFTW thread in a test environment developed
against the respective checkout. Point the driver to the absolute path
of [witness.jl](witness.jl). Run from the package root on Julia 1.13.6.
Use the Raycon sources at `af11883b` for `before` and this change for
`after`. Unrelated files can differ between the isolated trees.

```text
julia --startup-file=no --threads=1,0 --compiled-modules=existing --project=PROJECT -O1 --check-bounds=yes --heap-size-hint=1650M DRIVER MODE
julia --startup-file=no --threads=1,0 --compiled-modules=existing --project=PROJECT -O1 --check-bounds=yes --heap-size-hint=1650M test/runtests.jl raycon/annulus_heating models/radiating_empic fields/antenna models/antenna_hybrid particles/radiation_reaction
python -B verify.py
```

The Julia 1.13.5 review used `4bb37888` with the two fixes.
For the narrower matrix remove launch levels −680 and 709.78 and
the three-channel case from the expanded independent loss sweep.
Set `RAYCON_OLD` to the original checkout for the timing driver.
Run the [two-receiver study](../../dual.jl) in separate write and
read processes with the same `RAYCON_STUDY` directory. The
[radiation driver](../../../../../../radiation_receiver.jl) uses
`measure` then `replay` with the same directory and policies
`fixed dividing persistent carried waiting full`. Call
`RadiationReceiverCampaign.refinement()` after measurement.
Run the [history driver](../../../../../radiation_history_2026_12_28/paired.jl)
with `before` then `candidate` and a fresh second directory.
These two labels denote producer and reader on the same corrected tree.

## Subnormal launches

The [weak launch control](weak.jl) covers log powers from −745 to
−708.5, one to 64 species, three inherited balances and five log
decrements. It computes the fraction with 320-bit arithmetic, scales
by the represented launch power and rounds the increment before
adding the inherited dose. It checks both the logged loss and the
limit propagated into an unlogged segment. Multiples of the entire
launch assigned to a single channel must fail. A separate control
changes the absorbing species on consecutive weak chords.

With the same Julia flags and one BLAS thread, run `weak.jl` from
this directory with the package environment active. The
[Julia 1.13.5 run](weak.txt) passed 2,700 dose tests and 225
species switches. The tests constrain the absolute rounding error
at the smallest representable powers. Relative errors can remain
large when a whole launch occupies only a few Float64 quanta.

[An independent repeat](r599weak.txt) also passed all 2,925 tests.
The [joint CPU regression](../../../../../implicit_clouds_2026_12_29/axial/r592tests.txt)
includes the annulus map checks for an altered conversion point, a
transmitted component that did not pass its saddle and a 32-unit dose
from a launch worth one unit. Legacy transmission replay retains its
original branch convention. The tests constrain the conversion
geometry and available power. They do not establish experimental
absorption accuracy.

## Type of the launch power

[CI on 83b4ca5d](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/52522709120/job/162496690962)
exposed two JET reports in the subnormal power branch when the
conversion tree is called with abstract vectors. The launch and
initial log are both computed in Float64. Passing that type
through the helper kept the analysis of `ldexp` on the matching
representation. The [two original reports](r602previous.txt) and
[zero reports after the change](r602candidate.txt) were measured
using JET 0.13.7 with Julia 1.13.6. Both used the same call as
the registered conversion test in `test/quality/jet.jl`.
