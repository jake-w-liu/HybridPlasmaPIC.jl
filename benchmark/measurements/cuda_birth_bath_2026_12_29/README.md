# Finite pairs before the velocity bath

The [design](plan.md) compares the two endpoint orders on one
NVIDIA RTX PRO 4000 Blackwell. The control is `b9aacc41`. The
candidate adds the immediate order to `0572a5b8`. Julia 1.13.5 used
one application and one BLAS thread on Windows, startup disabled,
bounds checks, optimization level one and a 1 GiB heap hint. Run
each driver from the root under a CUDA test project outside MPI.
Host scalar indexing is disabled.

## Physics and failure checks

The [package tests](../../../test/device/cuda_cartesian_bath_growth.jl)
passed 2,308 assertions on [6.4.1](r356new641.txt) and
[6.6.0](r356new6.txt). Checks include the charged split against
the field-only and individual source stages, exact rational
changes between stored particle states and preservation of live
state on a late failure. Corrupted last velocities, first
velocities, clocks, receipts and incompatible schemas fail on
load. Replacing either file format with a damaged witness fails
and leaves the earlier file readable.

[exposure.jl](exposure.jl) repeats the delayed controls and adds
the immediate cohorts, an independent counter and normal sequence,
and a continuum drag limit. [6.4.1](r358science641.txt) and
[6.6.0](r358science6.txt) each passed 19,716 delayed and 22,860
additional assertions. At 8, 16, 32 and 64 steps the immediate
mean was below the analytic solution and the delayed mean above.
The adjacent orders were 0.969–0.993 and 1.007–1.030 respectively
on D1–3 Float32 and Float64. This is a test of splitting under
constant injection. No intra-interval birth trajectory is assumed.

## Restart

Use [cross.jl](cross.jl) with `write DIR` and `read DIR` in separate
processes. Use a new directory for each direction. The
[6.4.1 writer](r358write641.txt) and [6.6.0 reader](r358read6.txt),
then [6.6.0 writer](r358write6.txt) and [6.4.1 reader](r358read641.txt)
passed 384 writer and 1,248 reader checks in each direction.
Each order had 48 boundaries per writer. All 384 raw and archive
restores matched, including zero steps, changed destination counts
and an exact additional step after replacing only runtime provenance.

## Cost

Run [cost.jl](cost.jl) for the candidate and the
[earlier driver](../cuda_bath_birth_2026_12_28/cost.jl) at the
control revision. The sequential runs were [old 6.4.1](r359cost641.txt),
[new 6.4.1](r358cost641.txt), [new 6.6.0](r358cost6.txt) and
[old 6.6.0](r359cost6.txt). Run `python -B compare.py` to regenerate
the [two time screens](comparison.txt), pairing step numbers.
All growth steps downloaded 304 bytes. Fixed counts downloaded
256 bytes. Neither uploaded data. Growth copied only prefix
weights, IDs and tags between device buffers. At fixed size,
all 720 timed steps allocated zero device bytes. Median immediate
times ranged from 1.173 to 1.423 ms. None exceeded either 1.5
screen. The delayed cold Float32 control at 24,576 markers on
6.6.0 took 2.186 ms against 1.295 ms, ratios 1.688 and 1.610.
This timing flag remains in the results.

An independent audit later found that a damaged pre-bath velocity
in the latest delayed birth could be discarded by a positive step
even though saving rejected it. This revision's tests did not
cover that live transition.
The [follow-up](prefix/README.md) adds a device check for both
velocity copies and reports the new timing flags.
