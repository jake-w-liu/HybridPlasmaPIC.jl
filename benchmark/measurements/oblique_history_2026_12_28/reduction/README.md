# Scalar means in Cases 42 and 46

An [exact comparison of the historical enthalpy jobs](../../oblique_pressure_2026_12_28/README.md#full-enthalpy-mesh-comparison)
failed on the field behind the front. The two reported values differ
by one unit in the last place. The published profiles do not retain
every sample used for this mean, so they cannot establish the cause.

On the same processor, compiling the old sum for two CPU targets
changed 80 of 162 downstream means on identical input. These are
the [length experiment](../README.md#longitudinal-box-control)
profiles at 0.25 intervals from 20 through 40, seed 1. At step
2,025 in the shorter box the 38-node mean was 2.7986944825293283
with [generic](red124generic.txt) and 2.798694482529328 with
[native](red124native.txt) and [haswell](red124haswell.txt).
The latter two agree with the exact mean rounded to Float64.

The corrected scalar reduction adds the represented values as
fractions before division. It applies to the downstream averages
over nodes and times, the two plateau means for profile scales
and the mean squared profile difference. The solver, alignment,
sample weights and limits are unchanged. An [independent calculation](verify.py)
using Python fractions [matched all 162 results](verified.txt)
on every target. Reversing sample order also preserved each result.

On the four archived jobs, all 36 profile decisions are unchanged.
The largest error change is 2.78 × 10⁻¹⁷. The [110 checks](red124scores.txt)
include the two published downstream means. The [106 validation checks](red124test.txt)
include the reduced simulations. The earlier exact identity failure
is retained. Repeating the original two jobs would test the new
reduction on their full histories.

Use Julia 1.13.5 and one BLAS and Julia thread. Run from the
repository root with the script paths below relative to this folder.
For [probe.jl](probe.jl) use `--startup-file=no -O3 --cpu-target=TARGET`
with each of the three targets supported on the test machine. Pass
the original `run-80-1.tsv` and `run-160-1.tsv` in that order.
Run `python verify.py DIR` with their directory to check the archived
logs. For [rescore.jl](rescore.jl) pass the Case 42 HDF5 cache path.
Use `--startup-file=no -O1 --check-bounds=yes --project=validation`
for this script and for `validation/test/preisser_shock.jl`. The
tested changes were isolated over `3ae52034`.
