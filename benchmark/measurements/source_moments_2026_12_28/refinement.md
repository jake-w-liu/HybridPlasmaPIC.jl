# Follow-up at the same plasma density

The original 256-seed fits with alternating intervals are too steep on
the coarsest pair for both field quantities. The independent reference
in check.txt predicts 2.148 and 2.241 on 1/4 to 1/8. For equal intervals
the predictions are 2.026 and 2.035. Use the same unit density, 1,024
markers per species and output times 1 to 4. Keep the earlier samples
and all six original decisions separate.

Use 4,096 new Xoshiro seeds per setting, in blocks starting at 850001,
854097, 858193 and 862289 in equal then alternating order, coarse
then fine. Check all five means at each output within the original
six standard errors plus 5 × 10⁻¹¹. Retain the original 1.7–2.3 band
for both field slopes, 0.65–1.35 for the anisotropy, and jackknife
standard error at most 0.1. Report each fit individually even when
the process succeeds. No change to the earlier decisions.

Use four Julia threads, one FFTW and one BLAS thread. Give each seed
a fresh integrator and RNG. Compare 32 independent histories at h = 1/8
from seeds 849001–849032 serially and on four threads after warmup.
Require bitwise agreement of every observable. Interleave three
measurements per mode, reporting time and allocations.

## Higher precision for both anisotropy fits

Both 4,096-seed anisotropy estimates exceed the standard error
ceiling. With 65,536 new seeds per setting the two standard errors
of 0.174 and 0.164 would scale to about 0.044 and 0.041 under square
root sampling. The independent discrete predictions are 1.316
and 1.294. Repeat all six tests at the same steps, times, density,
particle count and cutoffs with these four fixed contiguous blocks
of 65,536 seeds beginning at 1000001, 1065537, 1131073 and 1196609.
Measure every history and keep each earlier decision separate.
