# One small elastic velocity component can decide a birth

A moving ionization target can share the other two velocity components
of the outgoing primary. Comparing the speed in the laboratory frame
then misses the cancellation that matters in the target frame.

For a relative velocity along +z, neutral mass one, incident speed V
above target velocity u and projectile mass m = −cos(χ), the scattered
z component is exactly

```text
(m V + u + (V − u) cos(χ)) / (m + 1) = u.
```

With V = 2^(precision+5) and u = 1, the [old result](ax148old.txt)
missed u in all 3,638 eligible Float32 and Float64 trials. In a
separate [oblique sweep](oblique.jl) 887 of 3,072 residuals vanished.
All 3,072 small components differed from the wide reference.

| Coupled moving targets | Before, missed | Before, extra | After, wrong |
| --- | ---: | ---: | ---: |
| 12 axial trials | 5 | 6 | 0 |
| 18 oblique trials | 2 | 7 | 0 |

The [corrected results](ax148new.txt) include 2,356 checks. When a
single component is within 64 machine epsilons times the scattering
radius of zero, the solver now rounds the centre and radial terms
together. Both scalar sweeps agreed with the wide reference. The
[package tests](ax148suite.txt) passed 6,244 assertions. The [Case 49
repeat](ax148case.txt) passed all 64 comparisons.

With supplied workspace, 65,536 ordinary warm particles and 35 samples,
the first correction changed the Float32 velocity hash and increased
allocation from zero to 82,008 bytes. The median changed from 2.760 to
3.118 ms. The Float64 hash was unchanged, allocation stayed at zero
and the median changed from 3.298 to 3.375 ms. The next random word
matched in both precisions.

## Reproduction

Copy the Julia files in this directory and [the Case 49
driver](../relative/case49_check.jl) into one fresh directory. Run
Julia 1.13.5 with `--startup-file=no --threads=1,0 -O1
--heap-size-hint=1G --check-bounds=yes` from the root of each checkout
with a matching test environment, one BLAS thread and one FFTW thread.
Set HPIC_TEST_PROCESSES to 1.

1. Run combined.jl with AUDIT_EXPECT_FIXED set to 0 using the elastic
   code at 9a3f622f. This writes both forms of four earlier histories.
   The baseline records incorrect answers as data.
2. Run combined.jl with AUDIT_EXPECT_FIXED set to 1 with the correction
   over dc3d9956. This checks the earlier records, a zero step and the
   next positive interval, the new collision decisions, the two
   component sweeps and the rollback cases.
3. Run suite.jl and case49_check.jl as separate processes.
