# Species pressures and overlapping surface rows

An opening can meet the difference bound on the total ion pressure
while the individual species require opposing changes. For each
positive change the minimum thermal integral is the rise divided
by the largest positive weight difference per volume. For a
negative change use the corresponding negative bound. The two
demands draw from one kinetic energy budget. They must be added.

A transfer of 1/40 of the first population's pressure to the
second kept every individual change below its bound, yet the
two changes required at least 120.34% of the available budget.
A second transfer required more than 24 times that budget.

A separate edit halved the first of two small electron pressures.
The ratio became 2 while the largest nodal ratio of quadrature
weights was 1.092301. For nonnegative fields a pointwise bound on
the weights also bounds their averages. Restore compares both
directions, including the outer endpoints of the rounding intervals.
A node missing from one row contributes no lower bound in that
direction. The tests cover adjacent rows, without claiming a
general reconstruction of the original field.

[Both readers accepted the six bad records before the change](r706before.txt).
[The revised readers rejected them](r706after.txt), preserving the
samples, ion moments, pressure and time. The four valid restores
succeeded with either version. [The earlier difference controls](r706contrast.txt)
still rejected 30 cases and matched 12 continuations.
[Registered and sparse tests](r706tests.txt) passed 4,695 and
324 assertions. [Six paired validation cases and 62 schedule checks](r706validator.txt)
passed. Validation time ratios versus the prior individual bounds
were 1.004–1.110. Allocation ratios were 1.003–1.020.
[The 25-sample joint restore](r706cost.txt) took a median 84.4219 ms
and allocated 58,564,123 bytes. The [earlier timing record](../README.md)
contains the original screen miss and the other repeat measurements.

## Reproduction

Use Julia 1.13.6 with one Julia, FFTW and BLAS thread, bounds checks,
`-O1` and the project resolving the corresponding checkout. Both
runs are single-process CPU checks. The starting reader used
`790c6030` with the contrast correction. The revised reader used
`da3a4612` with the ratio and thermal corrections.

Create the [contrast data](../contrast.jl) on the starting reader.
Run [probe.jl](probe.jl) on each checkout with the absolute path
of the resulting `post` directory. For the other Julia checks use
the commands in the [contrast study](../README.md). Run
`python -B controls.py` in this folder to compare the independently
derived quadratures and [640 manufactured cases](controls.txt),
including subnormals, unequal supports and reversed rows.
