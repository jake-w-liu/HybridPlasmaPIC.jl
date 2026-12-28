# Checking supplied Raycon branches and simultaneous receiving channels

Reproduce with Julia 1.13.5 on the serial CPU using FFTW 1.10.0,
MPI.jl 0.20.29 and SpectralOperators 0.1.10. Use one Julia, GC and
OpenBLAS thread, `--startup-file=no --threads=1,0 --gcthreads=1
--heap-size-hint=1G --check-bounds=yes -O1`. The source used by the
independent review was `f3350347` plus the trace validation change.

## A powered child matters

[trace_validation.jl](trace_validation.jl) uses a C-Mod 3 × 3 launch
at s = 0.4, θ = 0.001, initial radial wavenumber −31.5 per metre,
a span of 0.02 and at most one conversion per ray. With electrons at
1.1 keV and cold ions the transmitted ray deposited 0.00018979229911264648.
The measured electron share of a calibrated unit launch changed when
the supplied ray tree lost or duplicated that branch.

| History | [Before](trace-before.txt) | [After](trace-after.txt) |
| --- | ---: | ---: |
| Complete | 0.28734871349039354 | 0.28734871349039354 |
| Missing child and its amplitude | 0.27229308067495345 | refused |
| Child and amplitude supplied twice | 0.30179399760470393 | refused |

Matching the number of amplitude and geometric records was insufficient.
For a complete trace the common reader now checks each recorded split
against its incident point, transmitted point, parent and birth time.
It compares the launch samples on the two adaptive grids. After a
sample reaches zero tube power no further absorption can accrue.
Synthetic profiles without a conversion table retain their separate
contract.

The [initial regression](red-tests.txt) failed 21 refusals and passed
249 checks. The [first repair](green-tests.txt) passed 270. After
adding incident-point corruption to each receiver, the [final run](finalrun.txt)
passed 1,150 tests across the heating and standalone ray suites.
The separate [launch calculation](standalone.jl) passed 108 checks in
the same log. Both cold models exercised a converting launch, a
nonunit launch and an extinguished wave. The direct sum of remaining
tube power and cumulative deposition agreed with launch power at
the prescribed tolerance. Both mappings retained the exact receiver
and outside shares.

## Simultaneous channels

From two fresh processes run [both.jl](both.jl) with `write DIR` then
`read DIR`, using the same empty scratch directory for the first
command and its contents for the second. This script uses the
independent review calculation with the scratch path made explicit.
The [writer](both-write.txt) passed 172 checks and the [reader](both-read.txt)
244. In each precision the test isolates the ion kick by repeating
the same step with electron heating alone, checks the gain integral and
reservoir depletion, and measures charge, momentum, kinetic work and
the energy balance. The raw and archive restarts match the full state
after three further steps.

The first analytic comparison used continuous intersections and missed
21 equalities in Float32. A chord of width 3/8 has an exit fraction
of 1/3. With the specified 96-bit cut, the represented exit parameter
moves by 2⁻¹⁰⁰. The script calculates that shift independently with
MPFR, asserts the exact fraction and integrates on the represented
intervals. No tolerance is used for the ledger. The represented
ion kick differs from ideal work by −1.4251 × 10⁻¹³ in Float32 and
−1.6061 × 10⁻²² in Float64.

This checks the serial heating interface. It does not qualify arbitrary
mode conversion, other sources or distributed and device transport.
