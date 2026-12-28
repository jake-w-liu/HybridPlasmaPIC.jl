# Polarization phase and determinant checks

On the equator the vertical dispersion derivative can vanish exactly.
At 1 MHz the old perturbation scaling overflowed before multiplying by
a zero matrix. The [verification run](pc173verify.txt) reproduced two
NaNs on the earlier formulas. Both zero directions now return zero while
the full second vertical derivative remains finite and nonzero.

Circular polarization has two equal physical amplitudes. Using the first
maximum after a unitary basis change can select a different component
by one rounding unit. Choosing the first component within 32 spacings of
the peak fixed the quarter-turn shift. Over 500 complex unitary rotations,
the largest Euclidean error in the physical polarization was 1.11 × 10⁻¹⁵.

The [perpendicular dispersion check](pc173recheck.txt) uses 256-bit
circular dielectric terms to check the transmitted point. At 62 MHz
the transmitted powers were 0.238241 for the two-component tensor and
0.218759 for three. The varying longitudinal factor enters the full
determinant. The calculation also exposed a convergence problem. At
relative tolerance 10⁻⁶, the first minimum occurs at sample 13 inside
the 15-sample exclusion window. At 10⁻⁸ and 10⁻¹⁰ the earlier minimum
can trigger conversion. The sign of the incoming radial wave number
changes and a transmitted amplitude stops at a caustic. This remains
open even though the root residual and the power split pass.

## Reproduction

Use Julia 1.13.5 and the test environment with one BLAS thread and
`--startup-file=no --threads=1,0 -O1 --heap-size-hint=1G --check-bounds=yes`.
Copy these drivers to a writable directory with
`dad36687:src/raycon/raycon_conversion.jl` as before.jl. From the package
root run [verify.jl](verify.jl) and [recheck.jl](recheck.jl).
This combined run also included the successive-release and feedback
replay changes. It passed 182 ion RF, 675 Raycon, 334 feedback and
seven historical split tests. The latter restore both raw and archive
states, then compare their next step with uninterrupted continuation.
The [representation drivers](../../representation/) with
`finalcheck.jl raycon/raycon` passed [675 package, 559 independent and
29 Case 33 checks](pc173case.txt).
