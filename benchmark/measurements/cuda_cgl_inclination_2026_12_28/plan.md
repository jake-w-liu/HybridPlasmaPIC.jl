# CGL pressure at finite inclination

On a four-node periodic mode with density (1,2,1,1) choose a
constant solenoidal guide (1, 2⁻ᵉᐟ², r 2⁻ᵉᐟ²) in cyclic order and
invariants (2ᵉ,1). Use r = 0 and −2 in all active directions,
D1–3, e = 60 and also 124 for Float32 and 1020 for Float64. This
places the contribution of each pressure to the diagonal force at
order one while keeping the principal pressures many orders apart.
For the field along the dominant axis compare to an independent
2048-bit evaluation of the continuum tensor followed by the exact
four-cell Fourier derivative. Require 16 grid epsilons relative, no
absolute tolerance. Test the diagnosis of complete loss separately
on the previous version. Preserve all earlier thresholds and results.

## Continuation in a new process

The original two writers both refuse the first Float32 step for
the e = 60 inclined case with h = 2⁻⁶² at the Ohm field check.
Keep the failure and the entire 48-case field study. Independently
test continuity on an admitted plasma. Use e = 16 and h = 2⁻¹⁸
for a finite inclination, with the original e = 60 axial case.
Add both orderings of the positive heat conductivities. For each
writer save 12 advanced states. Read each in a new process on the
other CUDA version into a different particle count. Require exact
equality of saved values before stepping, including after a zero
step, a rejected interval and a second save. The raw and archive
readers must produce identical upgraded states after a positive step.
