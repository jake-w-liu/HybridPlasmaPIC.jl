# Equatorial mode conversion

All runs used Julia 1.13.5 with one Julia and one OpenBLAS thread.
Run the drivers in a disposable directory from the package root with
`--startup-file=no --threads=1,0 -O1 --check-bounds=yes`. Use a test
project developed against the revision under study. Logs retain timings,
source labels and exit codes where captured. Absolute paths are removed.

## Symmetry and polarization

For a midplane launch at zero toroidal wave number the vertical position
and wave number can both stay identically zero. A relative Newton update
is undefined on these two coordinates. [The original probe](earlier.txt)
on dc3d9956 independently tested the update against the magnitude of each
coordinate by multiplication. It found six candidates that passed the
hyperbola and transmitted-root checks. The production saddle search
declared all six unconverged. [Repeating the search](sym160mid.txt)
with [midplane.jl](midplane.jl) on the modified source based on 91571a6a
found six converged saddles. The probe reuses the package derivatives
and conversion coefficients. It checks the stopping rule independently.
The longer amplitude traces at a span of 0.020 still report caustic
failures. They do not establish propagation beyond the focus.

[The angle scan](symcheck.jl) used zero and both signs of 10⁻¹², 10⁻⁹,
10⁻⁸ and 10⁻⁷ radians at 62, 63 and 64 MHz. Each trace has span 0.012.
The tables below compare the initial transmission amplitude to that
at zero angle, before the four extra Newton updates in the log.

| Dispersion | [Unchanged zeros accepted](rf157sym.txt) | [Also solve reduced Hermitian system](sym160sym.txt) |
| --- | ---: | ---: |
| 2 by 2, peak absolute difference | 9.72 × 10⁻¹⁵ | 9.72 × 10⁻¹⁵ |
| 3 by 3, peak absolute difference | 5.53 × 10⁻⁷ | 1.14 × 10⁻¹⁴ |

The 3 by 3 calculation used a short power iteration with a fixed start in
a variable two-dimensional basis. A sign or orientation change of a basis
vector can change its projection on the two eigenmodes. The regression
rotates the basis using three unitary matrices. At 62 MHz it also checks
the transmitted root, both powers and the symmetry limit for both models.

## Regression and restart

* [suite.jl](suite.jl) with `models/toroidal_annulus raycon/` passed
  [3,473 checks](sym160suite.txt).
* [physics.jl](physics.jl) passed [363 checks](sym160physics.txt)
  including 24 splits. Maximum absolute dispersion residual was
  5.25 × 10⁻¹². Maximum power discrepancy was 1.97 × 10⁻¹⁵.
* [The representation drivers](../representation/) with
  `finalcheck.jl raycon/raycon` passed [663 package checks, 559
  independent checks and all 29 Case 33 gates](sym160check.txt).
* [coupled.jl](coupled.jl) [wrote](rf157old.txt) Float32 resolved
  and Float64 midpoint histories on the earlier Raycon code at 0c1ac249.
  Run the same driver with `read` in a fresh process using the new
  solver. [All 292 checks](sym160restore.txt) passed for raw and archive
  continuation. These coupled histories disable conversion.
