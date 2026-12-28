# Ray launch and power deposition

A sign change in the eigenvalue nearest zero can occur without a
dispersion root. For the C-Mod launch at s = 0.4, θ = 2, initial
radial wave number −31.5 and vertical wave number zero, the
[earlier result](launches.txt) lies between eigenvalues near ±426.
Nevertheless, the integrated wave and deposits sum to unity within
1.3 × 10⁻¹⁵. Power balance alone therefore missed the error.

Run [trajectory.jl](trajectory.jl) with Julia 1.13.5, one Julia and
BLAS thread and `-O1 --check-bounds=yes`. The program evaluates the
original and corrected launch maps for 11 surfaces, eight angles, nine
wave numbers and two tensor sizes. It then integrates both models
with fixed launch inputs and zero allowed conversions. The old
launch search is retained only for replaying complete historical
feedback records. The [repeat on the corrected code](ray110sweep.txt)
used `a4a4c8cb` plus the source changes in this audit.

| Tensor | Trials | Previously rejected | Unchanged valid launches | Corrected | Now refused |
| --- | ---: | ---: | ---: | ---: | ---: |
| 2 × 2 | 792 | 411 | 342 | 13 | 26 |
| 3 × 3 | 792 | 405 | 348 | 13 | 26 |

The largest absolute dispersion eigenvalue on the recovered launches
was 2.73 × 10⁻¹². The 52 refusals lack a root bracket on the requested
inward interval. This leaves other possible branches undetermined.
At σ = 0.002 and relative tolerance 10⁻⁶, the fraction absorbed
by electrons changed from 0.6958308364 to 0.0077544651 for 2 × 2
and from 0.6958516834 to 0.0077553699 for 3 × 3. Relative to the
same integrator with tolerance 10⁻¹², the absolute dose differences
at tolerances 10⁻⁴ through 10⁻¹⁰ fell from 1.77 × 10⁻⁸ to about
8.9 × 10⁻¹⁴. This tests integration sensitivity. Coupled convergence
still requires its own studies.

The [geometry probe](geometry.txt) also exposed a reflected root
with negative major radius and a passive neutral row giving a
nonfinite response. The [Raycon suite](../../../test/raycon/raycon.jl)
checks the positive analytical midplane radius, neutral invariance,
the dispersion tensor at higher precision and a stop band. The
[feedback tests](../../../test/raycon/annulus_feedback.jl) bind
each historical dose and power partition to one complete replay.
These ran in the [5,903-check source test](../radiation_history_2026_12_28/power110tests.txt).
