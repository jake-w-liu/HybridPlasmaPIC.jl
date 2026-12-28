# Transmission at a pole and normalized species masses

The preceding [transmission check](../transmission/README.md) required
a root on the far side of the saddle. A change of sign on that side
can also bracket a cyclotron pole. The [two-model scan](varied.txt)
at the preceding solver found 700 splits in 16,000 proposals. Four
2×2 and two 3×3 transmissions had large eigenvalue residuals. One
undamped child received [84.9% of launch power](pole.txt).

The [independent check](pole.jl) evaluates the field and all cold
susceptibilities in 256-bit arithmetic with the first transverse
basis vector along the perpendicular wave vector. The reciprocal
Frobenius norm of the inverse bounds the smallest singular value
from below. These six failures are separated from zero independently
of the production eigensolver.

Check the actual endpoint against the existing Case 33 bound
|U| ≤ 10⁻⁸. The [repeat](pole132zreview.txt) kept 367 and 327
transmissions. The maximum |U| was 2.415 × 10⁻¹⁰ or less. One
2×2 segment crosses a pole on the way to a finite root. Testing
the two endpoints for a change of detuning alone would discard it.
The six long undamped traces that lost their invalid splits still
report a caustic failure and cannot supply an RF source. The
checkpoint reader keeps the preceding saddle-only rule separate
from the earlier unrestricted search, each scoped to one exact map.

The normalized constructor also used the wrong mass when explicit
SI constants and a different reference ion were supplied. It now
converts the mass from units.mi into the reference used by the SI
solver. With deuterium as the reference ion the previous code
doubled the cyclotron frequencies. [Twelve checks](pole132masscheck.txt)
cover three reference masses.

## Reproduction

Use Julia 1.13.5, one Julia and BLAS thread, -O1, bounds checks,
startup disabled and a project resolving HybridPlasmaPIC at the
working directory. Run [masscheck.jl](masscheck.jl) and
[zreview.jl](zreview.jl) in separate processes from the checkout
root. The repeat used the six relevant files from this change
over 368f388f. In addition to the scan and 30 pole assertions,
the repeat passed six wrong-method controls, all 29 Case 33
metrics and 1,314 checks across four Raycon and receiver files.
A preliminary private run lacked a test helper. Restoring that
file from the same archive allowed [the earlier test selection](checked.txt)
to run completely.

## Resource comparison for the preceding transmission change

Separate workstations or additional ranks were not used. These
measurements compare 6544587f with the preceding twelve-file
transmission and history change in 2e242b8b. They predate the pole
and reference-mass corrections. Each receiver ran in six fresh
processes in A1 B1 B2 A2 A3 B3 order. Run benchmark/raycon_history.jl
with write or ion-write and a fresh path, then read or ion-read with
B3 and the other five paths. The [electron](rf86eread.txt) and
[ion](rf86iread.txt) readers each passed 26 checks, including the
raw and archive continuations. All runs used SpectralOperators 0.1.10,
FFTW 1.10.0 and MPI 0.20.29 in the same environment.

Run `python history_cost.py` and `python trials.py` here to rebuild
[the 34 screens](history_cost.txt) and [the allocation and growth
summary](trials.txt). The maximum ratio of medians was 1.172 and the
largest median paired ratio was 1.269, both below 1.5. The medians
for 32-step advance times increased from 4.253 to 4.334 s for
electrons and 4.203 to 4.353 s for ions. The experiment covers
the two specified 128-step live feedback cases. P38 still needs
broader conversion, geometry and resource evidence.

## Resource comparison after the pole and reference-mass fixes

The same protocol compared the code at 78665f11 with the six-file
pole and mass change from f12f0453 applied to 368f388f. This comparison
predates the switch limit correction in 2fc827a7. All 12 writers
finished. The [electron](corrected/rh135eread.txt) and
[ion](corrected/rh135iread.txt) readers each passed 26 checks.

Use `python history_cost.py corrected` for the [34 comparisons](corrected/cost.txt)
and `python trials.py corrected` for [writer totals](corrected/trials.txt).
All comparisons passed the 1.5 limit for both ratios. The largest
ratio of medians and largest paired median were both 1.071, for the
electron build. Median time per 32 steps changed from 3.993 to 4.093 s
for electrons and from 4.113 to 4.071 s for ions. Median allocated
bytes per advance rose by less than 0.001% in each case. Both final
raw sizes stayed fixed at 46,139 and 59,164 bytes respectively.
