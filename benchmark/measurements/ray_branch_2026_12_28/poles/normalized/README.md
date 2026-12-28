# Maslov switches with normalized input

The SI amplitude solver can change representation when the wave
front exceeds a threshold. One representation has units of inverse
area. The other has units of area. The normalized entry point
converted the initial tensor but passed both explicit thresholds
directly to the SI solver. This changed when a ray stopped and
which phase it returned.

The [original C-Mod example](probe.txt) used an inertial length
of 0.02277092749 m and a tensor with diagonal entries 4000 and
8 m⁻². For limits of 10,000 m⁻² and 0.01 m² with switches disabled,
the normalized trace stopped at 10⁻¹⁰ instead of reaching 6 × 10⁻¹⁰.
With the first limit reduced to 3000 m⁻² and eight switches allowed,
the normalized input switched once and the SI input twice.

An explicit normalized spatial limit now divides by the squared
inertial length. Its wave-number counterpart multiplies by the same
factor. Omitting a limit leaves the SI default unchanged. The
[120 robustness checks](mas136robustness.txt) cover both models,
three density scales, two fields, invalid thresholds and input
preservation. The [repeat](mas136verify.txt) also includes all
627 Raycon checks, 29 Case 33 metrics, 30 independent dispersion
checks and 24 wall and power controls. The wall partition still
depends on sampling and the adopted damping model.

## Prior writer and current reader

These tests also exercise the previous transmission rule for
actual positive receiver power. Run [history.jl](history.jl)
with argument write from the pre-correction checkout, then with
argument read in a fresh process from the current checkout.
Give the same scratch copy of this folder to both processes.
The initial writer could not create its output files because the
scratch history directory was missing. The driver now creates it
before the first write. The successful [writer](mas136history.txt)
used the Raycon source at 368f388f with unrelated pencil and moment
changes. The [reader](mas136reader.txt) used f12f0453 with this
threshold correction. Both midpoint and resolved maps in both
models differed from recomputation with the new rule. All four
raw and archive pairs restored the exact recorded state, then
continued with positive power, exact accounting and identical
states. The writer passed 20 assertions and the reader passed 88.

For the remaining controls, run [robustness.jl](robustness.jl)
and [verify.jl](verify.jl) in separate processes from the corrected
checkout. The probe in verify.jl prints both representations. Use
Julia 1.13.5, startup disabled, one Julia and BLAS thread, -O1,
bounds checks and the environment of the corresponding checkout.
