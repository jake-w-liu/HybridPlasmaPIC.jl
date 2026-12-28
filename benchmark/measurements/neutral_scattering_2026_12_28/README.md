# Thresholds and elastic mass fractions at particle precision

The [earlier operators](proof_before.txt) ionized one primary with half
the required energy in each precision. The supplied binding was one
quarter of the least positive value of the storage type. Converting
the binding to that type gave zero. The [recheck](sample72.txt) now
refuses nonzero rates, binding energies, drift components and neutral
temperatures that would vanish on conversion. Rejection precedes
random draws. Exact zero remains an input for each parameter.

A second example starts the primary at rest. The neutral velocity
along x equals the primary mass in the normalized units of the test.
The primary and neutral masses are 2¹⁰⁰ and 2⁻⁶⁰ for Float32 and
2⁹⁰⁰ and 2⁻¹⁹⁰ for Float64. The small mass fraction rounds to zero
in both cases. Its product with the incoming speed remains normal.
The code rescales the factors in the small-fraction branch. In the
standalone and integrated tests relative errors against the
independent angular calculation fell from one to 4.29 × 10⁻⁸ or
less for Float32 and 1.04 × 10⁻¹⁶ or less for Float64.

## Ordinary collisions

The [alternating benchmark](alternating.jl) uses 65,536 markers, a
prescribed drifting gas and reusable work arrays. It requires identical
outgoing velocities and random-generator states on ordinary inputs.
All 51 timed pairs in both precisions allocated zero bytes in the
collision call. Restoring starting velocities and RNG is outside timing.
Median candidate to original ratios on the shared CPU were

| Run | Float32 | Float64 |
| --- | ---: | ---: |
| [Independent review](alternating2.txt) | 1.013 | 1.045 |
| [Repeat](alternating72.txt) | 1.044 | 1.006 |

Both pairs show a small cost for the extra protection. These timings
exclude initialization and source bookkeeping.

## Reproduction

Use Julia 1.13.5 with one Julia and one BLAS thread from the repository
root. The earlier package is `683c2dfb`. Run [sample.jl](sample.jl)
once with that package and once with the corrections. Run the alternating
driver with the corrected package and a local checkout of the earlier
revision in `OLD`. The driver loads the earlier collision loop under a
separate name.

```text
julia --startup-file=no -t1 -O1 benchmark/measurements/neutral_scattering_2026_12_28/sample.jl
julia --startup-file=no -t1 -O2 benchmark/measurements/neutral_scattering_2026_12_28/alternating.jl OLD
```
