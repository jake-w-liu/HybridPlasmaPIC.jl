# Axial fields in the one-dimensional implicit Maxwell inverse

For a wave along x neither curl contains the x component. The vacuum
inverse therefore copies both axial rows exactly, whatever the transverse
data or particle prefix. The old complex transform put E and scaled B
into the same samples. At nine cells this changed the guide field from
2⁻²⁰⁰ to −1.688e−25 in Float64 and from 2⁻¹⁰⁰ to 1.685e−13 in Float32.
Both solves had met their residual tolerances.

[Before](r592axoriginal.txt), all 32 applications of the inverse changed
at least one component. Relative error in the weak row reached 1.82e14
in Float64 and 1.22e8 in Float32. Four of eight full steps changed the
guide. [After](r592axcorrected.txt), all applications and guide checks
were exact. The transverse rows still use the inverse. Each pulse uses
four particles per cell in each of two species, a mobile drift plus
a sinusoid and a stationary background.

## Reproduction

Run [line.jl](line.jl) from a checkout with the project instantiated,
using Julia 1.13.6 with one compute and one BLAS thread. Use `original`
on 2c799854 and `corrected` on the revision containing this directory.

```sh
julia --startup-file=no --threads=1,0 --compiled-modules=existing -O1 --check-bounds=yes --project=. benchmark/measurements/implicit_clouds_2026_12_29/axial/line.jl corrected
```

The candidate test checkout used 37f99a93 and the three independent
changes for this inverse, cooling after saturation and converted ray
deposition. The [joint regression log](r592tests.txt) records 8,108
passes for `particles/radiation_reaction fields/antenna models/antenna_hybrid
models/radiating_empic models/implicit_em raycon/annulus_heating`.
These are serial CPU results. The inverse on higher-dimensional pencils
and the device path need separate tests.
