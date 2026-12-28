# Case 42 — Published oblique shocks with protons and He++

Preisser et al. (2020), [doi:10.1029/2019JA027442](https://doi.org/10.1029/2019JA027442), simulated
interplanetary shocks with the hybrid code HYPSI and published their
[data](https://doi.org/10.5281/zenodo.3697360) under CC-BY-4.0. This case repeats two of these
shocks with the [open Hall model](../../docs/OPEN_HALL_HYBRID.md) and compares the mean profiles.
In both the inflow field has 65 degrees to the shock normal. He++ makes up 1% and 10% of the ions.

## Setup

| Quantity | Published runs | Here |
| --- | --- | --- |
| Inflow | 3.3 Alfvén speeds against a reflecting wall, field in the plane | same |
| Densities of protons and He++ | maps give 0.99 and 0.01, or 0.90 and 0.10 | same |
| Upstream β | 0.5 | thermal spread 0.5 at unit proton density and field |
| Thermal speed of He++ | comparable widths in the published velocity plots | assumed equal to the proton speed spread |
| Electrons | massless, adiabatic | massless, `pe = 0.25 n^(5/3)` |
| Resistivity | `0.06 ω_p⁻¹` | none in the runs below |
| Markers per upstream cell | about 100 of each species | 64 protons and 16 He++ |
| Cells | 0.5 ion inertial lengths | 0.5 here and 0.25 in [case 46](../46_oblique_shock_mesh/README.md) |
| Box | 500 × 400 ion inertial lengths | 80 × 16, and 80 × 32 |
| Time step | 0.005 | 0.01 and 0.005 |

[Section 2](https://agupubs.onlinelibrary.wiley.com/doi/10.1029/2019JA027442) describes
HYPSI's CAM-CL method, the reflecting wall, particle counts, step, field and inflow.
The [article](https://tesiunamdocumentos.dgb.unam.mx/ptd2020/noviembre/0805125/0805125.pdf#page=44)
gives resistivity in units of inverse proton plasma frequency.
[Open Hall](../../docs/OPEN_HALL_HYBRID.md#mixed-ohmic-induction) accepts a magnetic
diffusivity divided by `V_A d_i`. The conversion from the HYPSI input convention still
needs verification. The runs below use zero resistivity.

The [description of HYPSI](https://arxiv.org/abs/1808.00812) gives adiabatic electrons.
[Later runs](https://arxiv.org/abs/2201.10558) give an upstream electron β of 0.5.
In this case the pressure law uses a reference electron density of one. The actual inflow
electron density is `1 + f` for helium fraction `f`, so the implemented electron β is
`0.5 (1 + f)^(5/3)`. The ion pressures are `m_s n_s σ_s²` for a velocity spread `σ_s`.
That gives a proton β of `0.5 (1 − f)` and a helium β of `2 f`.

The article labels its fractions `n_α/n_p`. In the first 100 x cells of the pinned Figure 7
maps, averaged over all y, the proton and He++ densities are 0.98994 and 0.009999 for 1%,
and 0.89996 and 0.10001 for 10%. The runs follow those maps, using `f = n_α/(n_p + n_α)`.
The equal widths of the velocity distributions in the authors'
[slides](https://presentations.copernicus.org/EGU2020/EGU2020-12100_presentation.pdf) motivate
the same thermal speed for both species.

The shorter runs assume that the front has settled by time 20. The width check doubles
the transverse extent from 16 to 32 ion inertial lengths. The published extent is 400.

## What is compared

The [reader](published.jl) reverses the published x axis to place the reflecting wall at
zero. Starting at the inflow, the front is the first point where the mean of |B| over y
reaches halfway between the imposed field of one and the peak outside the first
5 ion inertial lengths from the wall. The [comparison](shock.jl) interpolates each
profile onto 41 points from 15 behind the front to 5 ahead. It averages the field at
the nine published output times from 20 to 40. The simulated densities use the same
nine times. Figure 7 supplies a single later density map for each mixture, at 157.5
for 1% He++ and 160 for 10%.

The field at each late time locates the front of the corresponding density map. As
an independent check on those times, the two Figure 1 rows matched all 1,000 values
in the corresponding [Figure 2 snapshots](https://zenodo.org/api/records/3697360/files/Fig2_65deg_1perc_5perc_10perc_Bavg_y.h5/content).
For each pair, `h5dump -b LE` gave the same SHA-256 for both 8,000-byte arrays. Rows
63 and 64 in zero-based HDF5 indexing gave digest prefixes `1b892cf674910d54` and
`e3969e52cd37c9ad`. This checks the row selection. The density comparison still
spans different shock ages.

The limits were fixed before the first run. They apply between each run and its published
counterpart, and between the first run and its repetitions with a shorter step and a wider plane.
Case 46 applies them to a finer mesh.

| Quantity | Limit |
| --- | ---: |
| Speed of the front, peak of the mean field, mean field well behind the front | 5% |
| Profile of the field, relative to its rise | 5% |
| Profile of the proton density, relative to its rise | 10% |
| Profile of the He++ density, relative to its largest value | 10% |

## Results

The [repeat at `c0d6efd8`](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/51875418596/job/160389299766)
completed all four shocks in 9,172 s on Julia 1.13.5. Six of twelve comparisons with
published data passed. All twelve comparisons with the base run passed. This repeats
the [earlier result](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/51474067150/job/159074647142)
at `0fed01c6`. In the archived summary the `steps_*` and `width_*` rows also carry the
published reference label. Their reference values come from the base run.

| Run | Speed of the front | Mean field behind | Peak of the mean field |
| --- | ---: | ---: | ---: |
| published, 1% He++ | 1.588 | 2.762 | 3.72 |
| open Hall | 1.545 | 2.847 | 4.05 |
| open Hall, half of the step | 1.549 | 2.842 | 4.04 |
| open Hall, twice the width | 1.562 | 2.841 | 3.97 |
| published, 10% He++ | 1.554 | 2.792 | 3.55 |
| open Hall, 10% He++ | 1.493 | 2.879 | 3.88 |

Both speeds and both mean fields behind the front passed. The peak was high by 8.88% and
9.44% for 1% and 10% respectively. The field profiles differed by 13.12% and 7.22%, and the
proton profiles by 11.15% and 11.38%. The He++ profiles passed at 6.33% and 5.35%.

The [profile CSV](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/51875418596/artifacts/17892106061)
shows differences on both sides of the front. At 1% He++, six ion inertial lengths
behind the front the mean field was 2.901 against 2.114. Five lengths ahead it was
1.069 against 1.001. The field error after halving the step was 2.58% relative to
the base profile. Doubling the width gave 3.47%.
[Case 46](../46_oblique_shock_mesh/README.md#results) also failed the field profile on mesh
refinement. These measurements leave the cause of the disagreement open.

### Sampling width and shock age in the published data

[This diagnostic](reference_windows.jl) uses only the four pinned
[Preisser et al. files](https://zenodo.org/records/3697360). It applies
the original front finder, interpolation and error scales. It leaves
the profiles and limits of cases 42 and 46 unchanged.

The first comparison uses nine magnetic profiles centred on the late
density observation, with the same cadence as the original nine from
time 20 to 40. The field profile difference uses the early rise as its
scale. The later mean peak is lower in both mixtures.

| He++ | Late window | Early peak | Late peak | Field profile difference |
| --- | --- | ---: | ---: | ---: |
| 1% | 147.5 to 167.5 | 3.724 | 3.589 | 3.42% |
| 10% | 150 to 170 | 3.547 | 3.421 | 2.41% |

The second comparison samples the published density maps at each
simulation width. Each of the 800 rows starts one periodic strip. At
the published magnetic front, compare its mean density profile with
the mean over all 400 ion inertial lengths. The table gives the RMS
over the 800 profile differences and the number above the original
10% limit.

| He++ | Width | Proton RMS | Above 10% | He++ RMS | Above 10% |
| --- | ---: | ---: | ---: | ---: | ---: |
| 1% | 16 | 9.86% | 310 | 5.35% | 0 |
| 1% | 32 | 7.41% | 104 | 4.04% | 0 |
| 10% | 16 | 13.38% | 489 | 7.67% | 113 |
| 10% | 32 | 9.44% | 200 | 5.16% | 4 |

Adjacent strips overlap. These counts describe spatial variation in
one published snapshot per mixture. They cannot estimate the standard
error of an ensemble or separate finite-width effects from the effects
of the different models. This four-file calculation uses the full-width
magnetic mean of Figure 1 for every strip. Figure 6 supplies a two-dimensional
field map for a separate check below.

Run the diagnostic with a cache directory and an output directory.
After the first download, append `--offline` to require the four local
files. Both modes verify the [pinned SHA-256 values](published.jl).

```sh
julia --project=validation validation/42_preisser2020_oblique_shock/reference_windows.jl cache results
```

The output contains source URLs and checksums in `sources.csv`, the
two field comparisons in `fields.csv` and `profiles.csv`, and the
6,400 strip differences in `strips.csv` with totals in `summary.csv`.
An offline repeat on Windows with Julia 1.13.5 and HDF5.jl 0.17.5
reproduced all five files byte for byte. Independently averaging the
raw rows with Python and h5py before interpolation gave the same eight
counts and differed by at most 2.8 × 10⁻¹⁶ in any strip difference.

### Locating the front in each strip

[Preisser et al. (2020, Figures 6 and 7)](https://doi.org/10.1029/2019JA027442)
give magnetic magnitude and both ion densities at the same late time in
each mixture. The [six-file diagnostic](aligned_strips.jl) uses two more
maps from the [authors' CC-BY-4.0 archive](https://doi.org/10.5281/zenodo.3697360).
The mean of all 800 transverse rows of each magnetic map must reproduce
the corresponding Figure 1 profile at every one of the 1,000 x cells
before any local front is measured. Independent h5py sums reproduced
rows 63 and 64 exactly, in zero-based indexing. The
[recorded strip errors](../../benchmark/measurements/preisser_strips_2026_12_27/aligned_strips.csv)
have an [independent NumPy check](../../benchmark/measurements/preisser_strips_2026_12_27/verify.py).
Running it with the six-file cache reproduced all 19,200 errors to
within 8.33 × 10⁻¹⁷. See the
[means and counts](../../benchmark/measurements/preisser_strips_2026_12_27/aligned_summary.csv)
and [source hashes](../../benchmark/measurements/preisser_strips_2026_12_27/aligned_sources.csv).

For each strip the diagnostic averages the magnetic magnitude over y,
then finds the front by the same halfway crossing as case 42. It shifts
the magnetic and both density profiles together. The reference remains
the full-width profile at its own front. Each comparison uses the 41
original distances and the original scales. No fit adjusts any shift.
The control uses the full-width front for the strips as well.

The following entries give the RMS profile error and, in parentheses,
the number of strips above the corresponding 5% magnetic or 10% density
limit out of 800. Each pair shows the full-width front followed by the
strip's own front. The front displacement is the RMS over the 800 strips.

| He++ | Width in dᵢ | Displacement in dᵢ | Magnetic magnitude | Proton density | He++ density |
| --- | ---: | ---: | --- | --- | --- |
| 1% | 16 | 0.236 | 9.46% (728) → 6.74% (684) | 9.86% (310) → 7.18% (26) | 5.35% (0) → 3.94% (0) |
| 1% | 32 | 0.197 | 7.09% (516) → 4.49% (216) | 7.41% (104) → 4.72% (0) | 4.04% (0) → 2.47% (0) |
| 10% | 16 | 0.301 | 10.86% (800) → 8.52% (776) | 13.38% (489) → 9.88% (315) | 7.67% (113) → 6.31% (34) |
| 10% | 32 | 0.224 | 7.51% (660) → 5.56% (518) | 9.44% (200) → 6.76% (0) | 5.16% (4) → 4.04% (0) |

At width 32 no aligned density profile exceeds its limit. The aligned
magnetic profiles still exceed 5% for 216 strips at 1% and 518 at 10%.
The strip comparison measures the effect of averaging and locating a
rippled front in the published snapshots. The overlapping strips sample
a single wide simulation per mixture. They cannot establish the dynamics
of an independently evolved narrow box. The case 42 and 46 failures stand.

```sh
julia --project=validation validation/42_preisser2020_oblique_shock/aligned_strips.jl cache results
```

Append `--offline` to require the six [hash-checked files](published.jl)
in the cache. The outputs are `aligned_sources.csv`, `aligned_strips.csv`
and `aligned_summary.csv`. The latter two preserve both front choices.
On Julia 1.13.5 with HDF5.jl 0.17.5 the 19,200 profile differences agreed
with independent periodic indexing and interpolation in Python and h5py
to within 8.4 × 10⁻¹⁷.

### Density coordinates relative to the magnetic front

[Shifting the published density](../../benchmark/measurements/oblique_density_2026_12_28/README.md)
by half a cell in either direction leaves both base proton errors above
10%. The six runs that vary the length of the domain at 1% helium also
exceed the proton limit for every nonnegative weighted average of
profiles shifted by at most two ion inertial lengths, with weights
summing to one. The published grid registration is unknown. This bound
leaves the original scoring and the time difference between the two
profiles unchanged.

### Proton pressure in a late cut

A [separate reduction of the published instability thresholds](../../benchmark/measurements/preisser_pressure_2026_12_27/README.md)
recovers parallel and perpendicular proton pressure for one cut at
ages 157.5 and 160. The first 100 upstream cells give effective speed
spreads of 0.4952 and 0.4968. These support the assumed inflow spread
of 0.5. The cut cannot supply a pressure history at the comparison
ages or a bulk velocity reference.

## Published replay gates

This part of [P26](../../docs/OPENCODE_IMPLEMENTATION_HANDOFF.md#p26) also depends on
[P32](../../docs/OPEN_HALL_HYBRID.md#package-gates). The independent
[Hybrid-VPIC comparison](../28_hybridvpic_perp_shock/README.md) and the two open
[Leroy discrepancies](../25_leroy1982_perp_shock/README.md#results) concern different shocks.

| Gate | Status | Evidence for cases 42 and 46 |
| --- | --- | --- |
| G1 model | pending | The [setup](#setup) identifies the differences in normalization, box, particle loading and output times. |
| G2 architecture | pass | Both cases use the same [campaign](campaign.jl), [data reader](published.jl) and [serial solver](shock.jl). |
| G3 discriminators | scoped | [Synthetic tests](../test/preisser_shock.jl) passed for a moving front, reversed or zero scales, profile endpoints and the separate late density sample. |
| G4 independent result | fail | The published field peaks and profiles, proton profiles and the [mesh check](../46_oblique_shock_mesh/README.md#results) fail. Seed and marker uncertainty still need measurement. |
| G5 failure | scoped | The full comparison exited with code 1 and retained all six failures. Tests rejected repeated times within a moving history, off-grid output times and missing species. |
| G6 persistence | pending | The [model restart checks](../../docs/OPEN_HALL_HYBRID.md#package-gates) cover continuation. No restart of the published workload has been demonstrated. |
| G7 compiler and CI | pending | [Validation tools](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/51897809679/job/160453973558) passed 4,383 checks at `2049fcb9`, including separate provenance for published and internal rows. |
| G8 backends | N/A | Each simulation advances on one CPU thread. The ensemble runs independent simulations concurrently. |
| G9 resources and audit | pending | Case 42 took 9,172 s on repeat. The first complete case 46 took 19,161 s. The cost of a matched replay is unknown. |
| G10 documentation | pending | The setup and discrepancies are recorded. The pinned data here contain no complete set of velocity and pressure profiles. |

## Running

The case is `default=false`. It uses all threads of Julia, one for each run, and loads 27 MB from
Zenodo into `reference_cache/`. A file whose SHA-256 differs from the pinned one ends the case.

```bash
julia --threads=4 --project=validation validation/42_preisser2020_oblique_shock/run.jl
julia --project=@v#.# validation/42_preisser2020_oblique_shock/plot.jl
```

The runner writes the checks to `42_preisser2020_oblique_shock.csv` and all mean profiles to
`42_preisser2020_oblique_shock_profiles.csv`. In `validation_summary.csv`, the
`published_simulation_data` rows use Preisser et al. as the reference. The
`self_convergence` rows use the Open Hall base run.

### Specific enthalpy gradient

```bash
julia --threads=4 --project=validation validation/42_preisser2020_oblique_shock/run.jl --enthalpy
```

This optional run uses the [specific enthalpy gradient](../../docs/MIXED_HALL_OPERATORS.md#barotropic-pressure-force)
in every member. It keeps the prescribed seeds, cells, integration times,
reference data and tolerances. It adds `_enthalpy` to the case ID and
writes under `enthalpy/artifacts` by default. The [opening source and
short runs](../../benchmark/measurements/oblique_pressure_2026_12_28/README.md) motivate the comparison.
The [four full histories at `5fbbaf52`](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/52200269267/job/161428428051)
passed 18 of 24 checks. All half-step and width comparisons passed.
Both mixtures still exceeded the published peak, magnetic profile
and proton profile limits. The field errors were 12.23% and 6.95%.
[Independent rescoring](../../benchmark/measurements/oblique_pressure_2026_12_28/README.md#full-four-run-comparison-with-the-enthalpy-gradient)
shows that points at least three ion inertial lengths behind the
front alone exceed the 5% field limit in both mixtures.

[Paired short histories](../../benchmark/measurements/oblique_upstream_2026_12_28/README.md)
compare the wall, an escape boundary and a finite Ohmic coefficient
at 1% helium and both cell widths. They isolate an upstream
short-wavelength disturbance. The short runs cannot determine how
much of the later downstream discrepancy it explains.

## Time weighting and longitudinal boundaries

An [independent history calculation](../../benchmark/measurements/oblique_history_2026_12_28/README.md)
uses all 92 aligned full-width magnetic profiles at ages 20 to 247.5.
For any nonnegative weights summing to one, the archived pressure
runs still differ by at least 11.33% and 6.17% of the weighted
magnetic rise for 1% and 10% helium. The enthalpy runs have lower
bounds of 10.36% and 5.60%. All four exceed the 5% criterion.
The calculation leaves the proton-density discrepancy open.
A separate frozen-field test illustrates how a packet can return
from the inflow during the comparison interval. In a [live length
comparison](../../benchmark/measurements/oblique_history_2026_12_28/README.md#longitudinal-box-control)
with matched inflow and seed 1, doubling the length changed the
magnetic profile by 1.62% and the proton profile by 1.73%. Both
runs miss the published peaks and these two profile limits.
The length comparison alone cannot isolate a reflected wave.

## Magnetic pressure and transverse width

The [controlled packet and width study](../../benchmark/measurements/oblique_stress_2026_12_28/README.md)
found a reversed magnetic force for an unresolved carrier. Spatial
refinement restored its sign at fixed wavelength. An 80 × 4 run
with the enthalpy gradient recovered the field near the trough
six inertial lengths behind the front. Its magnetic and proton
profile errors were still 9.43% and 13.67%. The narrower box also
changes the initial load and inflow draws. Removing shorter axial
wavelengths from the stored fields left 9.34% magnetic error.
The original comparison and all its thresholds remain in force.
