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
| Thermal speed of He++ | that of the protons | same |
| Electrons | massless, adiabatic | massless, `pe = 0.25 n^(5/3)` |
| Resistivity | `0.06 ω_p⁻¹` | none in the runs below |
| Markers per upstream cell | about 100 of each species | 64 protons and 16 He++ |
| Cells | 0.5 ion inertial lengths | same; half of it in [case 46](../46_oblique_shock_mesh/README.md) |
| Box | 500 × 400 ion inertial lengths | 80 × 16, and 80 × 32 |
| Time step | 0.005 | 0.01 and 0.005 |

The [article, section 2](https://tesiunamdocumentos.dgb.unam.mx/ptd2020/noviembre/0805125/0805125.pdf#page=44)
identifies HYPSI's CAM-CL method, the reflecting wall, particle counts, step, field and inflow.
It gives resistivity in units of inverse proton **plasma** frequency. Here the dimensionless
induction coefficient multiplies `curl B` in a system with length `d_i` and time `1/Ω_p`,
the inverse **gyro**frequency. A matched coefficient needs the convention used in the HYPSI
input deck. Substituting 0.06 directly would assume a conversion.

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

The published front moves steadily from the time 20 on, and its ripples lose their correlation
within 4 ion inertial lengths. The box here therefore ends at the time 40 and is narrower.

## What is compared

The front lies where the mean of |B| over y first reaches the middle between the inflow and the
peak. The profiles are averaged in its frame, from 15 behind it to 5 ahead, over the nine published
output times from 20 to 40. The densities are published at one time only, 157.5 for 1% and 160 for
10% of He++.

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

The first job reached its time limit before writing the profiles. The
[second run](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/51474067150/job/159074647142)
at `0fed01c6` completed all four shocks in 10,809 s. It passed 18 of 24 checks. All twelve
step and width comparisons passed.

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
[Case 46](../46_oblique_shock_mesh/README.md#results) also failed the field profile on mesh
refinement. These measurements leave the cause of the disagreement open.

## Published replay gates

This part of [P26](../../docs/OPENCODE_IMPLEMENTATION_HANDOFF.md#p26) also depends on
[P32](../../docs/OPEN_HALL_HYBRID.md#package-gates). The independent
[Hybrid-VPIC comparison](../28_hybridvpic_perp_shock/README.md) and the two open
[Leroy discrepancies](../25_leroy1982_perp_shock/README.md#results) concern different shocks.

| Gate | Status | Evidence for cases 42 and 46 |
| --- | --- | --- |
| G1 model | pending | The [setup](#setup) identifies the differences in normalization, box, particle loading and output times. |
| G2 architecture | pass | Both cases use the same [campaign](campaign.jl), [data reader](published.jl) and [serial solver](shock.jl). |
| G3 discriminators | pending | [Synthetic tests](../test/preisser_shock.jl) cover a moving front, reversed or zero scales and the separate late density sample. The changed tests need a hosted run. |
| G4 independent result | fail | The published field peaks and profiles, proton profiles and the [mesh check](../46_oblique_shock_mesh/README.md#results) fail. Seed and marker uncertainty still need measurement. |
| G5 failure | pending | The tests reject changed data, invalid reference scales, repeated times and a window outside the box. Failure of the full comparison must stay visible. |
| G6 persistence | pending | The [model restart checks](../../docs/OPEN_HALL_HYBRID.md#package-gates) cover continuation. No restart of the published workload has been demonstrated. |
| G7 compiler and CI | pending | [Validation tools](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/51873906351/job/160377280046) passed at `34346e38`, before the new input checks. |
| G8 backends | N/A | Each simulation advances on one CPU thread. The ensemble runs independent simulations concurrently. |
| G9 resources and audit | pending | The completed campaigns took 10,809 and 19,161 s. The cost of a matched replay is unknown. |
| G10 documentation | pending | The setup and discrepancies are recorded. The pinned data here contain no complete set of velocity and pressure profiles. |

## Running

The case is `default=false`. It uses all threads of Julia, one for each run, and loads 27 MB from
Zenodo into `reference_cache/`. A file whose SHA-256 differs from the pinned one ends the case.

```bash
julia --threads=4 --project=validation validation/42_preisser2020_oblique_shock/run.jl
julia --project=@v#.# validation/42_preisser2020_oblique_shock/plot.jl
```

The runner writes the checks to `42_preisser2020_oblique_shock.csv` and all mean profiles to
`42_preisser2020_oblique_shock_profiles.csv`.
