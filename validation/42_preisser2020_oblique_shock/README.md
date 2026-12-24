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
| Densities of protons and He++ | 0.99 and 0.01, or 0.90 and 0.10 | same |
| β of the protons and the electrons | 0.5 each | same |
| Thermal speed of He++ | that of the protons | same |
| Electrons | massless, adiabatic | massless, `pe = 0.25 n^(5/3)` |
| Resistivity | small, value not given in these sources | none |
| Cells | 0.5 ion inertial lengths | same; half of it in [case 46](../46_oblique_shock_mesh/README.md) |
| Box | 500 × 400 ion inertial lengths | 80 × 16, and 80 × 32 |
| Time step | 0.005 | 0.01 and 0.005 |

The setup comes from the authors' [slides](https://presentations.copernicus.org/EGU2020/EGU2020-12100_presentation.pdf).
The slides do not give the β of the electrons and the wall. These are stated for
[later runs](https://arxiv.org/abs/2201.10558) of the same code with the same box, step and inflow.
The [description of the code](https://arxiv.org/abs/1808.00812) gives the adiabatic electrons and a
small resistivity. The text of the article was not available for this comparison. Adiabatic electrons
of a uniform inflow keep `pe/n^γ` constant without resistivity, so the pressure here follows from the
density. A first trial with a separate pressure equation ended when the noise of a coarse test made
that pressure negative.

Two inputs were measured in the published results before the first run here. The mean densities of
the inflow come from the density maps. The thermal speed of He++ comes from the velocity
distributions on the slides, where the cores of both species have the same width. A separate β of
0.5 for He++ would make its core 1.6 times as wide.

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

The first run reached the time limit of its job, because the finer mesh was still a part of this case.
The other four shocks were complete, but their profiles were not written. Their scalars are:

| Run | Speed of the front | Mean field behind | Peak of the mean field |
| --- | ---: | ---: | ---: |
| published, 1% He++ | 1.597 | 2.795 | 3.71 |
| open Hall | 1.545 | 2.847 | 4.05 |
| open Hall, half of the step | 1.549 | 2.842 | 4.04 |
| open Hall, twice the width | 1.562 | 2.841 | 3.97 |
| published, 10% He++ | 1.577 | 2.817 | 3.50 |
| open Hall, 10% He++ | 1.493 | 2.879 | 3.88 |

The peak is above its limit of 5% in both comparisons, and so is the speed with 10% of He++.

## Running

The case is `default=false`. It uses all threads of Julia, one for each run, and loads 27 MB from
Zenodo into `reference_cache/`. A file whose SHA-256 differs from the pinned one ends the case.

```bash
julia --threads=4 --project=validation validation/42_preisser2020_oblique_shock/run.jl
julia --project=@v#.# validation/42_preisser2020_oblique_shock/plot.jl
```

The runner writes the checks to `42_preisser2020_oblique_shock.csv` and all mean profiles to
`42_preisser2020_oblique_shock_profiles.csv`.
