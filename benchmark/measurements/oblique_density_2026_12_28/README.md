# Relative location of the published oblique density and field grids

All six [paired length runs](../oblique_history_2026_12_28/README.md#matched-length-replications)
still exceed the original 10% proton limit if the published density
profile can move relative to the magnetic front by any distance up to
two ion inertial lengths in either direction. The result also holds
for every nonnegative weighted average of such shifted profiles with
unit total weight. All shifts act on the full transverse average.

The [Case 42 reader](../../../validation/42_preisser2020_oblique_shock/published.jl)
assigns a common coordinate to matching indices of Figures 1 and 7.
[Preisser et al. (2020), section 2](https://agupubs.onlinelibrary.wiley.com/doi/10.1029/2019JA027442)
identify the HYPSI code and a spacing of 0.5 dᵢ.
[Calderon (2015), p. 53](https://wrap.warwick.ac.uk/id/eprint/77687/1/WRAP_THESIS_Calderon_2015.pdf#page=64)
describes the interlaced grid in a discussion of HYPSI. Magnetic
fields occupy nodes and charge density occupies cell centers. The
six archived HDF5 files contain no coordinate attributes identifying
whether the authors aligned the outputs before publication. The
physical offset in these particular files remains unknown. Half of
a cell corresponds to 0.25 dᵢ. Both signs are tested without changing
the campaign.

[The source data](https://doi.org/10.5281/zenodo.3697360) by Luis
Preisser, Xochitl Blanco-Cano, David Burgess, Domenico Trotta and Primoz
Kajdic are licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
The calculation verifies the six [source hashes](../oblique_history_2026_12_28/sources.csv),
reproduces each late Figure 1 row from Figure 6, reverses x, and finds
the original half-rise front. It averages Figure 7 over y before
linear interpolation at each of the 41 distances. A positive shift
adds to the coordinate of a density sample in the wall frame.
The proton scale is recalculated for each reference as in the
[campaign](../../../validation/42_preisser2020_oblique_shock/campaign.jl).
All magnetic quantities, simulation profiles and thresholds stay fixed.

| Proton error in percent | Original | −0.25 dᵢ | +0.25 dᵢ | Lower bound with shifts up to 2 dᵢ |
| --- | ---: | ---: | ---: | ---: |
| 1%, pressure | 11.149 | 12.702 | 14.987 | 11.0272 |
| 1%, enthalpy | 11.081 | 12.472 | 15.348 | 10.9149 |
| 1%, fine pressure | 10.419 | 12.541 | 13.586 | 10.3792 |
| 1%, fine enthalpy | 9.478 | 11.904 | 12.661 | 9.4509 |
| 10%, pressure | 11.381 | 11.122 | 17.692 | 9.5578 |
| 10%, enthalpy | 11.725 | 10.525 | 18.307 | 9.6460 |

The full [results](density.txt) include all six length runs, half-step
and width controls, and helium errors. The length bounds range from
10.4944% to 11.8232%. The 80 dᵢ seed 1 profile repeats the pressure
base. The 10% proton errors could fall below 10% at intermediate
offsets, although all three tabulated registrations fail. At −0.25 dᵢ
the fine pressure helium error rises from 8.493% to 11.839%.
These are sensitivity results. The prescribed scoring and the different
ages of the reference and simulated densities remain unchanged.

## Why the bound covers continuous offsets and arbitrary averaging

Let m be the fixed simulation, v a reference vector, and R(v) its
positive proton rise. Define z(v) = (m − v)/R(v). Linear interpolation
and the common 0.5 dᵢ spacing make v affine between consecutive offsets
where a target lands on a grid point. For a convex combination of
reference vectors, z is also a convex combination of the individual z
vectors, with each weight multiplied by its rise and renormalized.

[The exact calculation](density.py) finds the closest vector u to the
origin on the normalized segments. It proves u⋅z ≥ u⋅u for every vertex
and therefore for their whole convex hull. Cauchy–Schwarz then gives
an RMS error of at least ‖u‖/√41. Each reported minimum has a single
shift attaining it, checked by reversing the rise weighting. Rational
arithmetic uses the binary64 inputs and sums each required density
column exactly. The lower bounds round down to four decimal places
in percent. [An independent check](verify.py) uses native x order,
a separate scalar minimization and projection inequalities. It
[reproduced all 16 bounds, 96 errors and 24 archived decisions](verify.txt).

Run these commands from the repository root with Python 3.12, NumPy,
SciPy and h5py. CACHE contains the six checked HDF5 files. An optional
second argument to density.py checks that a repeat enthalpy job has
the same aligned profiles. It requires Case 42 and checks Case 46
when present.

    d=benchmark/measurements/oblique_density_2026_12_28
    python -B "$d/density.py" CACHE
    python -B "$d/verify.py" CACHE
