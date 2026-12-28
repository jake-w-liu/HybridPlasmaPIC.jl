# Cases 42 and 46 on two meshes

## Recorded profiles

The ZIP archives from [run 51875418596](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/51875418596)
match the SHA-256 digests in the Actions metadata. The corresponding metrics
and profiles in [run 51474067150](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/51474067150)
match byte for byte. The two runs share a seed, so this repeat gives no
independent measure of the effect of the seed.

| Run | Case | Artifact | ZIP SHA-256 |
| --- | --- | --- | --- |
| 51875418596 | 42 | 17892106061 | 11e771c6ddd45ab3ea6e49a41729e904aaa29448af44d5fe19dd200af83cacd1 |
| 51875418596 | 46 | 17893415271 | 04d5ad74e955100101ccdc470b60412c74109e07d966d6f4b3a2c571f8b5f35a |
| 51474067150 | 42 | 17734765566 | db70c3a97cfe059e1668a15b4e0ebb7fdf057cba94dd216ecc0a9bdda032b28f |
| 51474067150 | 46 | 17742850433 | 825e85db1d0fb9624265f8bea1441620c6cbd74d8553078b32e9424e4c1793be |

The TSV tables change only the separator in the CSV files. The two scalar
files retain the completed run lines from the later logs. The published
profiles derive from [Preisser et al. (2020)](https://doi.org/10.1029/2019JA027442)
and [their data](https://doi.org/10.5281/zenodo.3697360) under
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The campaign
reverses x and averages the aligned magnetic profiles over nine times.
Both published density profiles come from one later time per mixture.

From this directory run `julia --startup-file=no check.jl`. The script
verifies the CSV hashes and the decisions of all 36 comparisons. The
published speed and mean field behind the front use the references
in the archived metric files. Neither of these scalars can be recovered
from the 41 aligned samples. The 197 consistency checks passed on Julia
1.13.5. Case 42 still fails 6 of 24 comparisons and Case 46 fails 4 of 12.

### Location of the field discrepancy

Each contribution in the next table uses the original mean-square
denominator of 41 and the same reference jump as the full comparison.
The three contributions add in quadrature. A contribution above 5%
alone would fail the original limit even with exact agreement elsewhere.

| Magnetic profile | x ≤ −3 | −3 < x < 3 | x ≥ 3 | Total | Largest absolute gap at x |
| --- | ---: | ---: | ---: | ---: | ---: |
| Base versus published 1% | 11.95% | 5.22% | 1.44% | 13.12% | −6 |
| Mesh versus published 1% | 12.91% | 10.52% | 3.73% | 17.07% | −6 |
| Mesh versus base | 3.86% | 5.88% | 2.28% | 7.39% | −2 |
| 10% versus published 10% | 5.27% | 4.74% | 1.40% | 7.22% | −1 |

The field at x = −6 is 2.114 in the published 1% mean, 2.901 on the base
mesh and 2.967 on the fine mesh. At x = −2 the base and fine values are
3.236 and 3.688. Across the five samples 3 to 5 ion inertial lengths ahead
of the front the mean magnitude rises from 1.075 to 1.193, while the
published value is 1.001. The error close to the front already exceeds
5% in the mesh comparison even if the upstream and downstream errors
are set to zero.

## A pressure source at initialization

Run `julia --startup-file=no --threads=1 --project=. path/to/pressure.jl`
from the repository root with one BLAS thread. The script requires the
package dependencies. It measures the initial field rate without advancing
the particles and checks the ion charge per transverse row. It crosses both
cell widths with both marker populations for seeds 1 through 4.

In the case model the electron pressure p = n^(5/3) / 4 depends only on
the charge density n. Its electric term −∇p/n equals −∇H with
H = 5(n^(2/3) − 1)/8. This term has zero curl in the continuum. Computing
the discrete pressure gradient before dividing by n breaks that identity.
The script isolates this term by subtracting runs of the field operator
with and without pressure at fixed flow. Repeating with stationary ions
gives the same source. A control differentiates H directly on the mixed
grid. The measurements omit the first and last four axial rows.

The following entries are arithmetic means of four interior RMS norms
of the pressure contribution to the rate of Bz.

| Cell width | Proton and helium markers per cell | RMS in units of the inflow field times the proton gyrofrequency |
| ---: | ---: | ---: |
| 0.5 | 64 and 16 | 0.01663 |
| 0.5 | 20 and 5 | 0.05617 |
| 0.25 | 64 and 16 | 0.06940 |
| 0.25 | 20 and 5 | 0.22831 |

The source increases by a factor of 13.73 between the campaign settings.
At fixed marker count per cell, halving the spacing multiplies the
measured source by about four. Decreasing the markers per cell at fixed
spacing supplies a further factor of about 3.3. The divergence projection
leaves this out-of-plane source in the interior. The enthalpy gradient
control gives less than 4 × 10⁻¹⁶. These measurements isolate a numerical
effect at the opening state. They cannot establish its share of the
observed profile discrepancy at times 20 to 40.

## Independent calculation and paired measurements

With one Julia thread and one BLAS thread, run the following commands from
the repository root. The export creates a new directory. Python uses NumPy.

```sh
d=benchmark/measurements/oblique_pressure_2026_12_28
julia --startup-file=no --threads=1 --project=. "$d/export.jl" exports
python "$d/independent.py" exports
julia --startup-file=no --threads=1 --project=. benchmark/open_hall_enthalpy.jl
julia --startup-file=no --threads=1 --project=. "$d/micro.jl"
```

For each of 16 deposits, NumPy differentiates the pressure from the density
and checks the raw rate and the projection. The maximum absolute difference
from the raw rate was 4.22 × 10⁻¹⁵. Two exports reproduced all 16 binary
hashes and all entries of [the independent calculation](independent.tsv).
The Julia [pressure controls](ob75pressure.txt) passed 130 checks, the
[export](ob75export.txt) passed 48 and the [model and operator tests](verify.txt)
passed 3,368. The [ten-step experiment](ob75study.txt) uses three other seeds.
Its [force errors and paired field differences](../../../docs/OPEN_HALL_HYBRID.md)
use the full node set, including faces.

The [first](micro.txt) and [repeat](ob75micro.txt) measurements on the
shared Intel Core Ultra 7 265K used Julia 1.13.5. Each entry is the median
time per right-hand side in nine alternating batches of 20 after warmup.
The new force took longer in both runs. The extra derivative and scalar
evaluations reuse workspace. Allocated bytes per call still rose slightly.

| Nodes | Pressure gradient (μs) | Enthalpy gradient (μs) | Bytes per call in the same order | Workspace bytes for either |
| --- | ---: | ---: | ---: | ---: |
| 65 × 32 | 270.39, 185.41 | 331.23, 231.17 | 13,560 and 13,976 | 272,984 |
| 33 × 8 × 8 | 220.87, 222.98 | 259.09, 260.51 | 15,256 and 15,832 | 294,176 |
