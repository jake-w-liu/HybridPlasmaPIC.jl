# Loading noise on the shear grid and shaped annulus

For each mesh, [loading.jl](loading.jl) draws the same number of
independent signs at every site. The two speeds have equal magnitude
and opposite directions. The ensemble has zero mean velocity. Each
individual realization moves the ions, changes the magnetic flux and,
on the annulus, changes the electron pressure.

Each geometry uses 16 seeds at each of 2, 8 and 32 markers per site.
The 96 realizations hold the mesh and RK4 interval fixed. The
[sampling calculation](sampling.md) derives the expected mean square
and sampling variance of the opening electric field from the physical
volumes, particle weights and deposition stencil. A [second calculation](reduce.py)
uses row inner products and no Julia dependencies.

| RMS observable | Shear exponent | Annulus exponent |
| --- | ---: | ---: |
| Opening electric field | 0.5081 | 0.5143 |
| Closing electric field | 0.5081 | 0.5143 |
| Magnetic flux change per unit time | 0.5002 | 0.5115 |
| Pressure change per unit time | Inactive | 0.5186 |

The [Julia run](r805loading.txt) and [independent reduction](r805reduce.txt)
agree on the opening variance and the seven exponents. All exponents
lie within 0.12 of 0.5. The largest difference between the measured
mean square and prediction was 2.175 standard errors or less. The
largest relative discrepancy in the flux and pressure derivatives
was below 3.76 × 10⁻⁵ against a 0.002 limit. The mean reservoir
power was positive at the inner face and negative at the outer face
at all three loadings. These checks measure sampling effects over
one short interval. They do not measure long-time equilibrium.

## Reproduction

The core mapped models matched `a598e3c9`. The scratch tree also
contained the independent paired and collisional clock changes. Julia
1.13.6 ran with one Julia and one BLAS thread. The driver fixes the
seeds. The log records mean squares, uncertainty estimates and peak
process RSS. Run with the package environment active.

```
julia --startup-file=no --threads=1,0 --compiled-modules=existing --check-bounds=yes -O1 --heap-size-hint=1200M loading.jl
python -B reduce.py
```
