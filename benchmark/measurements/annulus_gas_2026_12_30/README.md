# Rotating gas between shaped toroidal walls

On the Windows workstation the 17,280-marker, 320-step run passed the
[19 original checks](44_toroidal_annulus_walls.csv). All 19 rows agree
with [the hosted measurements](../../../validation/44_toroidal_annulus_walls/run_02a7ddb0/checks.tsv)
after normalizing delimiters. The measured [gas run](44_toroidal_annulus_walls_runs.csv)
took 18,103.98 s and the process reported peak RSS of 5,787,467,776 bytes.
[The progress log](r656gas.txt) includes the final speeds, temperatures
and shares. The seed was 44, the first 80 steps settled the gas and the
remaining 240 contributed samples.

The historical reference used a 2,000 by 2,000 midpoint mesh. The bin
edge at the major radius of 3 cuts every radial row at the same angle,
near angular cell coordinate 591.62246. The binning error therefore
does not average out across radial rows. It shifted about 0.00026 of
the total population between bins 3 and 4.

The revised reference integrates the upper and lower halves of each
filled section and subtracts the inner section from the outer. It
inverts each radial bin edge before integration. The integrand is the
vertical height times the cylindrical radius, the rotating Boltzmann
factor and the absolute angular derivative of the radius.
A [separate polar integral](r781polar.txt) splits the original Jacobian
integral at the bin crossings and uses eight-point Gauss quadrature.
It agreed with the [section calculation](r781annulus.txt) to
6.67 × 10⁻¹⁶ in the normalized shares. The largest observed relative
share error changed from 0.6882% to 0.3681%. Both comparisons pass
the original 2% limit. The field remains exactly zero.

## Reproduction

Use Julia 1.13.6 with one BLAS thread in the prepared validation
environment. For the historical trajectory at `8daaab52` set
`HPIC_ANNULUS_PART=gas` and run from the repository root.

```
julia --startup-file=no --threads=4,0 --heap-target-increment=1G --gc-sweep-always-full --compiled-modules=existing validation/44_toroidal_annulus_walls/run.jl --artifact-dir <new_directory>
```

The original invocation also preloaded HybridPlasmaPIC and LinearAlgebra,
checked the source path and BLAS thread count and printed the environment.
The particle trajectory was computed once. To compare those same observations
with the revised reference, run the following from the updated checkout.

```
julia --startup-file=no --check-bounds=yes -O1 validation/test/toroidal_annulus_walls.jl
julia --startup-file=no --check-bounds=yes -O1 benchmark/measurements/annulus_gas_2026_12_30/recheck.jl
python -B benchmark/measurements/annulus_gas_2026_12_30/annulus.py validation/44_toroidal_annulus_walls/run_02a7ddb0
python -B benchmark/measurements/annulus_gas_2026_12_30/polar.py validation/44_toroidal_annulus_walls/run_02a7ddb0
```

The revised [annulus tests](r781test.txt) passed 29 assertions and the
[comparison](r781shares.txt) passed 98. The 19 observations all pass
the unchanged tolerances. The comparisons reuse one deterministic
realization and cannot establish ensemble uncertainty.
