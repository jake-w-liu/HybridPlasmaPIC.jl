# Fine ensembles from Case 41

The [hosted job](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/51873906351/job/160382990272)
ran revision `34346e3873ae0b4755733535676ebc77294665b2` on Julia 1.13.5 with
SpectralOperators 0.1.10. Both fine runs used 1536 cells, 400 steps per inverse
gyrofrequency and 200 markers per inflow cell for initial loading and injection.
The four loading seeds were 1 through 4, with injection seeds 1001 through 1004.
Open Hall used Xoshiro and `PerpShock` used MersenneTwister. The two models therefore
use different streams even for a common seed number.

The [profiles](profiles.tsv) keep all 14 quantities at all 49 offsets from the front.
The [scalars](scalars.tsv) keep the speed, compression, overshoot and fitted resistivity.
Each row gives the mean and its standard error over four seeds. Each seed contributes
one profile averaged over the nine whole times from 12 through 20. The job retained
ensemble profiles only. The [diagnostic](../../../benchmark/open_hall_shock_diffusion.jl)
checks the SHA-256 of both extracts and requires exact agreement with the reference
ensemble before running either control.

To reproduce the extracts from the artifact, run the following in
`validation-output/41_open_hall_shock`. These numeric tables have no quoted fields.

```bash
for table in scalars profiles; do
    grep -E '^(code|resistive_mesh,1536|separate_model,1536),' "41_open_hall_shock_${table}.csv" \
        | tr ',' '\t' > "$table.tsv"
done
```

| Original table | SHA-256 |
| --- | --- |
| `41_open_hall_shock_scalars.csv` | `8babc772d05b52bda33cbc144a9257f06296754ac4e1b45e683765e5b56089b4` |
| `41_open_hall_shock_profiles.csv` | `42e14eb8668f9858757e24312f4303ef233835d1af87b5036c76828cf894e179` |
