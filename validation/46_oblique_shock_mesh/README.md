# Case 46 — The oblique shock on a finer mesh

This case repeats the shock of [case 42](../42_preisser2020_oblique_shock/README.md) with 1% of He++
on cells of 0.25 ion inertial lengths, half of the published width. The shortest waves are then four
times as fast, so this run takes about as long as all runs of case 42 together and has a job of its
own. Everything else is the same, and each area has slightly more markers.

The run is compared with the same shock on the published cells and with the published profiles. The
quantities and their limits are those of case 42.

## Results

The [first complete run](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/51474067150/job/159074647135)
at `0fed01c6` passed 8 of 12 checks in 19,161 s. The fine grid had 20 proton and 5 He++ markers
per cell, compared with 64 and 16 on the original cells. Both used a step of 0.01 with adaptive
field substeps and zero resistivity.

The [repeat at `c0d6efd8`](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/51875418596/job/160389299809)
passed the same eight checks. The four missed limits were the published peak,
field profile and proton profile, and the change in field profile on refinement.
In that run the summary labels the mesh comparison as published. The
`mesh_*` metrics compare against the base run. Only the `published_mesh_*`
metrics compare against the dataset.

| Relative difference on the fine mesh | From published data | From the base mesh | Limit |
| --- | ---: | ---: | ---: |
| Speed | 1.68% | 1.06% | 5% |
| Mean field behind the front | 4.53% | 1.43% | 5% |
| Peak of the mean field | 13.35% | 4.10% | 5% |
| Field profile | 17.07% | 7.39% | 5% |
| Proton density profile | 10.42% | 6.47% | 10% |
| He++ density profile | 8.49% | 2.79% | 10% |

The peak rose from 4.055 to 4.221 against a published 3.724. The field profile failed the mesh
check, so this comparison does not establish mesh convergence. The two runs also differ from
the published setup in the ways listed in [case 42](../42_preisser2020_oblique_shock/README.md#setup).

## Running

The case is `default=false`. It uses two threads of Julia and the files of case 42.

```bash
julia --threads=2 --project=validation validation/46_oblique_shock_mesh/run.jl
```

### Specific enthalpy gradient

```bash
julia --threads=2 --project=validation validation/46_oblique_shock_mesh/run.jl --enthalpy
```

This optional run uses the [specific enthalpy gradient](../../docs/MIXED_HALL_OPERATORS.md#barotropic-pressure-force)
in every member. It keeps the prescribed seeds, cells, integration times,
reference data and tolerances. It adds `_enthalpy` to the case ID and
writes under `enthalpy/artifacts` by default. The [opening source and
short runs](../../benchmark/measurements/oblique_pressure_2026_12_28/README.md) motivate the comparison.
The [full enthalpy job](../../benchmark/measurements/oblique_pressure_2026_12_28/README.md#full-enthalpy-mesh-comparison)
passed nine of twelve checks. The magnetic peak, magnetic profile
and change in the magnetic profile with mesh still exceed 5%.
Even allowing [independent shifts and length factors](../../benchmark/measurements/oblique_history_2026_12_28/README.md#length-and-registration-of-the-published-profiles)
leaves a magnetic profile error of at least 7.7229% on this run.
