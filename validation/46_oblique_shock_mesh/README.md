# Case 46 — The oblique shock on a finer mesh

This case repeats the shock of [case 42](../42_preisser2020_oblique_shock/README.md) with 1% of He++
on cells of 0.25 ion inertial lengths, half of the published width. The shortest waves are then four
times as fast, so this run takes about as long as all runs of case 42 together and has a job of its
own. Everything else is the same, and each area has slightly more markers.

The run is compared with the same shock on the published cells and with the published profiles. The
quantities and their limits are those of case 42.

## Results

The case has not finished a run yet.

## Running

The case is `default=false`. It uses two threads of Julia and the files of case 42.

```bash
julia --threads=2 --project=validation validation/46_oblique_shock_mesh/run.jl
```
