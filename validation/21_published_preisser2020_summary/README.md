# Published Preisser 2020 Summary

Checks the bundled published hybrid-shock reference and the comparator that
uses it: `published_hybrid_reference` and
`compare_to_published_hybrid_reference`.

## Reference

Preisser et al. 2020, Zenodo DOI `10.5281/zenodo.3697360`. The package bundles
only a scalar summary (sample count and min/max/mean of `Bavg_y`) of the
65-degree oblique-shock profiles at 1%, 5% and 10% He++. This case uses the 5%
summary. The full HDF5 source is not vendored.

## Gates

| Metric | Check | Tolerance |
|---|---|---|
| `preisser_summary_roundtrip_rel_error` | the comparator reproduces the bundled summary | 1e-8 (relative) |
| `comparator_rejects_perturbed_input` | a copy with `Bavg_y_max` raised 10% fails at `rtol = 0.01` | must reject |
| `comparator_rejects_perpendicular_geometry` | a copy with `thetaBn_deg = 90` fails at `rtol = 0.01` | must reject |

## Limits

The reference is an oblique (65-degree) shock, while the shock models in this
package are perpendicular. No live simulation is overlaid on it; the case only
proves the comparator accepts the true summary and rejects wrong inputs,
including a perpendicular-geometry overlay.

## Outputs

The runner writes metric rows to
`artifacts/21_published_preisser2020_summary.csv`. The plotter writes a PDF
comparing each error to its tolerance.

## Run

The case is in the quick set (the default run). To run it alone:

```sh
julia --project=validation validation/run_validation.jl --case 21_published_preisser2020_summary
```

Unit tests for the reference and comparator are in
[`test/test_external_reference.jl`](../../test/test_external_reference.jl).
