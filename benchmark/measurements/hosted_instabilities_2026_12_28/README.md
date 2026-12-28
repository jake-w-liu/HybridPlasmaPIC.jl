# Hosted instability and mode conversion runs

The [five hosted cases](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/52261331672)
at `c383debe` passed 274 metrics using Julia 1.13.5. For each case we
checked the artifact's metric count and case ID, required one unique
row per metric, checked finite numbers and error limits and matched
the metric name, error and tolerance to the corresponding passing
line in the job log. [The archive index](artifacts.tsv) includes job
IDs, archive IDs and SHA-256 digests of the downloaded ZIP files.

| Case | Passed | Selected result |
| --- | ---: | --- |
| [29 firehose](case29.tsv) | 81 | Unstable transverse growth 0.52786 |
| [30 ion cyclotron](case30.tsv) | 81 | Both growing and control histories |
| [31 Weibel](case31.tsv) | 4 | Energy separation 316.82 |
| [32 magnetic reconnection](case32.tsv) | 79 | Both 400-step histories, tearing-mode power separation 12.00 |
| [33 Raycon](case33.tsv) | 29 | Published mode conversion comparisons |

The tables here retain the numerical columns of each
`validation_summary.csv` and its pass decision. Margin tests use the
case-specific function that computes the error. For example, a
threshold test can have zero error over a range of measured values.
The source tree at the tested revision contains the individual
definitions. The two later changes to perpendicular ray tracing have
[separate local coverage](../ray_monitor_2026_12_28/intervals/README.md).
