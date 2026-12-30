# Oblique Hall waves on the RTX PRO 4000 Blackwell

The [physical 6.4.1 run](r784oblique641.txt) and the [physical 6.6.0 run](r784oblique6.txt)
each passed all 956 checks. Both used the CUDA hybrid implementation in
`b69cd4b2` on the same Windows workstation with Julia 1.13.5, driver
596.36, one Julia thread, bounds checks and `-O2`, outside MPI.
The tested tree was an isolated checkout with the transport changes
overlaid. The driver was formatted after execution. Its recorded hash
is for the original script.

## Accuracy

A circularly polarized isothermal wave propagates obliquely to the axes
in two or three dimensions. CIC markers use compensated Float32
positions or native Float64 coordinates. The [study design](CONTRACT.md)
fixes both signed branches, the analytic solution, refinement intervals,
random loading and holdout checks. The [independent calculation](r784plane.txt)
uses the discrete spatial operators with a separate time integrator.

| Measured quantity | Range across both releases |
| --- | ---: |
| Temporal order for field and velocity | 1.90678–2.00583 |
| Mesh order for field and velocity | 1.89010–1.99676 |
| Largest relative field error on the 48-cell axes | 0.003140 |
| Largest relative velocity error on the 48-cell axes | 0.009088 |
| Sampling slopes for the first six pairs | 0.48736–0.52407 |
| Sampling slopes for two held-out pairs | 0.48643–0.52769 |
| Largest restart discrepancy | 4.44 × 10⁻¹⁶ |

## Scope and reproduction

Each release has 16 raw and archive continuation comparisons and
200 cost samples. These include seven warm steps per grid, setup,
diagnostics and restart operations. At 24³ the median step times
ranged from 10.63 to 12.82 ms. The [summary](r784summary.txt) records
host and GPU allocations per step. Independent CPU studies ran
concurrently. These are baseline measurements. No idle-machine speedup
or multi-device scaling follows from them.

Use [oblique.jl](oblique.jl) with mode `all` from the repository root
as in the [protocol](CONTRACT.md#reproduction). Run
`python -B plane.py` and `python -B summarize.py` from this directory
to recompute the independent spatial reference and the device summary.
Neither reduction substitutes for running the CUDA solver.
