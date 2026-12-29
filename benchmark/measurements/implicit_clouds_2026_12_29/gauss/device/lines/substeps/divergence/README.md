# Checking longitudinal fields next to strong transverse offsets

A large constant line in one field component has zero derivative along
that line. A pulse on another line can prevent shifting the whole
component. Transforming both at their original levels then masks or
invents a resolved derivative. This affects Gauss, magnetic divergence
and integrated charge continuity.

The device now decides which lines admit exact subtraction independently.
It uses one bit per component at the first node of each line in the
existing signed deposition scratch. A second kernel consumes the complete
vote before transforming. During a positive step the first transform
still checks the original rows. A possible shift on even one line can
trigger the separate divergence check. No new host transfer, grid-sized
buffer or tolerance change is required.

## Results per CUDA.jl release

Both releases gave these counts on the RTX PRO 4000 Blackwell. The
[reduction](verify.py) checks the design and produces [these totals](summary.txt).

| Decision | Prior | With independent lines |
| --- | ---: | ---: |
| False admissions among 15,360 stored E or B probes | 1,760 | 0 |
| False refusals in the same probes | 832 | 0 |
| Public initializations accepted out of 1,728 seeds | 1,484 | 1,492 |
| Accepted initializations outside the original limit | 6 | 0 |

[Stored probes](probe.jl) exercise every axis of planes and volumes
in both precisions with axis lengths 3, 7, 9 and 11. With unit spacing
the spectral peak of the isolated pulse is
`abs(pulse) * π / (m * sin(π/m))`. The [initialization check](public.jl)
differentiates both components of every accepted projected field with
the odd-grid differentiation matrix at 256-bit precision. Four Float64
and two Float32 initializations previously exceeded the limit, by up to
28.83%. This check does not classify rejected initializations. The extra
stored J traces in that file also exercise unrelated Maxwell rows.

[Thirty balanced currents](jcheck.jl) isolate continuity with
`E₀ = J/2`, `E₁ = −J/2` and unit duration. Both electric divergences
fit the original limit. Every decision matched the analytic peak
on both releases. The registered tests also exercise positive duration,
failed initialization, preservation of the input and retry.

## Reproduction

Use the pinned projects and flags in the [common substep study](../README.md).
Run [run.jl](run.jl) by absolute path from each source root, outside
MPI, on Julia 1.13.5 with one Julia thread, scalar GPU indexing
disabled and a physical CUDA device. Use the P18 sources at `a4704b93`
for `before` and the per-line fix for `after`. Other models can differ
between the isolated trees. Recompute the counts with `python -B verify.py`.

| CUDA.jl | Before | After |
| --- | --- | --- |
| 6.4.1 | [run.jl before](r548prior641.txt) | [run.jl after](r548after641.txt) |
| 6.6.0 | [run.jl before](r548prior6.txt) | [run.jl after](r548after6.txt) |
