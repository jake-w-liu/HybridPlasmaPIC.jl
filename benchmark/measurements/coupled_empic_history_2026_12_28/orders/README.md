# Independent check of the Case 50 convergence decisions

Four of the original step fits still miss [1.75, 2.25]. A calculation
using physical-space differentiation matrices and a separate reference
integrator gives the same four decisions. The closest of the three
plane fits, PCS, stays above the upper limit even under the reference
perturbations below. The box with the same particle shape passes.

| Original profile | Published order | Independent order | Range under perturbation |
| --- | ---: | ---: | ---: |
| Plane CIC | 2.360323 | 2.360323 | 2.35745–2.36322 |
| Plane TSC | 2.327996 | 2.327996 | 2.32393–2.33211 |
| Plane PCS | 2.277763 | 2.277763 | 2.27370–2.28188 |
| Line NGP | 1.670162 | 1.670162 | 1.66453–1.67588 |
| Box PCS | 2.007868 | 2.007868 | 2.00379–2.01199 |

## What the calculation tests

[oracle.jl](oracle.jl) uses Julia's standard libraries. For separation
m grid cells, the off-diagonal spectral derivative is π/L times
(−1)ᵐ times cot(πm/n) on an even axis, or csc(πm/n) on an odd one.
The diagonal is zero. Stacking the three derivatives gives V. The
charge lift G is the negative pseudoinverse of Vᵀ. The code projects
with I + GVᵀ, removes nonconstant null modes and checks the curl,
divergence and mean identities. It sums periodic images of cardinal
splines, advances the free electric component and restores Gρ for
gathers. The Cash–Karp reference uses 2,048 and 4,096 steps. At a
nearest-grid-point crossing it bisects the exit and reintegrates the
smooth segment.

The five proposal widths run from 1/16 to 1/256 by halving. The
weights on the log₂ errors are (2, 1, 0, −1, −2) / 10. Moving the
reference by distance d in the case norm changes each endpoint error
by at most d. For the displayed sensitivity ranges, d is 5% of the
smallest error in the ten published step and tolerance samples of
the profile. Apply ±d in opposite directions according to the sign of
the weight and repeat with the signs reversed. This checks sensitivity
to the allowed perturbation. It gives no bound on actual reference
error.

The independent calculation matches all 32 fit decisions over
[160 samples](oracle4096_rows.tsv). The columns are profile, sweep,
control, independent error, archived error, difference, accepted and
rejected counts, jumps and maximum normalized error. The largest
absolute component difference over 40 fixed-proposal production
endpoints was 1.67 × 10⁻¹⁴. Adaptive NGP runs can select different
step widths when their event or clock rounding changes. The independent
NGP tolerance fit was 0.87359 and the published fit 0.86701. The
separate recovery policy and the extra field corrector change the
discrete map. Their results do not replace the four original failures.

## Reproduction

The independent audit used `22edbdea` with Julia 1.13.5, one Julia,
FFTW and BLAS thread, startup files disabled, `-O1` and a 1 GB heap
hint. From the repository root set `HPIC_ORDER_OUTPUT` to a new empty
directory. Invoke these scripts with a project containing the checkout
and FFTW. Each line uses a fresh Julia process.

```text
production.jl plane_cic plane_tsc plane_pcs box_pcs line_ngp event_line_ngp icn_box_pcs icn_plane_cic
oracle.jl line_ngp plane_cic plane_tsc plane_pcs box_pcs line_cic line_tsc line_pcs
replay.jl writer
replay.jl reader
```

The [production log](production.txt) and [costs](cost.tsv) cover
initialization, steps and diagnostics. The [original calculation](oracle4096.txt)
and the [repeat with explicit output paths](cc320oracle.txt) using the
same production snapshots gave identical sample tables. The
[writer](writer.txt) and [fresh reader](reader.txt) tested both file
formats on plane CIC, box PCS and line NGP. All six continuations were
identical. All six mismatched policies preserved the destination.
[Replay timings](replaycost.tsv) cover this historical source, before
the [checkpoint changes](../README.md).
