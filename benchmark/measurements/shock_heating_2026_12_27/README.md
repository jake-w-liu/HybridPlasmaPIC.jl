# Case 25 with Ohmic heating on magnetic edges

**Both treatments miss the Table 1 overshoot limit of 1.32.**
Changing the spatial discretization of Ohmic heating reduces the mean
overshoot by 0.001595. The corrected mean still exceeds the limit by
0.022699. All eight leave-one-seed-out means exceed 1.3412.
The production method and Case 25 acceptance criteria remain unchanged.

| Run and quantity | Limit | Production | Edge heat | Change ± paired SE |
| --- | --- | ---: | ---: | ---: |
| Table 1 overshoot | 1.26 ± 0.06 | **1.344294** | **1.342699** | −0.001595 ± 0.000095 |
| Table 1 potential | 0.76 ± 0.06 | 0.717632 | 0.718885 | +0.001254 ± 0.000072 |
| Table 1 reflected fraction | 0.137 ± 0.040 | 0.138552 | 0.139241 | +0.000689 ± 0.000118 |
| Mach 10 overshoot | recorded only | 1.685166 | 1.681900 | −0.003265 ± 0.000652 |
| Mach 10 potential | 0.657 ± 0.038 | 0.684492 | 0.685862 | +0.001370 ± 0.000462 |
| Mach 10 reflected fraction | 0.21 ± 0.067 | 0.269227 | 0.269495 | +0.000269 ± 0.000549 |

The screen used [Case 25](../../../validation/25_leroy1982_perp_shock/published.jl)
with fixed endpoint field and pressure, the remaining flight after
reinjection, all eight seeds and their original time windows. We selected
Table 1 and Mach 10 before running the comparison because the prior
[boundary studies](../shock_boundary_2026_12_27/README.md) found the
largest discrepancies there. Each paired difference uses that seed's
time mean, with the standard error from the eight differences. As planned,
the failed initial screen stopped the trial before a full campaign.

## Discrete energy check

[Leroy et al., equation 6](https://citeseerx.ist.psu.edu/document?doi=68609dffdcd1440b80899e0bf42cae1888f636d0&repid=rep1&type=pdf#page=2)
use resistive heating proportional to the squared current. The
[solver](../../../src/initial_conditions/reflecting_wall_shock.jl)
computes the current by a centered difference while magnetic diffusion
uses the three-point Laplacian. Let `g₋` and `g₊` be the magnetic slopes
on the two edges of an interior node. With unit magnetic permeability
the Joule heat rates per unit volume are

- `central = η ((g₋ + g₊)/2)²` in production,
- `edge = η (g₋² + g₊²)/2` in the trial,
- `edge − central = η (g₊ − g₋)²/4`.

The difference is nonnegative and second order for a smooth field.
On five nodes with `B = [1, 1, 2, 1, 1]`, `dx = 1/4`, unit resistivity,
zero flow, constant pressure and zero heat diffusivity, the diffusive
loss rate is 8 while the centered heat is 2. The edge calculation
recovers all 8 with no endpoint contribution.

On a general fixed-endpoint profile the sum of `η dx g²` over edges
equals the magnetic loss rate from the interior Laplacian plus
`η (B_right g_right − B_left g_left)` supplied by the boundaries.
Assign half the heat of each edge to each neighbor. The outer half
of the two end edges belongs to the fixed reservoirs. The rest equals
the interior pressure source integrated over the grid and divided by
`γₑ − 1`. These are identities **at a frozen magnetic field**.
Particle work, energy transported by the boundaries, and time splitting
are outside this check.

The four `*_energy.tsv` files accumulate each quantity times the field
substep at each pressure update. `faces` includes all edges, `wall`
contains both outer half edges, and `deficit` is the interior gap on the
trajectory being measured. `worst` is the maximum absolute residual
of the spatial identities and of the implemented source, divided by the
larger of one and the corresponding power. Across all 126,720 updates
the largest residual was below 1.4 × 10⁻¹⁴. No pressure floor was reached.
On production trajectories the ratio `sum(deficit)/sum(faces − wall)`
is 5.0903% for Table 1 and 5.6540% at Mach 10.

## Reproduction

The isolated [Julia trial](heating.jl) retains the production particle
push, reservoir, magnetic update, pressure transport and endpoints.
Each production time, seed and observation agrees exactly with the
[archived histories](../shock_boundary_2026_12_27/production/campaign/).
The four `*_history.tsv` files contain all 2,560 observations. A second
run after adding the direct source check reproduced the same histories.

Use the instantiated validation environment from the repository root
and a fresh `OUTPUT` directory. **Both programs exit 1 on the two
recorded physical failures.** The Julia driver finishes all four runs
before returning the failures. The independent [Python reduction](verify.py)
checks those decisions, energy identities, complete ordering and the
archived control values. Without `OUTPUT` it checks the tables here.

```text
julia --startup-file=no --threads=1 --heap-size-hint=900M --project=validation benchmark/measurements/shock_heating_2026_12_27/heating.jl OUTPUT
python benchmark/measurements/shock_heating_2026_12_27/verify.py OUTPUT
python benchmark/measurements/shock_heating_2026_12_27/verify.py
```

[Costs](cost.tsv) are observations on a shared Windows CPU with Julia
1.13.5, one Julia, BLAS and FFTW thread and the shock source in
`d6a6fb6ccf754e98e45e8958cbf79928f7d9b01f`. The 32 timed histories
totaled 69.81 seconds and 112,066,055 allocated bytes. Peak process
memory was 540,635,136 bytes. Timings include compilation within
individual histories and exclude startup and table output. Python
3.12.10 also rejected separate corruptions of a control observation,
sampling time, heat deficit, stage count and finite value.
