# Case 25 — The perpendicular shocks of Leroy et al. (1982)

M. M. Leroy, D. Winske, C. C. Goodrich, C. S. Wu and K. Papadopoulos computed perpendicular shocks
with kinetic ions and fluid electrons (*The structure of perpendicular bow shocks*, J. Geophys.
Res. 87(A7), 5081–5094, doi:`10.1029/JA087iA07p05081`). This case repeats the runs of their
Tables 1, 2 and 4 and of Figure 10 with the equations and settings of the paper.

## Setup

[`published.jl`](published.jl) starts from two uniform states that satisfy the jump conditions,
joined over one ion inertial length `d_i`. Plasma enters at the speed `V₁`. Ions that leave
downstream return from a thermal reservoir or enter again upstream, so that both fluxes balance.

| Setting | Value |
| --- | --- |
| Box, cell | 30 `d_i`, 0.15 `d_i` |
| Ions | 20,000 |
| `β_e1`, `β_i1`, `ω_pi/Ω_ci` | 1, 1, 7800 |
| Electrons | energy equation with Ohmic heat, no inertia |
| Averages | times 2 to 9.6 in `1/Ω_ci`, eight seeds |
| Time step | 0.005, and shorter where the resistivity needs it |

The paper gives the resistivity as `η/4π` in `1/ω_pi`. Three quantities are compared, with the
definitions of Figure 7: the largest field over the field behind the shock, the largest potential
over `m_i V₁²/2e`, and the reflected fraction α. The last one is the flux of the ions that run
against the inflow, averaged over the first `d_i` ahead of the largest potential, over `n₁ V₁`.
The measurement uses the velocity carried by each ion after the drift. The full averaging
interval must fit inside the upstream region.

For each seed the time RMS uses the mean squared deviation of all 77 samples from that
seed's mean. The reported RMS averages those eight results. The standard error uses
the sample deviation of the eight seed means divided by `√8`. Earlier runs used a sample
deviation for the time RMS as well. The published-value checks compare means.

## Limits

A published value is accepted within its published rms deviation. Table 1 lists deviations. The bars
of Figure 10 give those for each Mach number and were measured on the page to 0.005, which is
added. Table 2 has none and takes those of Table 1 plus half of the last printed digit.

The run of Table 2 with `η/4π = 3e-6` is recorded without a limit. There a cell spans 38 resistive
lengths `η/V₁`, so the thickness of the ramp comes from the numerical method and not from the
equations.

## Results

[All runs](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/51302417116) used this
package at `0349cc32`, and [all 24 checks pass](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/51311197109) at `90016c0d`. The standard errors of the seeds are below 0.006.
The [repeat at `fa5f623a`](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/51893414926/job/160452568590)
also passed all 24 checks. The two differences below remain outside these limits.

| Run | Overshoot | Potential | α |
| --- | --- | --- | --- |
| Table 1, `1.2e-4` | 1.307 (1.26 ± 0.06) | 0.732 (0.76 ± 0.06) | 0.132 (0.137 ± 0.040) |
| Table 2, `3e-5` | 1.435 (1.4) | 0.686 (0.70) | 0.181 (0.20) |
| Table 2, `1e-4` | 1.333 (1.3) | 0.724 (0.75) | 0.141 (0.15) |
| Table 2, `6e-4` | 1.072 (1.0) | 0.787 (0.80) | 0.079 (0.10) |
| Mach number 4 | 1.163 (1.09 ± 0.03) | 0.727 (0.72 ± 0.05) | 0.055 (0.053 ± 0.013) |
| Mach number 6 | 1.333 (1.24 ± 0.04) | 0.724 (0.74 ± 0.04) | 0.141 (0.13 ± 0.04) |
| Mach number 8 | 1.479 (1.37 ± 0.08) | 0.692 (0.70 ± 0.04) | 0.210 (0.18 ± 0.06) |
| Mach number 10 | 1.630 (1.45 ± 0.10) | 0.690 (0.66 ± 0.03) | 0.264 (0.21 ± 0.06) |
| Table 2, `3e-6`, no limit | 1.508 (1.5) | 0.666 (0.55) | 0.206 (0.23) |

Published values are in parentheses. All quantities with a limit agree within that limit.

**Two differences remain.** The overshoots are 7% to 13% above those of Figure 10. They have no
limit here, because the paper gives two values for the same run at the Mach number 6: 1.24 in the
figure and 1.3 in Table 2. The potential of the unresolved run is 0.12 above the published one. A
separate Python program with the same equations gave the same results within 0.02 for three of
the runs, at the Mach numbers 6 and 10. Extra numerical diffusion of the field in that program did not bring the potential
closer to the published value. The cause is unknown.

Halving the step or the cell, four times the ions, a longer box and another heat diffusion change
the values of Table 1 by at most 0.017, 0.012 and 0.008. The distance over which α is averaged
matters more: α is 0.135 over 0.5 `d_i` and 0.093 over 2 `d_i`.

Four more checks run `run_perp_shock_leroy`, a coarser setup in a box of 200 `d_i`, at the Mach
numbers 4, 6 and 8. The inflow must have the requested Mach number within 2%, the compression must
agree with the jump conditions within 8%, and within 3% at 6, and α must rise with the Mach number.

### Keeping the inflow Courant number fixed

The extra Table 2 run has `M_A = 6` and `η/4π = 3e-6`. Halving the cell while
holding the particle step fixed raises the inflow Courant number `V₁ dt/dx`
from 0.2 to 0.4. [A separate sweep](matched_courant.jl) repeats that control
and refines space and time together. It uses the original 30 `d_i` box, two
field substeps per particle step, 100 markers per cell on average at startup,
seeds 1–8 and all 77 samples per seed. The entries give means ± standard
errors across the eight seed means on Julia 1.13.5.

| `dx` | `dt` | `V₁ dt/dx` | Overshoot | Potential | α |
|---:|---:|---:|---:|---:|---:|
| 0.15 | 0.005 | 0.2 | 1.50828 ± 0.00365 | 0.66631 ± 0.00219 | 0.20588 ± 0.00137 |
| 0.075 | 0.005 | 0.4 | 1.45506 ± 0.00236 | 0.68731 ± 0.00156 | 0.17936 ± 0.00090 |
| 0.075 | 0.0025 | 0.2 | 1.50810 ± 0.00285 | 0.66588 ± 0.00130 | 0.19719 ± 0.00103 |
| 0.0375 | 0.00125 | 0.2 | 1.50246 ± 0.00203 | 0.66650 ± 0.00155 | 0.18385 ± 0.00058 |
| 0.01875 | 0.000625 | 0.2 | 1.47166 ± 0.00130 | 0.66146 ± 0.00124 | 0.15977 ± 0.00044 |

At `dx = 0.075`, the larger time step raises the potential by 0.02143 and
lowers the overshoot by 0.05304. This explains why the original half-cell
control alone cannot isolate the sensitivity to the grid. The resistive length
is `7800 × 3e−6 / 6 = 0.0039 d_i`, so even the finest cell covers 4.81 such
lengths. None of these runs resolves the resistive layer.

The published values are 1.5, 0.55 and 0.23. For context, the other Table 2
rows use absolute limits of 0.11, 0.065 and 0.045. The potential exceeds that
allowance throughout. The reflected fraction misses it on the two finest
meshes and at Courant number 0.4. All overshoots are within 0.11. These
comparisons leave the original 24 checks and the absence of a limit for this
row unchanged.

```sh
julia --threads=4 --project=validation validation/25_leroy1982_perp_shock/matched_courant.jl
```

The sweep writes five histories and `25_leroy1982_courant.csv` under
`artifacts/courant`. The summary includes the mean temporal rms and absolute
difference from the published value for every quantity.

## Files

| File | Content |
| --- | --- |
| `25_leroy1982_perp_shock.csv` | all checks |
| `25_leroy1982_averages.csv` | mean, standard error and rms in time of every run |
| `25_leroy1982_<run>_histories.csv` | all eight time histories for each completed setting |
| `25_leroy1982_time_histories.csv` | the Figure 7 quantities from the first seed of Table 1 |

The case is not in the quick set:

```sh
julia --threads=auto --project=validation validation/run_validation.jl --case 25_leroy1982_perp_shock
```
