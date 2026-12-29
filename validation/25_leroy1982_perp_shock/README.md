# Case 25 — The perpendicular shocks of Leroy et al. (1982)

M. M. Leroy, D. Winske, C. C. Goodrich, C. S. Wu and K. Papadopoulos computed perpendicular shocks
with kinetic ions and fluid electrons (*The structure of perpendicular bow shocks*, J. Geophys.
Res. 87(A7), 5081–5094, [doi:10.1029/JA087iA07p05081](https://doi.org/10.1029/JA087iA07p05081)).
This case compares two boundary treatments with their Tables 1, 2 and 4 and Figure 10.
**Each treatment passes 23 of 24 checks. They miss different measurements.**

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
| Averages | eight seeds, every 0.1 in `1/Ω_ci` |
| Time step | 0.005, and shorter where the resistivity needs it |

The [paper](https://doi.org/10.1029/JA087iA07p05081) gives two sampling intervals.
Figure 7 and its discussion of Table 1 on p. 5086 use 2–9.6 (77 samples here).
We use that interval for Table 2 as well. Section 4c on p. 5088 specifies 2–10.2
for Figure 10. We use these 83 samples for all four Mach numbers, including
the reflected fractions in Table 4. Each `short_table4` file retains the first
77 samples of the same trajectories for comparison with the historical run.

Section 2 on p. 5083 fixes the magnetic field at both ends and allows either a
zero electron pressure gradient or constant pressure at the inlet. Our inlet is
on the right, reversing the paper's x direction. By default, penalties drive
the field toward its prescribed values and the inlet pressure follows the
deposited density as `T_e n^γ`. With `--fixed-states`, the field is fixed at
`B₂` and `B₁` throughout the field update and the inlet pressure stays at
`n₁ T_e = 0.5`. We use the downstream jump pressure less the ion pressure
as the outlet electron pressure. This outlet choice, an electron heat
diffusivity of 0.02 and the field integrator are numerical choices here.

The paper gives the resistivity as `η/4π` in `1/ω_pi`. We measure the largest
field over the field behind the shock, the largest potential
over `m_i V₁²/2e`, and the reflected fraction α. The last one is the flux of the ions that run
against the inflow, averaged over the first `d_i` ahead of the largest potential, over `n₁ V₁`.
Both maxima are sought within 4 `d_i` of the upstream crossing of `(B₁ + B₂)/2`.
The measurement uses the velocity carried by each ion after the drift. The full averaging
interval must fit inside the upstream region.

For each seed the time RMS uses the mean squared deviation of all samples from that
seed's mean. The reported RMS averages those eight results. The standard error uses
the sample deviation of the eight seed means divided by `√8`. Earlier runs used a sample
deviation for the time RMS as well. The published-value checks compare means.

## Limits

The Table 1 limits are its published rms deviations. The Figure 10 caption on
p. 5089 identifies each cross as the time mean and the full bar as twice the
rms deviation. We retain the original page readings for potential and α and add
0.005 to the half-bar lengths for reading uncertainty. Table 2 gives no deviations
and takes those of Table 1 plus half of the last printed digit. The Mach sweep
overshoots remain recorded without a limit.

The run of Table 2 with `η/4π = 3e-6` is recorded without a limit. There a cell spans 38 resistive
lengths `η/V₁`, so the thickness of the ramp comes from the numerical method and not from the
equations.

## Two complete comparisons

Both runs use Julia 1.13.5, one CPU thread, the same eight seeds and the same
limits. The [measurements and independent checks](../../benchmark/measurements/leroy_2026_12_27/README.md)
include every saved time and both failed gates. Each column group gives
means of the overshoot, potential and α.

| Run | Default overshoot | Potential | α | Fixed overshoot | Potential | α |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Table 1, `1.2e-4` | 1.30694 | 0.73156 | 0.13241 | **1.34500** | 0.71818 | 0.13856 |
| Table 2, `3e-5` | 1.43508 | 0.68585 | 0.18110 | 1.48896 | 0.66348 | 0.19319 |
| Table 2, `1e-4` | 1.33259 | 0.72395 | 0.14071 | 1.37340 | 0.70905 | 0.14710 |
| Table 2, `6e-4` | 1.07183 | 0.78731 | 0.07929 | 1.08072 | 0.78305 | 0.08229 |
| Mach 4 | 1.16049 | 0.72606 | 0.05488 | 1.18187 | 0.71413 | 0.05936 |
| Mach 6 | 1.33024 | 0.72368 | 0.14226 | 1.37160 | 0.70928 | 0.14863 |
| Mach 8 | 1.47427 | 0.69868 | 0.21320 | 1.52592 | 0.68261 | 0.21970 |
| Mach 10 | 1.64062 | **0.69746** | 0.26396 | 1.68519 | 0.68589 | 0.26865 |
| Table 2, `3e-6`, no limit | 1.50828 | 0.66631 | 0.20588 | 1.56314 | 0.63995 | 0.22323 |

The bold means fail. With the default boundaries, extending the Mach 10
interval raises the potential from 0.690088 ± 0.001264 to 0.697464 ± 0.001177,
above the limit of `0.657 + 0.038 = 0.695`. The uncertainties here are
standard errors across seeds. Prescribing both boundary states brings this
potential to 0.685891 ± 0.001417. On the separate Table 1 test it raises
the overshoot to 1.344999 ± 0.001961, above `1.26 + 0.06 = 1.32`.
Each run passes 19 of 20 published checks and all four coarse driver checks.
We retain each run in full. The prescribed states follow the paper's boundary
conditions more closely, but neither choice reproduces all the measurements.

In both runs the four Mach sweep overshoots exceed the original Figure 10
readings below. At Mach 8 the text on p. 5088 also quotes 1.35, slightly below
the 1.37 read from the figure. At Mach 6 the longer interval changes the
default overshoot by only −0.00235, too little to explain the difference
between 1.24 in the figure and 1.3 in Table 2.

### Separating the boundary effects

[`boundary_controls.jl`](boundary_controls.jl) changes the field and pressure
conditions separately on the two runs with large potential discrepancies.
The last column gives an independent quadrature of equation (7), using
magnetic and electron pressure differences divided by the mean density on
each edge and the transverse ion drift. It finds its own peak in the same
ramp window without using the computed electric field or its derivative
operator. The two diagnostics share the simulated moments.

| Run | Prescribed values | Mean inlet pressure | Potential | Equation (7) |
| --- | --- | ---: | ---: | ---: |
| Table 2, `3e-6` | Neither | 0.79965 | 0.66631 | 0.67162 |
| | Field | 0.80356 | 0.66593 | 0.67134 |
| | Pressure | 0.50000 | 0.64068 | 0.64561 |
| | Both | 0.50000 | 0.63995 | 0.64497 |
| Mach 10 | Neither | 0.87192 | 0.69746 | 0.69864 |
| | Field | 0.87674 | 0.69863 | 0.69983 |
| | Pressure | 0.50000 | 0.68427 | 0.68522 |
| | Both | 0.50000 | 0.68589 | 0.68684 |

Most of the potential change follows the pressure condition. With both
conditions prescribed, paired differences from the default over eight seeds
are −0.02637 ± 0.00059 at `3e-6` and −0.01157 ± 0.00098 at Mach 10.
At `3e-6`, the electron pressure contribution in equation (7) drops from
0.17234 to 0.12360 while the magnetic and ion terms together rise from
0.49928 to 0.52137. The potential still exceeds 0.55 by 0.08995.
The boundary condition explains part of the discrepancy. The unresolved
resistive layer and remaining difference preclude a claim of agreement.

The fixed-state Table 1 overshoot also stays above 1.32 with half the step
(1.34529), half the cell (1.34075), four times the ions (1.34713), a longer
box (1.33889), zero heat diffusion (1.34573) and five times the diffusivity
(1.33923). At `3e-6`, doubling and halving the cell at the original time
step give potentials of 0.63031 and 0.64078 with prescribed states. The
matched Courant sweep below uses the default boundaries.

### Holding the whole inlet stream fixed

An [eight-seed replay](../../benchmark/measurements/shock_controls_2026_12_29/README.md#the-same-particles-admitted-at-a-steadier-rate)
kept each recorded inlet position, velocity and weight. Spreading
those arrivals more evenly over the run moved the historical Mach 10
potential from 0.697464 to 0.686048. Reflection increased from
0.263956 to 0.280643, above 0.277. The pressure contribution accounted
for −0.008988 of the −0.011981 change in the independent potential
integral. With the fixed boundary states, the Table 1 overshoot still
exceeded 1.32. This experiment uses the total arrival count in advance.
It isolates one source of variation and leaves both original comparisons
unchanged.

## Historical comparison over 2–9.6

[All runs](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/51302417116) used this
package at `0349cc32`, and [all 24 checks pass](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/51311197109) at `90016c0d`. The standard errors of the seeds are below 0.006.
The [repeat at `fa5f623a`](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/51893414926/job/160452568590)
also passed all 24 checks. Those runs used the shorter interval for every row.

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

Published values are in parentheses. In this historical comparison the overshoots were
7% to 13% above the Figure 10 estimates and the potential of the unresolved run
was 0.12 above the published one. A
separate Python program with the same equations gave the same results within 0.02 for three of
the runs, at the Mach numbers 6 and 10. Extra numerical diffusion of the field in that program did not bring the potential
closer to the published value.

Halving the step or the cell, four times the ions, a longer box and another heat diffusion change
the values of Table 1 by at most 0.017, 0.012 and 0.008. The distance over which α is averaged
matters more: α is 0.135 over 0.5 `d_i` and 0.093 over 2 `d_i`.

Four checks in every comparison run `run_perp_shock_leroy` with its default boundaries,
a coarser setup in a box of 200 `d_i`, at the Mach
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

## Recycled particle positions and restart

The two historical runs use `reinjection=:fixed_offset` (placement
version 1). Each returning ion appears `1e-6 Lx` inside its chosen face.
In a cold stream this concentrates the incoming layer and raises the
deposited density at that face. The [uniform-stream control](../../benchmark/measurements/shock_boundary_2026_12_27/README.md#time-left-after-crossing)
measures the one-step excess at speed 10 as 11.10%.

Use `--remaining-drift` to select version 2 for the published cases.
During the Boris drift an ion moves at constant velocity. If it ends
a distance `s` beyond the boundary at normal speed `u`, the replacement
has `s/u` time left to fly at its new velocity. This preserves particle
count and the bath drawing rule. A second crossing in the same drift
rejects the step. Reduce the time step before retrying. The historical
rule remains the default. The four coarse checks keep their original
setup for either choice.

Both rules decide crossings from the opening coordinate and the velocity
after the Boris kick. An ion that lands exactly on a face stays in the box.
An exit that rounds onto the face still triggers the bath draw. For the
remaining drift at the upstream face the code subtracts the time to reach
the face from the drift duration. This avoids losing the unused time
when subtracting two nearly equal coordinates.

With the field and inlet pressure fixed, the remaining-drift run
passes 23 of 24 checks. Table 1 overshoot is 1.344294 ± 0.001856
against the 1.32 upper limit. The Mach 10 potential is 0.684492 and
the reflected fraction is 0.269227. The separate
[inlet replay](../../benchmark/measurements/shock_boundary_2026_12_27/README.md#transplanting-the-arrivals)
shows why extending the downstream box can affect the shock through
the arrival stream even when the upstream distance is unchanged.

A [paired test of Ohmic heating](../../benchmark/measurements/shock_heating_2026_12_27/README.md)
used the mean squared magnetic slopes on the two neighboring edges.
That choice recovered the discrete magnetic loss in a five-node
control. For the same eight shock seeds it lowered the Table 1
overshoot by 0.001595 ± 0.000095 to 1.342699, still above 1.32.
The production heating law and acceptance limits are unchanged.

The [flight and pressure checks](../../benchmark/measurements/shock_flight_2026_12_27/README.md)
also cover finite pressure rates that overflow in the intermediate
fluxes. Repeating the two eight-seed comparisons after these corrections
reproduced all 1,280 observation triples. The Table 1 overshoot still
exceeds the limit.

For a restart, pass the same bath, step options and grid parameters
to the save and load calls. In this example `sh`, `ps` and `bc` are
the shock, particles and random bath from the case driver. A receiver
may use fresh compatible storage. Restoring the carried electric field
and full random stream permits immediate continuation without another
call to `init_shock!`.

```julia
options = (; NB = 2, fixed_states = :both, reinjection = :remaining_drift)
step_leroy_shock!(sh, ps, dt; bc, options...)
save_checkpoint(path, sh, ps, bc; dt, options...)
load_checkpoint!(sh, ps, bc, path; dt, options...)
archive_run(archive, sh, ps, bc; dt, options..., rng_seed = seed + 1000)
load_archive!(sh, ps, bc, archive; dt, options...)
```

These methods support Xoshiro and MersenneTwister with the same Julia
runtime and platform. The file binds the placement version, boundary
choices, substep count and optional fixed step. The driver retains
the elapsed time and observation index. If the step varies, omit
`dt` on both save and load and continue its original sequence.

## Files

| File | Content |
| --- | --- |
| `25_leroy1982_perp_shock.csv` | all checks |
| `25_leroy1982_averages.csv` | mean, standard error and rms in time of every run |
| `25_leroy1982_<run>_histories.csv` | all eight time histories for each completed setting |
| `25_leroy1982_time_histories.csv` | the Figure 7 quantities from the first seed of Table 1 |

This case runs separately from the quick set. The first two commands write
under `artifacts` and `artifacts/fixed`, respectively. Both return a failing
status after writing their measurements when a check fails. The last command
writes the eight control histories and `summary.csv` under
`artifacts/boundary_controls`.

```sh
julia --startup-file=no --threads=1 --project=validation validation/25_leroy1982_perp_shock/run.jl
julia --startup-file=no --threads=1 --project=validation validation/25_leroy1982_perp_shock/run.jl --fixed-states
julia --startup-file=no --threads=1 --project=validation validation/25_leroy1982_perp_shock/boundary_controls.jl
```

This additional command writes the corrected comparison under
`artifacts/remaining_drift/fixed`. Omitting `--fixed-states` keeps the
default field and pressure treatment and writes under `artifacts/remaining_drift`.

```sh
julia --startup-file=no --threads=1 --project=validation validation/25_leroy1982_perp_shock/run.jl --fixed-states --remaining-drift
```
