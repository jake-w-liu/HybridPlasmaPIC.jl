# Case 32 — Magnetic reconnection in a Harris sheet

The `m=1` tearing mode of a periodic double-Harris current sheet, run on the
2-D hybrid engine. The case checks that the tearing mode grows and that a
uniform-field control does not. It then compares the reconnected flux with the
resistivity, hyperresistivity and electron inertia that alone can change it.

## Equilibrium

The reversing field has sheets at `y₁ = L_y/4` and `y₂ = 3L_y/4`:

    B_x(y) = B₀[tanh((y−y₁)/λ) − tanh((y−y₂)/λ) − 1]

Pressure balance `n(y)(Tᵢ+Tₑ) + B_x²/2 = const` uses the Harris density
`n(y) = n_b + n₀[sech²((y−y₁)/λ) + sech²((y−y₂)/λ)]` with `n₀ = B₀²/(2(Tᵢ+Tₑ))`.
The density is carried by per-particle weights, and the electron fluid carries
the sheet current `J = ∇×B`. A divergence-free flux-function seed
`δψ = δ cos(kₓx)[sech²₁ − sech²₂]`, `kₓ = 2π/L_x`, sets `δB_x = ∂_yδψ` and
`δB_y = −∂_xδψ`. The x dependence is a single resolved mode. The y
derivative uses the field solver's periodic Fourier operator on the sampled
profile. The discrete derivatives then commute, including on meshes that
barely resolve either sheet. The seed amplitude and initial `B_y` stay fixed.

## Diagnostic

The mode is followed by the coherent `m=1` power of `B_y`,
`Σ_y |B̂_y(kₓ, y)|²`, taken with an `rfft` along x. The total `B_y` energy is not
used because broadband particle noise dominates it in both the sheet and the
control. `growth` is the peak `m=1` power divided by its initial value. This power also
contains the ideal deformation of the sheet, so it does not measure reconnection.
The comparison now uses the metric name `reconnection_sheet_vs_uniform_m1_power_separation`.
Both runs must complete all 400 samples with finite, defined amplification.

### Discrete curl of the seed

Sampling the analytic y derivative left a nonzero discrete magnetic
divergence. Faraday's law preserved that error. Paired runs on Julia 1.13.5
used the same particles, `δ`, time steps and subcycles for both initializations.
The divergence column gives the maximum absolute value on the initial sheet.
The last column gives the peak power divided by the initial power.

| Grid and duration | y derivative | Maximum divergence | Sheet / uniform amplification |
|---|---|---:|---:|
| 8×32, 300 steps (unit test) | analytic | 9.76e−3 | 18.302 / 1.000 |
| 8×32, 300 steps | Fourier | 1.92e−16 | 10.592 / 1.000 |
| 64×128, 400 steps (growth case) | analytic | 9.23e−6 | 13.04795 / 1.08764 |
| 64×128, 400 steps | Fourier | 1.47e−15 | 13.04672 / 1.08764 |

All six growth checks and all 24 independent decay checks passed. The
nine full nonlinear runs with this seed also passed all 49 flux checks.
The [run record](../../benchmark/measurements/reconnection_2026_12_26/README.md)
includes the settings, checksums and an independent reduction of the histories.

## Independent nonlinear control

A [separate Python and NumPy RK4 integration](independent_nonlinear/METHODS.md)
checks the coupled particle motion, magnetic field and X/O flux on a
16 × 32 grid at time 1.6. All 34 comparisons passed. The final temporal
orders for positions, velocities and fields were 1.9994–2.0031. The two
seeds gave opposite signs of the change in flux. The absolute errors
against the independent integrator were 7.68 × 10⁻⁷ and 1.27 × 10⁻⁷.

### Cost of following the X and O points

Each history owns its Fourier plans and padded interpolation buffers.
After setup the point finder returns only scalars. It allocated zero
bytes on both production grids. The numbers below are the median of
15 alternating warm calls on a shared Core Ultra 7 265K, Julia 1.13.5.
The comparison uses the same fourfold padding and parabolic refinement.

| Cells | Previous median | Reused buffers | Previous bytes per call |
|---|---:|---:|---:|
| 64 × 128 | 12.54 ms | 4.61 ms | 17,048,314 |
| 96 × 192 | 35.85 ms | 17.65 ms | 38,349,578 |

The [paired samples](../../benchmark/measurements/reconnection_2026_12_26/diagnostic_cost.txt) include 48 random comparisons
on odd and even meshes, 11 short histories and four production-size
runs of one or six steps. The samples matched exactly. Subtracting
the one-step allocation from the six-step allocation and dividing
by five gives about 44 kB and 50 kB per additional step, down from
19.33 MB and 43.42 MB. The field and particle updates still account
for most of the elapsed time.

## Independent decay controls

[`force_free.jl`](force_free.jl) tests the same coupled stepper on a field with a known
time evolution. In a periodic square of side `2π/k`, set

    A = a [cos(kx) − s sin(ky)],       B = (∂yA, −∂xA, kA).

Then `J = kB`. Cold ions of unit mass and charge start at rest with unit density.
When the ion velocity stays parallel to the field, the electric field is `E = γ B/k`,
where `γ = (η k² + η_H k⁴)/(1 + d_e² k²)`. Faraday's law gives `B(t) = B(0) exp(−γt)`.
The initial flux `2a` decays at rate `γ`, the magnetic energy at rate `2γ`, and the
electric difference equals `γ` times the flux.

For massless electrons the ions stay at rest. With `s = 1` there is an X point at
`(0, π/(2k))` and an O point half a wavelength away along x. With electron inertia
we set `s = 0`. This helical field has extrema along lines. The ions accelerate
parallel to the field at fixed x and keep their density uniform. Integrating the force
`E − ηJ + η_H∇²J` gives `u_i = d_e² k [exp(−γt) − 1] B(0)`.

The controls use `a = 1/4`, `k = 2`, an 8×8 grid, one CIC ion per node and four field
substeps. Each runs to time one in 32 and 64 steps.

| Control | `η` | `η_H` | `d_e` | Decay rate |
|---|---:|---:|---:|---:|
| Resistive | 1/8 | 0 | 0 | 1/2 |
| Hyperresistive | 0 | 1/64 | 0 | 1/4 |
| Inertial | 1/8 | 1/64 | 1/2 | 3/8 |

Flux, electric difference, magnetic energy and stationary ion velocity each have an
absolute error limit of `1e-8` at every step. For the largest field step `h = 1/128`,
the accumulated exponential remainder of RK4 is bounded by `γ⁵ h⁴/120 < 1e-11`.
The limit allows for roundoff in the field operators. In the inertial run the ion
velocity is compared at its carried half step. The initial half kick contributes
at most `max|u″| dt²/8` and the later midpoint kicks at most `max|u‴| dt²/24`
in the analytic field. Their sum is below `0.005 dt²` for this mode. The limit is
`0.01 dt²`. These exact solutions test the nonideal terms separately from the
nonlinear sheet. The independent nonlinear solver covers a shorter interval
on a smaller grid. A second solution at full duration and resolution is still needed.

## Reconnected flux

With `B_x = ∂_yA` and `B_y = −∂_xA` the flux between the X and the O point is
`Φ = A(X) − A(O)`. The field in the plane vanishes at both points. The electrons have an
isotropic pressure, so Ohm's law leaves `E_z = ηJ_z − η_H∇²J_z + d_e²∇²E_z` there. With
`Δf = f(X) − f(O)` the flux obeys

    dΦ/dt = −ηΔJ_z + η_HΔ(∇²J_z) − d_e²Δ(∇²E_z).

[`flux_law.jl`](flux_law.jl) takes `Φ` from the magnetic field alone and integrates the right
side over the run. The runs use a box of 12.8 by 12.8, `δ = 0.1` and a duration of 16.

| Run | `η` | `η_H` | `d_e` | Changed setting |
|---|---:|---:|---:|---|
| `hyperresistive` | 0 | 0.001 | 0 | 64×128 cells, 64 PCS particles per cell, `dt = 0.01` |
| `twice_hyperresistive` | 0 | 0.002 | 0 | |
| `resistive` | 0.1 | 0.001 | 0 | |
| `twice_resistive` | 0.2 | 0.001 | 0 | |
| `inertial` | 0 | 0.001 | 0.3 | |
| `other_seed` | 0 | 0.001 | 0 | other random numbers |
| `more_particles` | 0 | 0.001 | 0 | 128 particles per cell |
| `half_step` | 0 | 0.001 | 0 | `dt = 0.005` |
| `finer_cells` | 0 | 0.001 | 0 | 96×192 cells, `dt = 0.005` |

**Limits.** They apply to the largest deviation at any time, divided by the largest change of `Φ`:

- The law must hold to 10% in every run. We also integrate `−ΔE_z` independently.
  Its difference from the measured flux change and its difference from the integrated
  right side each have the same 10% limit. Opposite residuals can cancel in the combined law.
- The law without the term that a run is about must miss by at least 20%. The runs therefore
  tell the three mechanisms apart.
- All four repetitions must agree with `hyperresistive` to 20%. The two runs at the
  shorter step must also agree with each other to 20% of the base run's largest change.
  Each comparison uses every shared sample time.
- The energy of particles, field and electron pressure plus the Ohmic and hyperresistive heat may
  drift by at most 10% of the magnetic energy that `hyperresistive` exchanges. The inertial run
  has no energy check, because [the model](../../src/diagnostics/conservation.jl) keeps only the
  leading term of the electron inertia.

The limits of 10% and 20% were set before the first run of this case. The separate
Faraday and Ohm checks and the shorter step use those same limits.

**Why every sheet run in the flux scan has hyperresistivity.** The first design had `η_H = 0` and demanded that the flux
of a run without resistivity stays frozen. That cannot be tested on a grid. The sheet
thins until it is as thin as the cells, and there the grid itself reconnects the flux. With PCS
particles the flux then changed by 0.05 until `t = 8` and by 0.64 until `t = 16` without any
physical term. A hyperresistivity of 0.001 stops the thinning. In a study with
[`benchmark/reconnection_flux.jl`](../../benchmark/reconnection_flux.jl) the law then missed the flux by
at most 0.009, while the flux changed by 0.13 to 0.42.

### Full runs with the discrete curl

On Julia 1.13.5 at `9c095f90`, all 79 checks passed. All 79 also passed
in the [repeat at `f0fb36bc`](../../benchmark/measurements/reconnection_2026_12_26/README.md#repeat-with-reusable-fourier-and-interpolation-storage).
All nine nonlinear histories matched byte for byte while cumulative
allocations fell from 430.58 to 13.96 GB across those histories.

A separate Python
calculation integrated the instantaneous rates from all 17,609 nonlinear
samples and recovered the 49 check results. The largest difference from a
recorded partial integral was `9.59e−16` or less. The [nine rows and history
digests](../../benchmark/measurements/reconnection_2026_12_26/nonlinear.txt)
give the individual results.

| Quantity | Measured | Limit |
|---|---:|---:|
| Largest law error | 3.5755% | ≤10% |
| Largest Faraday error | 0.0837% | ≤10% |
| Largest Ohm error | 3.5772% | ≤10% |
| Smallest error after omitting the designated term | 42.9888% | ≥20% |
| Largest energy drift, massless electrons | 2.8902% | ≤10% |
| Other seed | 9.0391% | ≤20% |
| Double the particles per cell | 4.8454% | ≤20% |
| Half the step | 0.1975% | ≤20% |
| Finer cells and half the step | 5.0272% | ≤20% |
| Finer cells at the same smaller step | 5.0268% | ≤20% |

The difference between seeds was larger than any of the three numerical
refinements. Two seeds do not determine the distribution. The separate
short RK4 comparison above tests the evolution independently. These full
runs use the same fields to measure flux and evaluate Ohm's law.

### Earlier runs with corrected heat and the sampled analytic seed

[All 79 checks](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/51887761946/job/160437270462)
passed at `b890ab7f` in 9,432 s. The decay controls, full growth histories
and all nine nonlinear flux histories passed. The largest discrepancy
in the integrated law was 3.58% of the flux change. Omitting the
designated term gave at least 43.0% to the displayed precision.
Faraday's law differed by at most 0.084%. The largest energy drift
among the eight cases with an energy limit was 2.90% or less.

Halving the step changed the flux history by 0.198%. Changing the
mesh at that smaller step changed it by 5.03%. The second seed differed
by 9.04%. At that revision the independent nonlinear comparison had
yet to be made. The separate tools job at
this revision failed. The [later tools run](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/51909768337/job/160492110165)
passed all 4,388 checks.

### Earlier results

The original 30 checks passed on Julia 1.13.5 at `6490b938` in
[one run](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/51336051499) of 2 hours and 3 minutes. The columns
give the largest error of the law, the same error without the term that the run is about, and
the drift of the energy, each relative to its reference above. That version omitted
Nyquist contributions from the Laplacian used to integrate heat. A first derivative
along y can produce current alternating along x, whose second x derivative contributes
to the heat. The table below retains the earlier calculation.

| Run | Largest change of `Φ` | Law | Law without the term | Energy |
|---|---:|---:|---:|---:|
| `hyperresistive` | 0.222 | 1.8% | 100% | 1.8% |
| `twice_hyperresistive` | 0.211 | 1.5% | 100% | 1.6% |
| `resistive` | 0.135 | 3.6% | 90% | 1.8% |
| `twice_resistive` | 0.181 | 2.5% | 97% | 1.8% |
| `inertial` | 0.453 | 1.1% | 43% | not checked |
| `other_seed` | 0.242 | 2.5% | 100% | 1.7% |
| `more_particles` | 0.230 | 2.0% | 100% | 0.8% |
| `finer_cells` | 0.231 | 2.2% | 100% | 2.5% |

With a resistivity of 0.1 or 0.2 the flux falls, and the resistive term accounts for more than 90%
of the change. The flux of `hyperresistive` differs by at most 9.0% from that with other random numbers, by 4.8% from that
with more particles and by 5.0% from that with finer cells and a shorter step. These
differences measure sensitivity to the choices tested. Two seeds give limited evidence
about the distribution of the flux. The law uses the fields of the same run.

## Threshold (analytic)

    tearing-unstable ⇔ sheet && kₓλ < 1   (Furth-Killeen-Rosenbluth 1963)

With the defaults `λ = 0.5` and `L_x = 25.6`, `kₓλ ≈ 0.123`.

## What is tested

`reconnection_growth(; sheet, λ, B0, Ti, Te, n_b, δ, Nx, Ny, Lx, Ly, nppc, η, dt, nsteps, NB, seed)`:

| Run | Setup | Gate |
|---|---|---|
| sheet | `sheet=true` | `growth ≥ 3` |
| control | `sheet=false` (uniform `B_x = B₀`, no free energy) | `growth ≤ 2` |

The case also checks that `tearing_theory` is true only for the sheet, and that
the sheet/control growth ratio is at least 5. The growth runs use `η=0.005`,
`η_H=0`, `d_e=0`, `Nx=64`, `Ny=128`,
`Lx=Ly=25.6`, `nppc=40`, `dt=0.015`, 400 steps, `NB=4`, `seed=1`. The function
rejects a `dt` above the 2-D whistler CFL limit, `Ly ≤ 4λ`, and `δ = 0`.

`32_magnetic_reconnection_force_free.csv` holds the independent decay checks. Each
`_force_free_<control>_<steps>.csv` file contains the measured and predicted histories.
`32_magnetic_reconnection_flux.csv` holds the checks of the nonlinear flux and
`32_magnetic_reconnection_flux_totals.csv` the changes of flux and energy in every run.

The case is not in the quick set; run it with `--case 32_magnetic_reconnection`.
Unit tests: `test/verification/instability_sweep.jl`.
