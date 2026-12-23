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
`δB_y = −∂_xδψ`.

## Diagnostic

The mode is followed by the coherent `m=1` power of `B_y`,
`Σ_y |B̂_y(kₓ, y)|²`, taken with an `rfft` along x. The total `B_y` energy is not
used because broadband particle noise dominates it in both the sheet and the
control. `growth` is the peak `m=1` power divided by its initial value. This power also
contains the ideal deformation of the sheet, so it does not measure reconnection.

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
| `finer_cells` | 0 | 0.001 | 0 | 96×192 cells, `dt = 0.005` |

**Limits.** They apply to the largest deviation at any time, divided by the largest change of `Φ`:

- The law must hold to 10% in every run.
- The law without the term that a run is about must miss by at least 20%. The runs therefore
  tell the three mechanisms apart.
- The three repetitions must agree with `hyperresistive` to 20%.
- The energy of particles, field and electron pressure plus the Ohmic and hyperresistive heat may
  drift by at most 10% of the magnetic energy that `hyperresistive` exchanges. The inertial run
  has no energy check, because [the model](../../src/diagnostics/conservation.jl) keeps only the
  leading term of the electron inertia.

The limits of 10% and 20% were set before the first run of this case.

**Why every run has hyperresistivity.** The first design had `η_H = 0` and demanded that the flux
of a run without resistivity stays frozen. That cannot be tested on a grid. The sheet
thins until it is as thin as the cells, and there the grid itself reconnects the flux. With PCS
particles the flux then changed by 0.05 until `t = 8` and by 0.64 until `t = 16` without any
physical term. A hyperresistivity of 0.001 stops the thinning. In a study with
[`benchmark/reconnection_flux.jl`](../../benchmark/reconnection_flux.jl) the law then missed the flux by
at most 0.009, while the flux changed by 0.13 to 0.42.

**Results.** All 30 checks passed on Julia 1.13.5 at `6490b938` in
[one run](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/51336051499) of 2 hours and 3 minutes. The columns
give the largest error of the law, the same error without the term that the run is about, and
the drift of the energy, each relative to its reference above.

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
with more particles and by 5.0% from that with finer cells. These differences are the
uncertainty of the flux. The law itself holds closer than that, because it uses the fields of the same run.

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
the sheet/control growth ratio is at least 5. Configuration: `Nx=64`, `Ny=128`,
`Lx=Ly=25.6`, `nppc=40`, `dt=0.015`, 400 steps, `NB=4`, `seed=1`. The function
rejects a `dt` above the 2-D whistler CFL limit, `Ly ≤ 4λ`, and `δ = 0`.

`32_magnetic_reconnection_flux.csv` holds the checks of the flux and
`32_magnetic_reconnection_flux_totals.csv` the changes of flux and energy in every run.

The case is not in the quick set; run it with `--case 32_magnetic_reconnection`.
Unit tests: `test/verification/instability_sweep.jl`.
