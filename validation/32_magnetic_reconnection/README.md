# Case 32 — Magnetic reconnection in a Harris sheet

The `m=1` tearing mode of a periodic double-Harris current sheet, run on the
2-D hybrid engine. The case checks that the tearing mode grows and that a
uniform-field control does not. It then compares the reconnected flux with the
resistivity and electron inertia that alone can change it.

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
isotropic pressure, so Ohm's law leaves `E_z = ηJ_z + d_e²∇²E_z` there, and

    dΦ/dt = −η[J_z(X) − J_z(O)] − d_e²[∇²E_z(X) − ∇²E_z(O)].

[`flux_law.jl`](flux_law.jl) takes `Φ` from the magnetic field alone and integrates the right
side over the run. The runs use a box of 12.8 by 12.8, `δ = 0.1` and a duration of 8.

| Run | `η` | `d_e` | Changed setting |
|---|---:|---:|---|
| `resistive` | 0.01 | 0 | 64×128 cells, 64 particles per cell, `dt = 0.01` |
| `twice_resistive` | 0.02 | 0 | |
| `ideal` | 0 | 0 | |
| `inertial` | 0 | 0.3 | |
| `resistive_seed` | 0.01 | 0 | other random numbers |
| `resistive_particles` | 0.01 | 0 | 128 particles per cell |
| `resistive_cells` | 0.01 | 0 | 96×192 cells, `dt = 0.005` |

The limits were set before the first run. They apply to the largest deviation at any time,
divided by the largest change of `Φ`: 10% for the law in every run except `ideal`, and 20% for
the three repetitions. The flux of `ideal` may change by at most 10% of the change in
`resistive`. The energy of particles, field and electron pressure plus the Ohmic heat may drift by
at most 10% of the magnetic energy that `resistive` exchanges. The inertial run has no energy
check, because [the model](../../src/diagnostics/conservation.jl) keeps only the leading term of the
electron inertia.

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
