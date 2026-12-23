# Evolving gyrotropic electron pressure

`EvolvingCGLElectrons(minimum_B = 1e-12)` advances both principal electron
pressures, `p_perp` and `p_parallel`, on the serial periodic `HybridStepper`.
The algebraic `CGLElectrons` closure is unchanged and remains available.

```julia
physics = HybridModel(EvolvingCGLElectrons(1e-6))
st = HybridStepper(grid, physics, CIC(), sum(nparticles, ions))
st.fields.B[3] .= 1
pressure = gyrotropic_electron_pressures(st)
pressure.perpendicular .= 0.1
pressure.parallel .= 0.15
init!(st, ions)
step!(st, ions, dt; NB = 2)
report = gyrotropic_electron_diagnostics(st)
```

Requirements:

- Float32 or Float64 grid, 1D–3D, three components of B and velocity.
- Ideal massless electrons: `η = ηH = de2 = 0`.
- Midpoint density at least `nfloor` everywhere (the floor never activates).
- Both pressures finite and strictly positive.
- `|B| ≥ minimum_B` at every grid point, checked on the exact squared
  magnitude of the stored components. A zero field has no direction for the
  gyrotropic strain, even if the two pressures are equal.
- A scalar `ParticleSet` must have unit charge; use an ordered species
  collection for other positive charges.

`gyrotropic_electron_pressures(st)` returns the stored arrays
`(perpendicular, parallel)`; they keep their identity through stepping and
restart.

## Field and pressure stages

At every RK4 stage the pressure tensor is built from the stage magnetic
direction and the trial pressures:

```text
b   = B / |B|
P   = p_perp I + (p_parallel − p_perp) b b
u_e = u_i − J/n
A   = Σ_ij b_i b_j ∂_j u_e,i
E   = −u_i × B + (J × B)/n − div(P)/n
```

`div(P)` uses the periodic Fourier divergence. The carried Ohm field, the
predictor and every Faraday stage use the same tensor force. Ion moments stay
at the midpoint during magnetic and pressure subcycling.

The pressures follow the gyrotropic, heat-flux-free projection of the pressure
moment equation:

```text
∂_t p_perp     = −div(u_e p_perp)     − p_perp (div u_e − A)
∂_t p_parallel = −div(u_e p_parallel) − 2 p_parallel A
```

Under isotropic compression (`A = div(u_e)/3`) equal pressures follow the
scalar `γ = 5/3` law; anisotropic strain drives them apart. The model evolves
these moments directly rather than the double-adiabatic invariants, because
the tensor term in Ohm's law can have a curl.

Both pressures and B share the magnetic subinterval and RK4 coefficients.
Non-finite fluxes, derivatives or rates reject the step, as does any
nonpositive intermediate pressure or a field below `minimum_B`. A rejected step
restores pressures, fields, particles and clocks. Pressure is never clipped,
and the scheme has no nonlinear stability guarantee.

## Work diagnostics

`gyrotropic_electron_diagnostics(st)` returns the exact internal energy
`∫ (p_perp + p_parallel/2)` and a `history` with `last` and `cumulative`
receipts:

| Receipt field | Meaning |
| --- | --- |
| `pressure_energy_change` | actual internal-energy change |
| `strain_work` | strain contraction `−P:∇u_e`, each cell to about 100 bits |
| `represented_stress_work` | strain with the rounded stored tensor |
| `force_work` | work of the represented `u_e · div(P)` |
| `pressure_rate_work` | quadrature of the represented pressure rate |
| `rk_defect` | signed RK defect |

It also reports `last_stress_rounding_defect`, `last_force_duality_defect` and
`last_pressure_spatial_defect`, the differences that separate tensor rounding,
discrete strain/divergence duality and pressure-advection effects. Receipts
cover the frozen-moment field stages only; ion kinetic energy lives at a
different time level, so they do not show conservation of the full step.

## Restart

Raw checkpoints and checksummed archives save both pressure arrays, the policy
tag `:stored_pressure_pair_projected_moment_rk4_v1` and the pressure-work
history, with the usual hybrid B, carried E, particles and clocks. Restore
validates the positive pressure pair, the field-magnitude bound and the stored
energy history before publishing. Scalar and algebraic CGL payloads keep their
meaning.

## Scope

- The serial model above. The native-pencil MPI extension also supports this
  closure; see
  [DISTRIBUTED_HYBRID_IMPLEMENTATION.md](DISTRIBUTED_HYBRID_IMPLEMENTATION.md).
  The `HybridStepper` MPI wrapper rejects it.
- `CollisionalHybridStepper` accepts only algebraic `CGLElectrons`, not this
  closure.
- Not modelled: nongyrotropic tensors, electron inertia, heat flux,
  collisional isotropization, weak-field (`|B| < minimum_B`) regions, GPU
  execution.
- `test/integrators/extrapolated_leapfrog_waves.jl` (explicit) and
  `test/models/implicit_hybrid.jl` (implicit) compare the field, both pressures
  and the energy ledger with plain matrix equations.
