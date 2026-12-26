# Flux-limited electron conduction

This page covers the spectral (Fourier) heat-conduction closures for stored
scalar electron pressure:

| Closure | Conductivity | Limiter | Checkpoint policy |
| --- | --- | --- | --- |
| `FieldAlignedConductingElectrons` | constant field-aligned tensor | none | 3 |
| `FluxLimitedConductingElectrons` | isotropic, constant or Spitzer | harmonic | 4 |
| `FieldAlignedFluxLimitedConductingElectrons` | constant field-aligned tensor | harmonic | 5 |
| `FieldAlignedSpitzerConductingElectrons` | Spitzer-scaled field-aligned tensor | harmonic | 6 |

The unlimited isotropic `ConductingElectrons` closure (policy 2) is described in
[EVOLVING_ELECTRONS.md](EVOLVING_ELECTRONS.md). Pressure states with cold cells
next to warm cells need the face-based closures in
[FACE_FLUX_LIMITED_ELECTRON_CONDUCTION.md](FACE_FLUX_LIMITED_ELECTRON_CONDUCTION.md).

The table and explicit restart rules below refer to `HybridStepper`. All
four closures also support [implicit midpoint](IMPLICIT_HYBRID.md#electron-heat-conduction)
on periodic CPU grids with CIC and `ηH = de2 = 0`. That solver evaluates the
source at each trial midpoint and has separate checkpoint schemas 27–42.

## Explicit solver scope

All four closures run on the serial periodic CPU `HybridStepper` and use its
joint magnetic-field and pressure RK4 stages:

- Float32 or Float64 `FourierGrid`, 1D–3D, NGP/CIC/TSC.
- One unit-charge `ParticleSet`, or an ordered collection of positive ions.
- Constant `η, ηH ≥ 0` with `de2 = 0`, as for scalar transport.
- Seed finite `st.fields.pe` and `st.fields.B` before `init!`.

Each coefficient must be finite and nonnegative, and a nonzero value must not
round to zero at grid precision. `γ` must stay greater than one at grid
precision. The conductive source uses the original stored pressure/density
quotient `Θ = pe/n` at each stage, with the frozen midpoint density.

`CollisionalHybridStepper` accepts all four closures; ion–ion scattering leaves
`pe` unchanged. Optional `electron_ion = ElectronIonThermalExchange(...)`
requires grid `γ = 5/3` and, for the flux-limited closures, the same electron
mass as the closure. See [COLLISIONAL_HYBRID.md](COLLISIONAL_HYBRID.md) and
[ELECTRON_ION_THERMAL_EXCHANGE.md](ELECTRON_ION_THERMAL_EXCHANGE.md).

## Unlimited field-aligned tensor (policy 3)

```julia
closure = FieldAlignedConductingElectrons(5 / 3; κ_parallel = 0.02, κ_perpendicular = 0.0)
```

`κ_perpendicular` defaults to 0. At every RK stage the conductivity tensor is

```text
A = κ_perpendicular I + (κ_parallel − κ_perpendicular) B Bᵀ / (B·B)
```

using all three components of the stage magnetic field, also in 1D and 2D.
Unequal coefficients require nonzero B at every cell, stage and completed
endpoint; there is no direction floor and no isotropic fallback. Equal
coefficients reduce to the isotropic `ConductingElectrons` operator and allow
B = 0. Two zero coefficients reduce to plain transport.

With the real odd Fourier derivative `D` and the positive Nyquist projector
`N_d` on each even axis (zero on odd axes), the heat operator is

```text
L_A Θ   = Σ_d D_d (Σ_j A_dj D_j Θ) − Σ_d N_d (A_dd N_d Θ)
Fp_heat = s L_A Θ,      s = γ − 1 at grid precision
<Θ, L_A Θ> = −Σ_cells [(DΘ)ᵀ A (DΘ) + Σ_d A_dd (N_d Θ)²] ≤ 0
```

Only diagonal Nyquist terms are used; this is a chosen discretization, not a
unique continuum extension. The identity holds for exact transforms; FFT and
preparation rounding appear as the diagnostic `adjoint_defect`. Advection,
compression, Ohmic and hyperresistive heating and conduction are summed and the
complete pressure rate is rounded once. Every RK pressure must be nonnegative;
there is no clipping.

## Isotropic flux limiting (policy 4)

```julia
closure = FluxLimitedConductingElectrons(
    5 / 3;
    kappa = 0.01,
    electron_mass = 1 / 1836,
    conductivity = :constant,      # or :spitzer
    reference_temperature = 1,     # used by :spitzer
)
model = HybridModel(closure)
```

`alpha` defaults to `0.4*sqrt(2/pi)`, evaluated in Float64 before conversion.
Use `FluxLimitedConductingElectrons{Float32}(...)` for Float32 coefficient
storage. Electron mass is in reference ion-mass units; heat flux is in reference
pressure times Alfvén speed. The model is

```text
κ(Θ)  = kappa                                  (:constant)
κ(Θ)  = kappa (Θ / reference_temperature)^(5/2) (:spitzer)
q_sat = alpha pe sqrt(Θ / electron_mass)
q     = −κ(Θ) ∇Θ / (1 + κ(Θ) |∇Θ| / q_sat)
```

The saturation level follows
[Cowie and McKee (1977), Eq. 7](https://adsabs.harvard.edu/pdf/1977ApJ...211..135C);
the harmonic transition and Spitzer exponent follow
[Orlando et al. (2005), Eqs. 2–4](https://www.pas.rochester.edu/~shuleli/0706/orlando2005.pdf).

### Fourier stages

The represented gradient is `(DΘ, NΘ)` and one mobility `a` is shared by the
whole vector. With `q = −a (DΘ, NΘ)` the source is
`H = −Σ_d D_d q_Dd + Σ_d N_d q_Nd`, and the pressure rate is `s H`. Both
operators annihilate constants, and subtracting the mean over all cells gives
`Σ H = 0`. One complex transform per axis serves both `D` and `N`.

Each component of the flux is rounded once from the original pressure and
density. The ratio `|q_cl|/q_sat` is rounded up and enlarged by a few units in
the last place first. The rounded flux therefore never exceeds its cap, however
large the conductivity is.

Each stage also checks the projected entropy rate at frozen density,
`V s/(γ−1) Σ H/Θ` (cell volume `V`), and rejects a negative value. This gate
covers the conductive source only, not the full RK step.

Admission rules:

- Active nonuniform conduction requires strictly positive pressure.
- A constant `Θ`, including a wholly cold state, gives exactly zero heat.
- A mixture of cold and warm cells rejects.
- `kappa = 0` uses plain transport and computes no temperature or flux.

## Constant field-aligned conductivity

```julia
closure = FieldAlignedFluxLimitedConductingElectrons(
    5 / 3;
    κ_parallel = 0.02,
    κ_perpendicular = 0.005,   # default 0
    electron_mass = 1 / 1836,
)
```

The tensor `A` and the nonzero-B rule are those of policy 3; equal coefficients
use the isotropic constant limiter and allow B = 0. With `P = A G_D` (the odd
gradient padded to three components) and `P_N,d = A_dd N_d Θ`, one harmonic
factor scales every channel:

```text
ℓ   = 1 / (1 + sqrt((|P|² + |P_N|²) / q_sat²))
q_D = −ℓ P,    q_N = −ℓ P_N
```

An out-of-plane flux component has no divergence for D < 3 but still counts
toward the cap. For exact transforms `Σ Θ H ≤ 0` because `A` is positive
semidefinite.

## Field-aligned Spitzer conductivity

```julia
closure = FieldAlignedSpitzerConductingElectrons(
    5 / 3;
    κ_parallel = 0.02,
    electron_mass = 1 / 1836,
    reference_temperature = 1,
)
```

`κ_parallel` and `κ_perpendicular` (default 0) are conductivities at
`reference_temperature`. The local tensor is `A(Θ) = σ A_ref` with
`σ = (Θ/reference_temperature)^(5/2)`, so a nonzero `κ_perpendicular` gives a
fixed anisotropy ratio. With reference channels `P = A_ref G_D` and
`P_N,d = A_ref,dd N_d Θ`:

```text
m   = σ / (1 + sqrt(σ² (|P|² + |P_N|²) / q_sat²))
q_D = −m P,    q_N = −m P_N
```

Equal reference coefficients select the isotropic Spitzer path and need no
field direction. Unequal coefficients require finite nonzero B even for a
constant or wholly cold temperature. The perpendicular conductivity is not
derived from field strength or collision frequency.

## Timestep

`recommended_dt(st; NB, safety, d_i, Ω_ci)` adds the frozen pure-conduction
RK4 limit to the magnetic limit, using `nfloor` and, for field-aligned
closures, `max(κ_parallel, κ_perpendicular)`. Spitzer closures evaluate the
conductivity at the current maximum pressure. Each RK stage repeats the check
with the actual density and temperature. The coupled nonlinear step can still
reject a recommended `dt`; this bound does not establish positivity or accuracy.

## Diagnostics and restart

`electron_conduction_diagnostics(st, species)` deposits fresh density at the
current positions and evaluates the conductive source without changing state.
It returns rational integrals, in which a term with a divisor has about 100 bits:

- `internal_energy_rate`, `variance_rate = <Θ, Fp_heat>`,
  `channel_dissipation` and `adjoint_defect = variance_rate + s·channel_dissipation`.
- Flux-limited closures add `entropy_domain`, `entropy_target`, entropy defect
  terms and `max_constitutive_cap_fraction_squared` /
  `max_prepared_cap_fraction_squared`.

The report describes the current snapshot, not a completed RK stage.

Raw checkpoints and archives save the closure parameters, `pe`, the carried
ion force `E_force`, E, B, phase and clock, plus policy tags for the operator,
preparation, saturation, field direction and (policy 6) temperature law.
Restore validates the tags and the incoming B against the saved coefficients,
and rebuilds scratch arrays. A matching concrete closure type can restore
active saved coefficients into a zero-conductivity instance.

## Tests and limits

Tests: `test/integrators/extrapolated_leapfrog.jl` compares the steps, the
diagnostics and the restarts of every closure with a reduced equation.
`test/integrators/extrapolated_leapfrog_waves.jl` compares a two-dimensional
plasma with plain matrix equations.

`julia --project=. benchmark/aligned_heat_reference.jl` compares the entropy
production of the constant and Spitzer field-aligned closures with exact
integrals on a periodic line. It passed at `4c40de80` in
[run 50443739132](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/50443739132).

`test/electrons/spectral_conduction.jl` compares the heat of every closure with
derivative matrices and checks the cap at extreme conductivities.

The [Cartesian NVIDIA implementation](CUDA_CARTESIAN_HYBRID.md#harmonic-heat-flux)
supports all four spectral closures in D1–3 with Float32 and Float64.
The reference coefficients are spatially constant and boundaries periodic.
The distributed hybrid
supports [one of them](DISTRIBUTED_HYBRID_IMPLEMENTATION.md#harmonic-field-aligned-heat-cap).
