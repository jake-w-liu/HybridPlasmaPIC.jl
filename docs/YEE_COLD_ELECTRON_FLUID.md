# Finite-mass electrons on a periodic Yee grid

`YeeColdElectronFluid` evolves a nonrelativistic electron fluid and
self-consistent Maxwell fields on a periodic 1D Yee grid (one spatial
dimension, three velocity and field components), with a fixed ion charge
profile and optional kinetic ions. It is a serial CPU Float32/Float64 model. In
normalized units (`ε₀ = 1`, `μ₀ = 1/c²`) the state is electron number density
`n`, momentum density `P = m n u` (one value per node), and staggered `E`, `B`:

```text
∂ₜ n + ∂ₓ(n uₓ) = 0
∂ₜ P + ∂ₓ(uₓ P + pₑ eₓ) = q n E + (q/m) P × B
∂ₜ E = c² curl B − J
∂ₜ B = −curl E
J = (q/m) P + Jᵢ,    ρ = ρfixed + ρᵢ + q n,    q < 0
```

The pressure law is selected at construction: pressureless (default),
barotropic, adiabatic, or ten-moment (which replaces the scalar flux term with
the longitudinal column of a pressure tensor). Without mobile ions, `Jᵢ` and
`ρᵢ` vanish.

Limits: a single-valued fluid velocity cannot represent kinetic multistreaming
(donor mixing combines streams entering one node); fluid speeds must be small
compared with `c`; transport is first-order donor or Rusanov in an operator
split with no higher-order accuracy guarantee. For a quasineutral finite-mass
model with kinetic ions, see
[quasineutral inertial hybrid PIC](QUASINEUTRAL_INERTIAL_HYBRID.md).

Constructor keywords: `ion_charge` (required, nonnegative, one entry per node),
`electron_mass` (required), `electron_charge = -1`, `c = 1`,
`mean_electric_x = 0`, `pressure_coefficient = 0`, `adiabatic_index`,
`electron_conductivity` (`Real` or `NamedTuple`), `electron_heat_flux_cap`,
`electron_heat_flux_limit`, `ten_moment = false`,
`electron_isotropization_rate`, `electron_gyrotropization_rate` (each `Real` or
`NamedTuple`), `mobile_ions`, `ion_shape`. The grid must be periodic.

## Synchronized initialization

Seed positive `model.density`, physical `model.momentum` and transverse fields
(a constant longitudinal `B` is allowed). `init!(model)` requires exact
periodic neutrality, builds the longitudinal edge field whose backward
difference equals `ρ` exactly with mean `mean_electric_x`, and rounds it to grid
precision. All variables are synchronized at time zero; no half-step momentum
is needed.

```julia
using HybridPlasmaPIC

g = YeeGrid((64,), (8.0,); boundaries = (:periodic,))
model = YeeColdElectronFluid(g; ion_charge = ones(64), electron_mass = 0.25)
model.density .= 1.0
model.momentum[2][1] = 0.001
init!(model)

step!(model, 0.02)
balance = yee_cold_electron_diagnostics(model)
```

## Coupled update and admission

Each step is: Boris half-kick with the old fields (node-averaged longitudinal
`E` and transverse `B`), fluid transport, one Yee step driven by the transport
current, and a closing Boris half-kick with the transported density and new
fields. A pure magnetic kick does no electric work.

Pressureless transport uses one velocity per face. With `u = P_half/(m n)`,
face `i` (between nodes `i` and `i+1`) has displacement
`a[i] = h*(u[x,i] + u[x,i+1])/2`, rounded to grid precision. It carries number
flux `M[i] = a[i]*n`, with `n` from the upwind node of `a[i]`. The two nodes also
swap equal amounts of fluid, with `D = h*maximum(abs(u[x]))`:

```text
Z[i] = min(n[i], n[i+1]) * (D - abs(a[i]))² / (4D)
F[i] = (max(M[i],0) + Z[i]) * w[i] - (max(-M[i],0) + Z[i]) * w[i+1]
```

Here `F` is the momentum or kinetic energy flux and `w` is that quantity per
electron. The swap carries no net number or charge. The longitudinal impulse is
`I[x,i] = q*M[i]`; transverse current is the trapezoidal average of the
half-kicked and transported momenta.

The swap makes the velocity diffusion `dx*(u²/U + U)/4`, with
`U = maximum(abs(u[x]))`. Donor mixing alone gives `dx*abs(u)/2`, whose kink at
`u = 0` leaves a density error at the sign change that does not shrink with `dx`.
The flux is first order in `dx`. It adds no diffusion to small waves at rest.

Two strict checks apply at every node:

- `h*abs(u[x,i]) < dx`. The number leaving a node is at most
  `h*maximum(abs(u[x]))*n`, so this keeps density positive.
- The fluid sent through both faces, including swaps, stays below `dx*n[i]`.
  New momentum is then a convex mixture and the mixing loss is nonnegative.
  The amount sent is at most `(5/4)*h*maximum(abs(u[x]))*n[i]`, so
  `h*maximum(abs(u[x])) < (4/5)*dx` is sufficient up to rounding.

The first accepted step fixes `h`. The coupled guard

```text
h² * (4c²/dx² + q²*maximum(n)/m) < 4
```

is checked at the incoming and transported densities. It follows from the
transverse rest-state oscillator with squared frequency `c²k_Yee² + q²n/m`,
`abs(k_Yee) ≤ 2/dx`, and is not a nonlinear, inhomogeneous or magnetized
stability guarantee. `maxwell_cfl(model)` returns the vacuum Maxwell ceiling.
The model requires nearest rounding and gradual underflow, rejects overlapping
operations, and publishes fields, fluid and diagnostics together only after
all checks pass.

## Barotropic pressure

`pressure_coefficient = K > 0` gives `pₑ = K n²` (internal energy `K n²`, sound
speed squared `2Kn/m`). A Rusanov flux advances `U = (n, P)` with physical
flux `(n uₓ, uₓ P + pₑ eₓ)` and dissipation speed `a` = exact `max|uₓ|` plus an
upward bound on the sound speed. `h*a < dx` makes each density update a
positive combination of three nodes. The same signed density flux drives
longitudinal Ampère. An extra guard combines the plasma frequency with the
acoustic envelope `2 max(sound_speed)/dx`.

## Adiabatic pressure

`adiabatic_index = γ > 1` (with `pressure_coefficient = 0`) evolves internal
energy density `e`, seeded strictly positive at every node:

```julia
warm = YeeColdElectronFluid(g; ion_charge = ones(64), electron_mass = 0.25,
                            adiabatic_index = 5/3)
warm.density .= 1.0
warm.internal_energy .= 0.02
warm.internal_energy[1] = 0.03
init!(warm)
step!(warm, 0.02)
```

With `pₑ = (γ-1)e` and `G = e + |P|²/(2mn)`,

```text
∂ₜ G + ∂ₓ(uₓ (G+pₑ)) = q n u ⋅ E
```

Kicks hold `e` fixed; Rusanov transport advances `(n, P, G)` with speed
`max|uₓ| + max sqrt(γ pₑ/(m n))` and `h*a < dx`. `e` is recovered from the exact
candidate before rounding, and nonpositive density or internal energy rejects
the step.

## Ten-moment pressure

`ten_moment = true` (with the scalar pressure options left at their defaults)
evolves a symmetric pressure tensor. Before `init!`, fill
`yee_electron_pressure_tensor(model)`, which holds `(Pxx, Pyy, Pzz, Pxy, Pxz,
Pyz)` per node; each must be strictly positive definite. With centered tensor
`Π` and raw moment `M = Π + p uᵀ`, transport uses

```text
F_n = n uₓ
F_p = uₓ p + Π[:,x]
F_M[a,b] = uₓ M[a,b] + u[a] Π[b,x] + u[b] Π[a,x]
```

with Rusanov speed `max|uₓ| + max sqrt(3 Πxx/(m n))` and `h*a < dx`. Exact and
represented tensors must pass positive principal-minor checks.
[Ten-moment flux and characteristic speeds](https://ammar-hakim.org/_static/files/1013-tenmom-eigsys.pdf)

Each half-kick rotates `Π → R Π Rᵀ` with the same Cayley map as the momentum.
`internal_energy` in diagnostics is the integral of half the trace.
`tensor_rotation_storage` records the represented trace-energy change of the
half-kicks (latest and cumulative).

### Pressure isotropization

`electron_isotropization_rate = ν` adds `∂ₜΠ = ν (tr(Π) I/3 − Π)`, preserving
trace, density and momentum.
[Johnson and Rossmanith, ten-moment closure](https://arxiv.org/abs/1010.0746)
For a half-kick of length `τ`, the deviator retains

```text
r = 1/(1 + x + x²/2),    x = ν τ
Π' = r R Π Rᵀ + (1-r) tr(Π) I/3
```

which is positive definite before rounding. With a positive rate,
`tensor_source_storage` replaces `tensor_rotation_storage`.

A state-dependent rate is
`electron_isotropization_rate = (coefficient = C, maximum_rate = νmax)`
(`maximum_rate` optional): `θ = tr(Π)/(3n)` and `ν = C n/θ^(3/2)`, evaluated as
`ν² = 27 C² n⁵/tr(Π)³` with a downward-rounded root and a separate binary scale,
so the rate stays defined where a native float would overflow. The opening
half-kick uses the carried state; the closing one uses the transported (and
conducted) state. Diagnostics report `electron_isotropization_law`.

### Magnetic-axis pressure relaxation

`electron_gyrotropization_rate = ν` relaxes toward gyrotropy about the local
stored field. At nonzero `B`,

```text
p∥ = Bᵀ Π B / (Bᵀ B),    p⊥ = (tr(Π) − p∥)/2
target = p⊥ I + (p∥ − p⊥) B Bᵀ / (Bᵀ B)
```

using the same retention `r`. Trace and `p∥` are preserved; at an exact magnetic
null the pressure is unchanged. Example: `B` along x and diagonal `(5,4,2)` gives
target `(5,3,3)`. The state-dependent form `(coefficient = C, maximum_rate =
νmax)` uses the same law as isotropization. Diagnostics report
`electron_gyrotropization_law`.

### Simultaneous isotropization and gyrotropization

With both rates positive (each constant or state-dependent), both are evaluated
from the same density and trace. With retentions `βᵢ`, `βg`, magnetic-axis
target `G_B(Π)` and `I₀ = tr(Π) I/3`,

```text
Π′ = βᵢ βg R Π Rᵀ + βᵢ (1-βg) G_B(Π) + (1-βᵢ) I₀
```

The weights are nonnegative and sum to one, so trace and positive definiteness
hold before rounding; the parallel pressure becomes `βᵢ p∥ + (1-βᵢ) tr(Π)/3`.
At a magnetic null only isotropization acts. One `tensor_source_storage`
receipt is recorded per half-kick.

### Tensor heat conduction

`electron_conductivity = κ` with `ten_moment = true` adds an explicit
temperature-tensor gradient closure after transport:

```text
H[i+1/2] = 2 h κ/(3 dx) (Π[i]/n[i] − Π[i+1]/n[i+1])
Π_new[i] = Π[i] + (H[i−1/2] − H[i+1/2])/dx
```

At isotropy half the trace reduces to scalar Fourier heat with the same `κ`.
`4 h κ < 3 dx² min(n)` makes the update of `Π/n` convex, so positive
definiteness and the global component sums are preserved before rounding.
`conduction.last_face_energy` reports the signed half-trace of each face
transfer, with latest and cumulative rounding receipts.
[Temperature gradient closure](https://doi.org/10.1017/S002237781800048X)

### Field-aligned tensor heat

`electron_conductivity = (parallel = κ∥, perpendicular = κ⊥, magnetic_scale =
B₀)` with `0 ≤ κ⊥ ≤ κ∥`, finite `B₀ > 0`, and optional positive
`reference_temperature`, uses the end-of-step candidate field at each face:

```text
κxx = f(θ) (κ⊥ + (κ∥ − κ⊥) (Bx² + B₀²)/(Bx² + By² + Bz² + B₀²))
θ = (tr(Θ[i]) + tr(Θ[i+1]))/6,    Θ = Π/n
f(θ) = min(1, (θ/reference_temperature)^(5/2))      (f = 1 without a reference)
```

The temperature factor uses a downward-rounded square root.
With `a[i+1/2] = 2 h κxx/(3 dx)`, each row requires
`a[i−1/2] + a[i+1/2] < dx n[i]`. Diagnostics add
`conduction.last_face_pressure_transfer` (six components) and
`conduction.last_face_conductivity`. Both conductivities zero disables heat.

### Bounded tensor heat flux

`electron_heat_flux_cap` (finite, positive; requires ten-moment conduction,
scalar or field-aligned) enforces per face

```text
sqrt(3) * norm(H, Frobenius)/(2h) ≤ electron_heat_flux_cap
```

by lowering the face's shared coefficient with a downward-rounded root. The row
condition and positive-definiteness checks still apply.

## Electron heat conduction

`electron_conductivity = κ > 0` with an adiabatic index adds periodic Fourier
heat after Euler transport, with `θ = (γ-1)e*/n*`:

```text
H[i] = dt*κ*(θ[i]-θ[i+1])/dx
e_new[i] = e*[i] + (H[i-1]-H[i])/dx
```

Face and divergence arithmetic is exact with one rounding per node.
`2*dt*κ*(γ-1) < dx^2*minimum(n*)` keeps a positive center weight; the acoustic
limit is checked before and after heat. `conduction.last_face_energy` gives
`H[i]` exactly (positive toward the next node; divide by `last_duration` for
mean face power), and `last_storage_energy` / `cumulative_storage_energy` give
rounding changes, which also enter `transport_storage`.

### Field-aligned scalar heat

Adiabatic electrons also accept the field-aligned conductivity tuple
described for [tensor heat](#field-aligned-tensor-heat). The same projection
uses the completed Yee magnetic field at each face. The optional
temperature factor uses the mean of the two scalar temperatures
`θ = (γ−1)e*/n*`. At zero magnetic field the projected coefficient is the
parallel value times the temperature factor. Equal parallel and
perpendicular conductivities without a reference reduce to constant
conductivity.

With the projected conductivity `κxx[i]`, define
`a[i] = h*(γ−1)*κxx[i]/dx`. Each node requires
`a[i−1] + a[i] < dx*n*[i]`. This makes the heat update a convex combination
of the local and neighboring temperatures at fixed density. The exact face
transfers cancel across the periodic grid. Adiabatic energy remains
strictly positive in storage. `conduction.last_face_classical_conductivity`
reports the projected values from the last accepted step.

### Saturated scalar heat flux

For adiabatic conduction, `electron_heat_flux_limit = α > 0` limits
constant or field-aligned heat flux by the free-streaming flux of the
hotter node `k` at each face:

```text
H_cap[i] = dt*α*pₑ[k]*sqrt(θ[k]/m),    pₑ[k] = (γ-1)*e*[k]
H[i]     = H_cl[i]*H_cap[i]/(H_cap[i] + |H_cl[i]|)
```

`H_cap` uses a downward-rounded root; all other arithmetic is exact. `|H| <
H_cap` always, `H → H_cl` as `α → ∞`, and limiting only lowers each face
coefficient, so the unlimited diffusion bound still guarantees positivity and
exact conservation. `conduction.last_max_cap_fraction_squared` reports the
largest `(H/H_cap)²` of the last step.

## Mobile kinetic ions

Pass a nonempty vector of grid-precision `ParticleSet{1}` populations as
`mobile_ions` with `ion_shape = YeeTriangularCloud(width)`. Charges and masses
are positive, weights nonnegative, centers in `[0, L)`; the cloud half-width is
at most `L/2`. Use `ion_charge = zeros(T, n)` when all positive charge is
kinetic; fluid plus ion charge must be exactly neutral at `init!`.
`yee_fluid_ions(model)` returns detached copies of the populations.

Ions take Boris half-kicks with the same fields and cloud basis used for
deposition; the drift tracks complete periodic windings, and the exact ion
charge change equals minus the backward edge-impulse difference. Ion and fluid
impulses drive one shared Yee step. The rest-mode guard adds
`sum(qᵢ²*w/(mᵢ*dx))`.

## Charge and work diagnostics

`yee_cold_electron_diagnostics(model)` returns energies, charge, `last` and
`cumulative` work entries, and three charge residuals. Before rounding,
`q*(n_new[i]-n_old[i]) + (I[x,i]-I[x,i-1])/dx = 0`. With `R` the represented
value of that left side (`continuity_error`),
`G = (E[x,i]-E[x,i-1])/dx - ρ[i]` (`gauss_error`) and
`S[i] = E_new[x,i] - E_old[x,i] + I[x,i]` (`longitudinal_ampere_error`),

```text
G_new - G_old = -R + (S[i]-S[i-1])/dx
```

Before another step, diagnostics or a restart, the fluid checks the maximum
absolute Gauss residual against its stored value. Reversing one longitudinal
field sample can preserve both total charge and field energy while changing
this residual. The check works with either fixed or mobile ions. The fluid
also checks the clock by repeating the represented additions of the fixed
interval. The [regression tests](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/51875996366/job/160383973971)
at `512d685d` cover both edits and recovery.

Work entries:

- `field_source`: work leaving the field, `dx*sum(I*(E_old+E_new))/2`.
- `lorentz_work`: electric work of the two Boris kicks.
- `transport_loss`: nonnegative kinetic loss from donor mixing.
- `kick_storage`, `transport_storage`: rounding changes, with
  `ΔK = lorentz_work + kick_storage - transport_loss + transport_storage`.
- `field_residual = ΔU + field_source`,
  `force_source_residual = lorentz_work - field_source`,
  `physical_total_change = ΔK + ΔU`. Exact total energy conservation is not
  claimed.

Kinetic and work samples are exact local fractions rounded to 128-bit
significands before summation; totals are returned as rationals. Warm-fluid
policies add `internal_energy`, `internal_change` and `transport_work`, closing
`ΔK + Δinternal = lorentz_work + kick_storage + transport_work +
transport_storage` (adiabatic `transport_work` is zero because face fluxes
cancel). With mobile ions, `ion_kinetic_energy`, `ion_last` and
`ion_cumulative` add ion work and source rounding.

## Persistence

`save_checkpoint` / `load_checkpoint!` and `archive_run(...; rng_seed)` /
`load_archive!` store the synchronized state (time-step phase, density,
momentum, fields, last impulse, work history, and policy-specific state).
`rng_seed` is metadata only; the model is deterministic. Restore requires the
same grid, precision, fixed ion profile, coefficients and mean-field policy,
checks the Gauss and energy receipts, and replays the last source or heat stage
where the schema requires it. Schema 3 is the mobile-ion form of schema 2;
schemas 4–18 each have separate fixed-ion and mobile-ion policy tags.
Pressureless files written before schema 18 (schema 1, or 3 with mobile ions)
used another donor flux and are rejected.

| Schema | Policy |
|---|---|
| 1 | retired pressureless flux, rejected |
| 2 | barotropic |
| 3 | barotropic with mobile ions |
| 4 | adiabatic |
| 5 | adiabatic with scalar heat |
| 6 | ten-moment |
| 7 | ten-moment with constant isotropization |
| 8 | ten-moment with scalar tensor heat |
| 9 | ten-moment with field-aligned tensor heat |
| 10 | state-dependent isotropization (any conductivity) |
| 11 | constant magnetic-axis relaxation |
| 12 | state-dependent magnetic-axis relaxation |
| 13 | combined isotropization and gyrotropization |
| 14 | tensor heat-flux cap |
| 15 | saturated scalar heat (`electron_heat_flux_limit`, limiter `:harmonic_hot_donor_v1`) |
| 16 | adiabatic field-aligned heat with optional temperature dependence |
| 17 | adiabatic field-aligned heat with hot-donor saturation |
| 18 | pressureless, one donor velocity per face |

When several ten-moment options are active, the highest applicable schema is
used (14 over 13 over 12, and so on down to 6).

## Reference campaign

`julia --project=. benchmark/yee_electron_fluid_reference.jl` compares each
closure with references derived from the moment equations: magnetized waves,
compression work on a simple wave, uniform tensor rotation and relaxation,
and a nonlinear cold oscillation. Cold waves at rest and the tensor source
must be second order. Rusanov and donor transport must be first order. In the
oscillation this includes the density at nodes where the velocity changes sign.
`benchmark/aligned_heat_reference.jl` covers field-aligned scalar heat with
and without saturation.

[Run 50445616351](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/50445616351)
passed the whole campaign at `cc50719a`. In the cold oscillation the peak
density error falls from 0.0048 to 0.00062 between 64 and 512 cells, at first
order. Compression is first order in density, velocity, pressure and work, and
its total energy closes to rounding. From 32 to 64 cells the cold waves
converge at order 2.00. Waves with Rusanov transport converge at order 1.01 to
1.02, with errors of 1.3% to 2.4% at 64 cells.

### Mobile-ion waves and tensor heat

[`benchmark/yee_transport_reference.jl`](../benchmark/yee_transport_reference.jl)
adds two cold waves with two kinetic ion species. Each triangular cloud has
half-width `dx`. Its overlaps are `(1,1)/2` on edges and `(1,4,1)/6` on
nodes. The Fourier factors of these stencils enter twice, once in the
electric force and once in the current. The resulting oscillator predicts
fields, fluid momentum, both ion velocities, ion energy and the separate
current work of ions and electrons. A longitudinal wave takes a marker of
each kind through the periodic seam.

The [one-thread run on Julia 1.13.5](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/51876453101/job/160385422292)
at `773795e5` found a maximum discrepancy of `1.25e-7` or less against this
linear discrete solution. Fields and velocities are scaled by the initial
electric amplitude and work by the domain length times its square. Treating
the ions as points gave an electric error of at least `1.83e-4`. The orders
were 1.972 to 2.004 for time refinement at 16 cells and joint refinement
from 16 to 64 cells. For joint refinement the comparison is with the
continuum wave. For time refinement it uses the exact time evolution on
the fixed mesh.

The same run tested `P = I + (p−1) b bᵀ` with `b = (0,1,1)/√2` along the
magnetic field and `p = 1 + cos(2πx)/2`. Only the pressure along the field
varies. The fluid stays at rest, so one scalar Rusanov update followed by
heat transport predicts the entire tensor. The benchmark checks this step
and compares its heat flux and entropy production with the continuum law.
For constant and Spitzer mobility, with and without a cap, the maximum flux
error at 128 cells was below 0.0101% of the classical peak. The relative
entropy error was below 0.0258%. Counting the off-diagonal entry only once
in the cap gave flux errors above 2% on both capped profiles.

## Tests and status

[`test/models/yee_cold_electron_fluid.jl`](../test/models/yee_cold_electron_fluid.jl)
takes two steps with every policy in the table above and compares the fluid,
fields, ions, heat and work entries with a second evaluation in rational
numbers. It also covers a uniform plasma oscillation, restart of every policy,
and refused models and steps. Status is tracked in
[package status](OPENCODE_PACKAGE_STATUS.md).
