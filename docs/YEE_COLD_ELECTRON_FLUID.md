# Finite-mass electrons on a periodic Yee grid

`YeeColdElectronFluid` evolves nonrelativistic electrons and self-consistent
Maxwell fields with a fixed charge profile and optional kinetic ions. In normalized
units with `ε₀ = 1` and `μ₀ = 1/c²`, its variables are electron number density
`n`, momentum density `P = m n u`, and staggered fields `E` and `B`. The
stored density and momentum have one degree of freedom at each periodic Yee
node. The model advances the following system in one spatial dimension with
all three components of momentum and both fields. The default is pressureless.
The barotropic law derives pressure from density. The adiabatic law evolves
internal energy and recovers pressure from it. The ten-moment law evolves
a symmetric pressure tensor and replaces the scalar flux term below with its
longitudinal column.

```text
∂ₜ n + ∂ₓ(n uₓ) = 0
∂ₜ P + ∂ₓ(uₓ P + pₑ eₓ) = q n E + (q/m) P × B
∂ₜ E = c² curl B − J
∂ₜ B = −curl E
J = (q/m) P + Jᵢ,    ρ = ρfixed + ρᵢ + q n,    q < 0
```

The constructor takes an immutable copy of the nonnegative fixed
`ion_charge` density. With no mobile ions, `Jᵢ` and `ρᵢ` vanish.
This is a standalone CPU Float32/Float64 fluid-Maxwell model.
For a finite-mass quasineutral model with kinetic ions, see
[quasineutral inertial hybrid PIC](QUASINEUTRAL_INERTIAL_HYBRID.md).
Collisional thermal sources, relativistic inertia and higher-dimensional
transport remain open in the Maxwell model.
The pressureless single-fluid state describes single-valued velocity and uses
donor mixing where different velocities enter the same node. It cannot resolve
kinetic multistreaming. The nonrelativistic equations apply at fluid speeds
small compared with `c`.

## Synchronized initialization

The caller seeds positive `model.density`, physical `model.momentum`, and
transverse fields. A constant longitudinal magnetic field may also be seeded.
`init!(model)` requires periodic neutrality in the exact values represented by
the stored density and ion profiles. It constructs an edge field whose backward
difference is `ρ` in exact arithmetic, sets its mean to `mean_electric_x`, then
rounds each field sample to the grid precision. The Gauss residual reports the
effect of that final rounding. Density, momentum and all E/B components are at
time zero after initialization. No half-step momentum needs to be supplied or
persisted.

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

The first Boris half kick uses the old synchronized fields and density.
Longitudinal E and transverse B are averaged from the adjacent edges to each
node. Transverse E and longitudinal B already live on nodes. With density held
fixed, each kick integrates the electric force on physical momentum and the
magnetic rotation. A pure magnetic kick has zero electric work.

For step `h`, define the signed donor amount `A[i] = h*P_half[x,i]/m`. Face
`i` is between nodes `i` and `i+1`, with periodic indices. Its integrated
number flux is `M[i] = max(A[i],0) + min(A[i+1],0)`. Momentum flux uses the
same two donor amounts, each multiplied by its donor value of `P_half/n`.
Density and momentum are advanced by subtracting the backward difference of
their corresponding face fluxes. The strict `abs(A[i]) < dx*n[i]` bound keeps
a positive packet at every node. The represented candidate density must remain
strictly positive.

The electric step uses longitudinal impulse `I[x,i] = q*M[i]` rounded to the
field precision. The nodal transverse components use the trapezoidal current
from the half-kicked and transported momenta over the same interval. The actual
impulse drives the shared Yee magnetic-half, electric-full, magnetic-half step.
The second Boris half kick uses the transported density and new synchronized
fields. The donor transport is first-order. The full split carries no
higher-order accuracy guarantee.

The first accepted step fixes the represented `h`. The strict coupled guard is
`h² * (4c²/dx² + q²*maximum(n)/m) < 4` at the incoming and transported
densities. About an unmagnetized uniform rest state, the magnetic and momentum
half kicks combine in the transverse E oscillator with squared frequency
`c²*k_Yee² + q²*n/m`, where `abs(k_Yee) ≤ 2/dx`. The guard uses this envelope
and a separate moving donor constraint. `maxwell_cfl(model)` returns the
vacuum Maxwell ceiling. It supplies no nonlinear,
inhomogeneous or magnetized stability guarantee. The step also checks finite
storage and advancing time before committing fields, fluid, impulse and
diagnostics together. The model requires nearest rounding, gradual underflow,
and rejects overlapping model operations.

## Barotropic pressure

Set `pressure_coefficient=K` with `K>0` to use `pₑ=K n²`. Only the
longitudinal momentum flux receives the pressure term. The pressure law
implies internal energy density `K n²` and sound speed squared `2 K n/m`.
The electron equation remains barotropic, with no independent temperature
variable or heat source.

After the first Lorentz half-kick, a Rusanov flux advances the conserved
vector `U=(n,P)`. For each periodic face it uses the two physical fluxes
`(n*uₓ, uₓ*P + pₑ*eₓ)` and subtracts `a*(U_right-U_left)` from their sum
before multiplying by `h/2`. The constant stage speed `a` is the exact
maximum of `abs(uₓ)` plus an upward bound on the maximum sound speed.
With `h*a < dx`, each exact density update is a positive combination of
the current node and the two neighbors. An unresolved positive density in
grid precision rejects the step. The same signed density flux, including
its numerical diffusion, drives longitudinal Ampère.

An additional step guard compares the plasma frequency and the acoustic
envelope `2 max(sound_speed)/dx` at the incoming and transported densities.
This guard complements the transverse Yee/plasma envelope and the Rusanov
transport bound. Coupled wave stability and dispersion remain to be measured.

## Adiabatic pressure

Set `adiabatic_index=γ` with a represented `γ>1` and leave
`pressure_coefficient` at zero. Seed strictly positive internal-energy
density at each node. Using the grid from the initialization example,

```julia
warm = YeeColdElectronFluid(g; ion_charge = ones(64), electron_mass = 0.25,
                            adiabatic_index = 5/3)
warm.density .= 1.0
warm.internal_energy .= 0.02
warm.internal_energy[1] = 0.03
init!(warm)
step!(warm, 0.02)
```

The ideal-gas law is `pₑ=(γ-1)e`, where `e` is the internal-energy density.
The total material-energy density is `G=e+|P|²/(2 m n)`. In the normalized
equations it obeys

```text
∂ₜ G + ∂ₓ(uₓ (G+pₑ)) = q n u ⋅ E
```

Each Boris kick holds `e` fixed and supplies electric work through the change
in bulk momentum. Between kicks the Rusanov update uses `(n,P,G)` and the
energy flux `uₓ(G+pₑ)`. Pressure acts on longitudinal momentum and exchanges
energy between bulk and internal reservoirs. The transport flux through each
face appears with opposite signs in its two adjacent nodes, so the unrounded
material-energy sum is unchanged in this stage. This update can evolve
independent temperature profiles. The Rusanov flux adds numerical diffusion.

The transport speed bounds `max(abs(uₓ)) + max(sqrt(γ pₑ/(m n)))` with an
upward acoustic bound. Under the strict `h*a < dx` condition, the exact
Euler row is a convex combination of the center state and two admissible
flux-shifted neighbor states. The update recovers `e` from the exact
candidate before rounding density, momentum and internal energy separately.
This avoids subtracting independently rounded bulk energy from the total to
recover a small positive internal reservoir. Unrepresentable or nonpositive
candidate density or internal energy rejects the step. The combined
plasma/acoustic guard uses the incoming and transported maxima. The shared
number flux still supplies longitudinal Ampère, including with mobile ions.

## Ten-moment pressure

Set `ten_moment=true` and use the default scalar pressure options. Before
`init!`, fill the arrays returned by `yee_electron_pressure_tensor(model)`. They hold
`(Pxx, Pyy, Pzz, Pxy, Pxz, Pyz)` at the Yee nodes. For instance, a positive
isotropic initial pressure has equal positive diagonal components and zero
off-diagonal components. Each node must have a strictly positive-definite
tensor. Treat the components as read-only between accepted steps.

Let `p = m n u` be momentum density, `Π` the centered pressure tensor and
`M = Π + p uᵀ` the raw mass moment. The conservative transport stage has zero centered heat flux. Its
variables are `(n, p, M)` and their x fluxes are

```text
F_n = n uₓ
F_p = uₓ p + Π[:,x]
F_M[a,b] = uₓ M[a,b] + u[a] Π[b,x] + u[b] Π[a,x]
```

These fluxes include transverse pressure forces. The Rusanov speed is bounded
upward by using an upward square root in
`max(abs(uₓ)) + max(sqrt(3 Πxx/(m n)))`. The step requires the product of this
speed and the timestep to be strictly smaller than the node spacing. The
same face number flux supplies longitudinal Ampère, including when kinetic
ions are active. The centered tensor is recovered from the exact candidate
raw moment and bulk velocity before rounding. The model rejects a candidate
if either the exact tensor or the represented tensor fails the positive
principal-minor checks. The combined acoustic and plasma limit covers the
entering, first-kicked, advected, heated when active, and final represented states.
[Ten-moment flux and characteristic speeds](https://ammar-hakim.org/_static/files/1013-tenmom-eigsys.pdf)

Each Lorentz half-kick rotates the centered tensor as `R Π Rᵀ`, using the
same magnetic Cayley map as the bulk momentum. The electric force acts on the
bulk mean. The unrounded rotation preserves the trace, and the unrounded
transport preserves the periodic sum of the raw trace. The diagnostic
`internal_energy` is the integral of half the stored pressure trace.
`tensor_rotation_storage` records the represented trace-energy changes
for the two half-kicks, both for the latest step and cumulatively. Those
changes are included in the existing kick-storage ledger.

### Pressure isotropization

Set `electron_isotropization_rate=ν` with `ten_moment=true` to include
the constant local source `∂ₜΠ = ν (tr(Π) I/3 − Π)`. The default rate
is zero. The rate is in inverse simulation time units. This closure
changes the shape of the electron pressure tensor while preserving
its trace, density and bulk momentum.
[Johnson and Rossmanith, ten-moment closure](https://arxiv.org/abs/1010.0746)

For a half-kick of duration `τ`, the source retains a fraction
`r = 1/(1 + x + x²/2)` of the deviator, with `x = ν τ`. This rational
approximation to `exp(-x)` agrees with it through the quadratic term,
remains positive for finite nonnegative `x`, and tends to zero as
`x` grows. The isotropic mean and the magnetic rotation commute, so
the map stores `r R Π Rᵀ + (1-r) tr(Π) I/3` with one rounding per
component. This convex combination preserves positive definiteness and
does not decrease the determinant before rounding. The usual
represented positive-definiteness checks still apply. Bulk Lorentz
work and ion motion retain their existing updates.

With a positive rate, `tensor_source_storage` reports the represented
trace-energy changes for the combined magnetic and relaxation
half-kicks. Their sum enters the kick-storage ledger once. With zero
rate the diagnostic uses `tensor_rotation_storage`.

For a positive state-dependent rate, set
`electron_isotropization_rate=(coefficient=C, maximum_rate=νmax)`. The optional
maximum is a positive finite rate. At each node, the model uses
`θ = tr(Π)/(3n)` and `ν = C*n/θ^(3/2)` in simulation units. The opening
half-kick uses the carried density and pressure. The closing half-kick uses
the transported density and pressure after any configured tensor conduction.
The local source fixes density and the exact pressure trace, so the rate is
constant during each local half-kick. Transport and heat can change the rate
between the two half-kicks.

Both configuration parameters must remain positive at grid precision.
The solver forms `ν² = 27*C²*n⁵/tr(Π)³` from the represented operands, checks
the optional cap against that value and evaluates the square root with a
grid-precision mantissa rounded downward and a separate exact binary scale.
This keeps the positive source defined when the full rate would overflow
or underflow a native float. The same rational retention and SPD checks
apply. The model reports the configured `electron_isotropization_law`
alongside `tensor_source_storage`. This is a normalized relaxation closure.
The coefficient sets its strength, with no additional ion energy exchange.

### Magnetic-axis pressure relaxation

With `ten_moment=true`, use `electron_gyrotropization_rate=ν` to relax
toward gyrotropy about the local stored magnetic field. A zero
isotropization rate selects magnetic-axis relaxation alone. At nonzero `B`, the target keeps the parallel pressure
`p∥ = Bᵀ Π B / (Bᵀ B)` and sets perpendicular pressure to
`p⊥ = (tr(Π) − p∥)/2`. The tensor target is
`p⊥ I + (p∥ − p⊥) B Bᵀ / (Bᵀ B)`. Exact arithmetic uses the original
represented field with no square root or normalization rounding.

The same positive factor `r` retains the fraction of the Cayley-rotated
pressure away from this target in each half-kick. Positive definiteness,
trace and parallel pressure hold before the common component storage.
The magnetic-axis source leaves the pressure unchanged at an exact magnetic null.
It leaves density, momentum and ion motion to their existing updates.
The model reports the configured rate and the combined pressure-source
storage receipt.

For a state-dependent rate, set
`electron_gyrotropization_rate=(coefficient=C, maximum_rate=νmax)`.
The optional cap and local law `ν=C*n/θ^(3/2)` use the same represented
density and `θ=tr(Π)/(3n)` as the isotropization rate. Each half-kick
evaluates the rate after selecting its own local density and pressure
operands. The target remains magnetic-axis gyrotropy and preserves
the exact parallel pressure and trace. Diagnostics report the
`electron_gyrotropization_law` configuration.

For a magnetic field along x and an opening diagonal pressure
`(5,4,2)`, the exact target has diagonal `(5,3,3)`. The half-kick
keeps `Πxx=5` and contracts the rotated perpendicular deviator by `r`.
Hosted acceptance includes non-axis-aligned fields, zero-field and zero-rate
reduction, both trace receipts, rollback, and raw/archive restart through
nonuniform scalar or field-aligned tensor heat.

### Simultaneous isotropization and gyrotropization

Set both relaxation controls to positive values with `ten_moment=true`.
Each control independently accepts a constant or a density–temperature law
with an optional maximum. At each half-kick, evaluate both controls from
the same original represented density and exact pressure trace. After
transport, the second half-kick uses the updated density and the tensor
after any conduction.

Let `βᵢ` and `βg` be the respective positive deviation retentions,
`G_B(Π)` the magnetic-axis target, and `I₀ = tr(Π) I/3`. At nonzero
magnetic field the exact update is
`Π′ = βᵢ βg R Π Rᵀ + βᵢ (1-βg) G_B(Π) + (1-βᵢ) I₀`.
The targets are invariant under the Cayley rotation about `B`, and
the gyrotropic projection leaves the isotropic target fixed. The three
nonnegative weights sum to one. The combined map therefore preserves
the exact trace and positive definiteness before one rounding of each
component. The represented tensor still passes the existing SPD check.
At an exact magnetic null, only isotropization applies.

Gyrotropization preserves the original parallel pressure. With both
sources active, the parallel pressure is
`βᵢ p∥ + (1-βᵢ) tr(Π)/3`. The diagnostic reports both configured
controls and one `tensor_source_storage` trace-energy receipt per
half-kick. The existing kick ledger includes each receipt once.

### Tensor heat conduction

Set `electron_conductivity=κ` with `ten_moment=true` to add a constant
periodic temperature-tensor gradient closure. The explicit conduction stage
uses the represented density and pressure after conservative transport.
For a step of duration `h` the signed pressure-tensor transfer across face
`i+1/2` is

```text
H[i+1/2] = 2 h κ/(3 dx) (Π[i]/n[i] − Π[i+1]/n[i+1])
Π_new[i] = Π[i] + (H[i−1/2] − H[i+1/2])/dx
```

The pressure equation uses the longitudinal third-moment flux. At isotropy,
half its trace gives the scalar Fourier energy transfer with the same
`κ`. The stage holds density and momentum fixed. The condition
`4 h κ < 3 dx² min(n)` gives positive center and neighbor coefficients
for the update of `Π/n`, with their sum equal to one. This preserves the
exact positive-definite domain and leaves all global pressure-component
sums unchanged before rounding. Checks on the represented candidates
precede publication. A uniform temperature tensor gives zero face
transfer even when density varies. The final half-kick acts on the
conducted tensor and can also include isotropization.
[Temperature gradient closure](https://doi.org/10.1017/S002237781800048X)

Diagnostics expose `conduction.last_face_energy`, the signed half-trace of
each integrated face transfer, and the latest and cumulative rounding
receipts. The heat storage receipt contributes once to the material
transport ledger. Schema 8 retains the pressure before conduction and
replays the last conduction stage and final half-kick from the saved
density and magnetic field.

### Field-aligned tensor heat

With `ten_moment=true`, `electron_conductivity=(parallel=κ∥,
perpendicular=κ⊥, magnetic_scale=B₀)` selects field-aligned tensor heat.
Use finite coefficients with `0 ≤ κ⊥ ≤ κ∥` and a finite `B₀ > 0`.
Set both conductivities to zero to disable the heat stage. A positive
`reference_temperature` in the tuple optionally scales the conductivity
by a capped temperature factor.

Let `Θ[i] = Π[i]/n[i]` use the represented post-transport states. The
magnetic projection reads the candidate Maxwell field at the end of the
step. It uses the constant axial field and the two transverse Yee values
at that face. The Maxwell candidate depends on the transport impulse and
is available before conduction and the final pressure-source half-kick.
At each face the model uses

```text
κxx = f(θ) (κ⊥ + (κ∥ − κ⊥) (Bx² + B₀²)/(Bx² + By² + Bz² + B₀²))
θ = (tr(Θ[i]) + tr(Θ[i+1]))/6
f(θ) = min(1, (θ/reference_temperature)^(5/2))
```

Without a reference temperature, `f = 1`. Below the reference the code
evaluates the square-root factor with a downward rounding bound. The
projection stays between the perpendicular and parallel coefficients
before temperature scaling, reaches the parallel value for a purely
axial or zero field, and approaches the perpendicular value for strong
transverse fields. It acts on the spatial direction of the heat flux.
The same face value multiplies the gradient of all six Cartesian
temperature components.

The face transfer and pressure update use the preceding tensor heat
formulas with the local `κxx`. Let `a[i+1/2] = 2 h κxx/(3 dx)`. Each
row requires `a[i−1/2] + a[i+1/2] < dx n[i]`, so the new temperature
tensor is an exact convex combination of the three participating
temperature tensors. Equal and opposite transfers cancel across every
periodic face. Both exact and represented candidate pressure tensors
must remain strictly positive definite. Any failure rejects the
coupled step before publication.

`conduction.last_face_pressure_transfer` reports the six integrated
pressure transfers and `conduction.last_face_conductivity` reports the
effective axial coefficients. These are reconstructed with the same
face map as the half-trace energy flux and its rounding receipt.
Schema 9 binds the conductivity tuple and replays the accepted heat
stage and final half-kick with the saved magnetic field. Fixed and
mobile ions use separate policy tags.

### Bounded tensor heat flux

Set `electron_heat_flux_cap` to a finite positive value with ten-moment
conduction. Both scalar and field-aligned conductivity accept the cap. For
face transfer `H` and accepted duration `h`, the bound is
`sqrt(3) * norm(H, Frobenius)/(2h) ≤ electron_heat_flux_cap`. Half the
absolute trace of `H/h` is the physical energy flux and satisfies the same
bound. The limiting expression reduces to the absolute scalar energy flux
for isotropic pressure and also bounds transfer between unequal tensors
with equal trace.

When the bound is active, the face lowers its one shared coefficient using
a downward-rounded square root. All six components retain equal and
opposite transfers across that face. The reduced coefficients must still
pass the original positive-weight row condition with the represented
density, followed by the stored positive-definiteness check. Diagnostics
give the integrated tensor transfers and the effective face conductivities.

## Electron heat conduction

Set `electron_conductivity=κ` with finite `κ>0` and an adiabatic index to
add periodic Fourier heat conduction. The default conductivity is zero.
After Euler transport, let `e*` and `n*` be the represented internal
energy and number densities and let `θ[i]=(γ-1)*e*[i]/n*[i]`. The signed
heat transferred across a face in one step is

```text
H[i] = dt*κ*(θ[i]-θ[i+1])/dx
e_new[i] = e*[i] + (H[i-1]-H[i])/dx
```

The last face transfers heat between the last node and node 1. Each face
appears with opposite signs in its two adjacent nodes. All face transfers
and the resulting divergence use exact fractions of the stored inputs,
with one rounding for each final nodal energy. Require
`2*dt*κ*(γ-1) < dx^2*minimum(n*)`. This makes the exact temperature update
a convex combination with a positive center weight and keeps positive
internal energy at the frozen density. The represented energy must also
remain finite and positive. Density and bulk momentum carry through this
source step. The solver checks the acoustic limit both before and after the
heat step. Conduction and the coupled Yee/ion update publish together after
all admission checks. The explicit split supplies no higher-order accuracy
or nonlinear stability guarantee.

For an active conductor, `diagnostics.conduction.last_face_energy` reports
`H[i]` exactly at every face, positive toward the next periodic node.
After the first step, divide by `last_duration` for exact mean face power. The signed
`last_storage_energy` and `cumulative_storage_energy` measure the net
rounding changes from conduction. Ideal conduction has zero net work. Its
represented energy change is included in the existing `transport_storage`
term, so the total fluid work ledger accounts for it once.

### Saturated scalar heat flux

Set `electron_heat_flux_limit=α` with a finite represented `α>0` to bound
each scalar face flux by the free-streaming scale of its hotter node. The
option needs adiabatic electrons and a positive scalar conductivity.
Ten-moment runs reject it and use `electron_heat_flux_cap` instead. With
`H_cl[i]` the linear transfer above and `k` the node of larger `θ` on that
face, the step uses

```text
H_cap[i] = dt*α*pₑ[k]*sqrt(θ[k]/m),    pₑ[k] = (γ-1)*e*[k]
H[i]     = H_cl[i]*H_cap[i]/(H_cap[i] + |H_cl[i]|)
```

where `m` is the represented `electron_mass`. A downward-rounded square root
gives `H_cap`. All other face and node arithmetic is exact. A face with equal
temperatures carries no heat. As `α` grows, `H` approaches the linear transfer.
As `α` falls, `|H|` approaches `H_cap`, and `|H| < H_cap` always holds. The
limited face lowers only its effective coefficient, to
`H_cap/(H_cap+|H_cl|)` times the linear coefficient. The unchanged
`2*dt*κ*(γ-1) < dx^2*minimum(n*)` condition therefore still leaves a
positive center weight at every node. Each face still enters its two nodes
with opposite signs, so the exact update conserves energy.
`diagnostics.conduction.last_max_cap_fraction_squared` reports the largest
exact `(H/H_cap)^2` of the last heat map. Restart replays that map rather
than storing the value.

## Mobile kinetic ions

Pass a nonempty vector of ordinary grid-precision `ParticleSet{1}`
populations as `mobile_ions` and specify `ion_shape=YeeTriangularCloud(width)`.
Each population has positive charge and mass; markers have nonnegative
weights and initial centers in `[0,L)`. The periodic Yee grid must tile the
stored length exactly and the cloud half-width must be at most `L/2`.
The solver copies the populations, fixes their ordered counts and charges/masses,
and returns detached current snapshots through `yee_fluid_ions(model)`.
Set `ion_charge=zeros(T,n)` when all positive charge comes from mobile ions.
The stored fluid density and combined fixed and mobile ion charge must be
exactly neutral at initialization.

The first ion Boris half-kick uses the old fields, gathering from the
same periodic cloud basis that deposits charge and current. The drift
includes signed complete windings; its longitudinal impulse integrals use
the actual represented lifted endpoint. The transverse impulses integrate the
two midpoint velocity components along that same path. For each node,
the exact change in the ion nodal charge equals the negative backward
edge-impulse difference. The solver checks this identity before rounding.
It then adds the original ion and fluid impulses before the single Yee
source materialization. One Maxwell step supplies the endpoint fields for
the final ion and electron half-kicks. The bootstrap, charge diagnostics,
and Gauss residual include both populations and the fixed background.

The rest-mode guards include the conservative ion contribution
`sum(qᵢ²*w/(mᵢ*dx))`. The bound uses the partition of unity of the
periodized cloud and allows all markers to concentrate in one degree of
freedom. Fluid transport still checks its own moving-state CFL.
These source bounds leave nonlinear stability and accuracy to qualification.

## Charge and work diagnostics

Before the final density and source rounding,
`q*(n_new[i]-n_old[i]) + (I[x,i]-I[x,i-1])/dx = 0`, since both terms use the
same stored rational `M`. Define the represented residual `R` by the left
side. If `G = (E[x,i]-E[x,i-1])/dx - ρ[i]` and
`S[i] = E_new[x,i] - E_old[x,i] + I[x,i]`, the represented values obey
`G_new - G_old = -R + (S[i]-S[i-1])/dx`. This uses the fact that the
longitudinal Ampère update has zero curl term. Diagnostics return the separate
maximum absolute values of `R`, `G` and `S` and the signed net charge change.
The field evolves from the one initialization throughout the trajectory.

The last-step and cumulative work entries have the following meanings.

- `field_source` is the signed work leaving the field through the actual
  represented source, using `dx*sum(I*(E_old+E_new))/2`.
- `lorentz_work` is the electric work of the two Boris kicks, using each
  exact before/after momentum midpoint. Magnetic rotation contributes zero to
  this term.
- `transport_loss` is the nonnegative kinetic loss from donor mixing. At a
  node, transported packet energies minus the energy of their combined density
  and momentum are nonnegative by convexity of `|P|²/(2*m*n)`.
- `kick_storage` and `transport_storage` account for stage storage and the
  diagnostic sample rounding. The kinetic ledger is `ΔK = lorentz_work +
  kick_storage - transport_loss + transport_storage`.
- `field_residual = ΔU + field_source`,
  `force_source_residual = lorentz_work - field_source` and
  `physical_total_change = ΔK + ΔU` report separate field evolution and
  force/source differences. The method does not assert exact physical total
  energy conservation.

The field energy is the physical staggered-field energy. Fluid kinetic energy
and work samples use exact local fractions rounded to 128-bit dyadic
significands before summation. This bounds denominator growth over many cells
while retaining a wider diagnostic range than the fluid storage precision.
Totals, charge and the represented residuals are returned as rationals.

Barotropic diagnostics add `internal_energy` and report `internal_change`.
`transport_work` is the signed change in kinetic plus internal energy across
the unrounded transport candidate, with the same local kinetic sampling.
`transport_storage` compares stored transport with that candidate. In this
policy the fluid work closes as
`ΔK + Δinternal = lorentz_work + kick_storage + transport_work + transport_storage`.
The sign of the complete numerical transport change is reported as measured
by these terms. Physical total change includes the internal reservoir.

Adiabatic diagnostics return the same warm-fluid terms. The periodic face
fluxes cancel exactly, so `transport_work` is zero. `transport_storage`
is the represented change in transported kinetic plus internal energy
relative to the half-kicked state, including local kinetic diagnostic
rounding. The fluid work identity includes the actual internal-energy
change through both pressure work and the numerical transport.

With mobile ions, `ion_kinetic_energy` reports their owned particle energy.
`ion_last` and `ion_cumulative` separate ion Lorentz work and kick storage
from the two exact pre-materialization current-work terms and their
combined source rounding. The main `field_source` uses the represented
combined current. `physical_total_change` and `force_source_residual`
include both ion and electron kinetic contributions.

## Persistence

`save_checkpoint` and `load_checkpoint!` store and restore the synchronized
state. `archive_run(...; rng_seed=...)` and `load_archive!` use the same payload
in the checksummed archive container. The seed is metadata for this
deterministic model. Restoring requires identical grid, precision, fixed ion
profile, coefficients and initial longitudinal mean policy. The saved state
includes the fixed timestep phase, density, momentum, fields, last impulse and
work history. Destination arrays retain their identities. Scratch data are
rebuilt from the restored synchronized state on the next step.
The original cold policy uses schema 1. The barotropic policy uses schema 2
with the pressure coefficient and kinetic/internal transport receipts.
With mobile ions, schema 3 persists the cloud, ordered phase-space arrays,
combined field impulse and the separate current-work ledger. Restore checks
the complete nodal Gauss and energy receipts against the reconstructed ion
charge and checks the timestep against the saved ion inventory. Match the
grid, cloud, population order, counts, charges, masses and pressure policy.
The adiabatic policy uses schema 4 with the adiabatic index and nodal internal
energy. Separate policy tags identify fixed and mobile ions. The decoder
checks the represented internal energy, zero net ideal transport work,
the acoustic limit, and the usual coupled field and charge receipts before
copying into the destination.

Adiabatic scalar conduction uses schema 5. The configuration binds the conductivity,
and the payload retains the last preconduction energy at each node and
its last and cumulative storage work. Restore checks the preconduction
acoustic limit and replays the last heat map against the stored nodal
energy and exact storage receipt. Conductivity zero uses the original
pressure-law schema. Saturated scalar heat uses schema 15, with separate
fixed- and mobile-ion tags. It keeps the schema-5 payload and also binds
`electron_heat_flux_limit` and the `:harmonic_hot_donor_v1` limiter, then
replays the limited heat map on restore.

The ten-moment policy uses schema 6, with separate fixed- and mobile-ion
tags. Restore checks six stored pressure vectors, positive definiteness,
the exact energy and charge history, the acoustic limit and the rotation
receipt format. With a positive isotropization rate, schema 7 also binds
the represented rate and source policy and carries the combined
pressure-source receipt. Schema 8 additionally binds tensor heat and
its scalar conductivity. Field-aligned tensor heat uses schema 9 and
also binds the parallel and perpendicular conductivities, magnetic
regularization scale and optional reference temperature. The state-dependent
isotropization law uses schema 10 with either fixed or mobile ions and with
zero, scalar or field-aligned tensor conductivity. An advanced checkpoint
stores the original opening density, pressure and Yee magnetic fields.
Without conduction it also stores the original closing pressure. With
conduction, the saved pre-heat tensor supplies the closing input through
replay. The closing density and magnetic field come from the carried state.
Both raw and archive restore check the represented trace receipt of each
source half-kick and the six replayed closing pressure components. Initial
checkpoints carry no source operands. Constant magnetic-axis relaxation
uses schema 11. Schema 12 binds the state-dependent magnetic-axis law
for fixed or mobile ions. Both verify the same opening and closing source
operands, including the closing heat stage when present. Schema 13 binds
both relaxation controls and replays their exact composition with those
same operands, with distinct fixed- and mobile-ion tags. Setting one
control to zero selects the policy for the other. Schema 14 binds the
tensor flux cap and replays the same limited face transfers and closing
source half-kick, with separate fixed- and mobile-ion tags. The raw moments
and stage tensors are rebuilt for the next step.

Runtime qualification remains open for anisotropic wave speeds, magnetic
rotation, transported off-diagonal pressure, pressure relaxation, tensor heat,
energy accounting, rollback, restart and complete-call cost. The state-dependent
law also needs density and temperature scaling controls, cap activation, and
restart through a nonuniform conducted state. Combined relaxation needs
independent nonaligned tensor and magnetic-field controls, separate cap
activation, magnetic-null reduction, represented trace storage and exact
raw and archive continuation with and without conduction.

Qualification remains open on supported Julia runtimes. It includes independent
two-fluid plasma and acoustic dispersion, advected internal energy and the Euler
material-energy flux, signed ion windings and combined continuity, positivity
at admission, work, late rollback, exact restart and complete-call cost. The
conductive path also needs an independent periodic decay case and qualification
of variable-density heat flux, the diffusion bound and active restart,
including saturated scalar heat.
