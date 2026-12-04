# Evolving electron pressure in open Hall PIC

`OpenHallHybrid` supports an ideal massless electron gas with stored scalar
pressure. Use `EvolvingElectrons` at the grid precision, positive initial
pressure in every cell and a positive electron inlet pressure at each open
x face. The original isothermal closure remains available.

```julia
physics = HybridModel(EvolvingElectrons(5 / 3); η = 0, ηH = 0, de2 = 0)
model = OpenHallHybrid(op, physics, species, sources;
    pe = fill(0.1, op.n),
    electron_inflow_pressure = (0.12, 0.08),
    rng = rng, max_levels = 2, max_births = 100, max_particles = 100_000,
    max_draws = 100_000,
)
init!(model, species)
step!(model, species, dt)
thermal = open_hall_diagnostics(model, species).electron_pressure
```

The example uses Float64. Supply `pe` to the constructor or initialize the
model's pressure array before calling `init!`. Both face values convert to
the grid precision and must stay strictly positive. The two ion reservoirs
per species still control particle births and velocities. The massless
electron inlet specifies pressure on the entering electron characteristic
using the actual stage velocity. It draws no particles and prescribes no
independent electron number flux.

## Pressure and boundary work

For each projected Hall stage, form the electron velocity
`u_e = ui - J*ninv` from the represented ion moments, current and inverse
density. The actual stored stage pressure gives the gradient in the
canonical Ohm field, including in the Faraday source. The scalar equation
is the enthalpy form of adiabatic advection and compression.

```text
p_t = -γ div(p u_e) + (γ-1) u_e ⋅ grad(p)
U_e = p / (γ-1)
U_t + div((U_e+p) u_e) = u_e ⋅ grad(p)
```

The domain uses SBP in x and Fourier derivatives in the periodic transverse
axes. A boundary penalty replaces the interior normal flux with a face
flux computed from the same outward electron velocity. On inflow it uses
the configured pressure. On outflow it uses the interior pressure. Positive
face enthalpy removes energy from the domain and negative face enthalpy
supplies energy. The replacement is divided by the actual SBP endpoint
weight. The pressure-work volume integral uses those same nodal weights
and the represented gradient from the Ohm stage.

The magnetic field and pressure use the same RK4 trials and accepted
two-half-stage quadrature. The controller compares both magnetic and
pressure candidates. For pressure, the absolute plus relative tolerance
uses the larger of the initial and fine-candidate infinity norms.
`pressure_rtol` defaults to `sqrt(eps(T))` and `pressure_atol` to zero.
A nonfinite or nonpositive pressure candidate rejects its trial. The
controller may refine inside its existing level budget. A failed external
step preserves the complete public state. Pressure is never clipped.

The accepted pressure combines with the accepted B to form the force
field before the ion kick. After particle transport and births, the
completed Ohm field uses the same accepted pressure with the new moments.
The external split keeps the preceding moments fixed during field and
pressure advancement. This is a first-order coupled splitting method.

## Thermal ledger and restart

The active diagnostic exposes exact represented internal energy and the
last and accumulated pressure work, outward enthalpy by face, spatial
defect and RK defect. The latter compares the actual stored endpoint
internal-energy change with the RK integral of the represented rate.

```text
ΔU = pressure_work - sum(outward_enthalpy) + spatial_defect + rk_defect
```

The spatial term includes represented derivative, flux and rate rounding.
The total particle, magnetic and electron energy residual also includes
the split ion/field exchange and boundary terms. The exact thermal ledger
does not establish a closed-system energy law or nonlinear stability.

Schema 2 retains the active inlet policy, pressure controls, pressure
array and gradient, exact thermal history, and the complete existing
particle, field, clock and stock RNG state. Raw and archive restore share
the prepared publication route. Restore checks positive pressure, the
thermal balance and the completed Ohm fields before publishing. Isothermal
states retain schema 1.

## Insulated conductive heat flux

The internal edge model below also composes with Robin or prescribed exterior
face heat. [Thermal boundaries](OPEN_HALL_THERMAL_BATH.md).

Set `electron_conductivity` to a positive scalar for isotropic diffusion
or a tuple of D nonnegative coefficients in grid-axis order for diagonal
conductivity. For example, `(0.01, 0.01, 0.10)` increases the z conductivity
in a D3 run. Each coefficient is fixed in the mesh frame. Omit the argument,
use zero, or use an all-zero tuple to retain the nonconducting map. The
temperature is `Θ = p/n` at the represented pressure and frozen density
of each stage.

The heat law in direction d is `q[d] = -κ[d] ∂[d]Θ`. Its mixed-grid discretization uses
two-point face transfers with the existing stored SBP volumes and periodic
axis spacings. Each internal x face has the transverse area and length
`dx[1]`. Each transverse face has area `V_i/dx[d]` and length `dx[d]`.
There are no external conductive x faces. Transverse neighbors wrap
periodically, including the two distinct faces on a two-node axis. The
regular mixed Hall and advective operators continue to use their SBP/Fourier
derivatives. The added diffusion uses the two-point discretization.

For a face with conductance `G = κ[d] * area / length` between nodes i and j,
the internal-energy powers added to i and j are
`G*(Θ_j-Θ_i)` and `-G*(Θ_j-Θ_i)`. The exact stage sum is zero and the
entropy-production rate is
`G*(Θ_j-Θ_i)^2/(Θ_i*Θ_j)`. Equal temperatures give zero on the face.
The conductive source is converted to pressure rate by multiplying by
`(γ-1)/V_i` and adding it before the combined stage rate rounds.
The electron reservoir still exchanges advective enthalpy through the open
faces. The outward conductive heat there is exactly zero.

The represented increment is the rounded combined pressure rate minus
the rounded advective rate at the same input stage. Both must fit the grid
precision. The diagnostic integrates the increment's net internal-energy
power and its entropy production, as well as the ideal edge entropy.
The exact edge entropy is nonnegative. The difference between represented
and ideal conductive entropy is a signed rounding diagnostic. In a nearly
uniform state the subtraction of rounded rates can suppress unequal parts
of a transfer and change the sign of the represented increment. An exact
zero source leaves the original rounded rate intact and gives zero conductive
entropy. These diagnostics refer to stage rates. The full nonlinear entropy
change also depends on transport, pressure work and the open reservoirs.

The signed represented conductive energy defect is part of the combined
thermal spatial defect. The diagnostic also reports the advective spatial
defect after subtracting that separate conductive contribution. Conductive
heat is never added to the boundary enthalpy ledger.

For the frozen pure diffusion operator, let
`ρ_row = max_i((γ-1) * sum_j(G_ij) / (n_i*V_i))`.
The controller uses `segment_dt*ρ_row <= 1` for the coarse segment as
well as the accepted half maps. The operator is symmetric after scaling
by the square root of `n_i*V_i/(γ-1)` and its real spectrum is contained
in `[-2ρ_row,0]`. Classical RK4 admits that interval under the row bound.
The coupled Hall and pressure error and positivity checks still govern
the actual step.

Isotropic conduction with insulated exterior uses schema 3. Schema 6
stores the diagonal coefficient tuple and the completed conduction ledger,
with the same physical and RNG phase and either exterior heat policy.
Previous scalar configurations retain their existing schemas.
Runtime, directional diffusion, reflection, continuation and resource
qualification remain pending.

## Field-aligned conductive heat flux

For a temperature-dependent, field-aligned interior law, use a named tuple
for `electron_conductivity`.

```julia
electron_conductivity = (
    parallel = 0.10,
    perpendicular = 0.01,
    reference_temperature = 1.0,
    magnetic_scale = 0.1,
)
```

Use `parallel ≥ perpendicular ≥ 0` and strictly positive reference
temperature and magnetic scale. The selected values are represented at
grid precision. Both conductivities equal to zero disable interior heat.

At each actual RK stage, let `Θ = p/n` and let `B` be the stage magnetic
field, including all three components. The active law is
`q = -s(Θ) K(B) ∇Θ`, with

```text
s(Θ) = min((Θ/Θref)^(5/2), 1)
K(B) = κ∥ I - (κ∥ - κ⊥) (|B|² I - B Bᵀ) / (|B|² + B₀²)
```

The temperature factor grows with the classical Spitzer exponent below
`Θref` and stays at one at or above it. The flux still depends on the
temperature gradient at high temperature. The parallel coefficient is
`κ∥` before temperature scaling, the perpendicular coefficient tends to
`κ⊥` as `|B|/B₀` grows, and `B=0` gives the isotropic coefficient
`κ∥`. The full three-component norm also enters the two-dimensional
calculation. [Classical conductivity](https://doi.org/10.1103/PhysRev.89.977)

Each node contributes two samples of a matched gradient and its negative
adjoint, one from forward edges and one from backward edges. Each has
half the node's SBP volume. At an x endpoint both samples use its inward
x neighbor. The transverse edges wrap, and a one-node direction is
inactive. There is no conductive exterior x edge. A Robin or prescribed
boundary heat rate still enters as a separate SBP face term.

An edge with endpoint temperatures `Θ_i, Θ_j` and orientation sign
`σ` uses harmonic mean `m = 2Θ_iΘ_j/(Θ_i+Θ_j)`. The component
`v[d] = m σ (-1/Θ_j + 1/Θ_i)/dx[d]` is the weighted gradient of
the entropy variable. The transfer into i from j is
`F[d] = (V_i/2) m σ (s K v)[d]/dx[d]`; j receives its negative.
The extensive internal powers therefore sum to zero. The ideal entropy
rate of each sample is `(V_i/2) s vᵀ K v ≥ 0`. All terms in these two
identities use the same stage temperature and magnetic field. The
kernel evaluates the rational product for `v[d]` directly and rounds
the below-cap square root downward. It reports the represented entropy
separately after pressure rates round. The coupled step retains the
usual transport, pressure-work and boundary contributions to entropy.
[Anisotropic diffusion discretization](https://arxiv.org/abs/0707.2616)

The controller bounds the conductive loss relative to each node's
pressure. Let `A = 4κ∥ Σ_active d 1/dx[d]`, let `m_x` be the
number of x neighbors, and let `H_i` denote the SBP x length.
Then the relative loss rate is bounded by

```text
ρ_i = (γ-1)/n_i × A (m_x/H_i + Σ_active d>1 2/dx[d]).
```

This uses `m ≤ 2Θ` at either endpoint, `|v[d]| ≤ 2/dx[d]`, and
`|s K[d,a]| ≤ κ∥`. The incidence sample volumes sum to one full x
cell volume over each interior x edge and to the node volume on each
transverse face. Two transverse faces remain distinct on a two-node
periodic axis. Add the existing coefficient for Robin faces to the
bound. The controller requires `segment_dt * max(ρ_i) < 1` with
that addition, which protects positive pressure for a standalone
forward-Euler heat source. The actual coupled RK stages and endpoint
still need to pass their represented pressure and embedded error
checks. A prescribed outward heat flux also needs the existing
pressure and time-step checks.

Schema 7 binds the fixed coefficients and policy and keeps the usual
conduction and optional face ledgers with the completed physical and
RNG phase. Earlier conductivity forms retain schemas 1–6. This policy
is available on the serial CPU model for strictly positive pressure
and density. Cold states and material or sheath physics remain open.
Runtime qualification still needs an oblique manufactured solution, null-field and
collapsed-axis cases, wall and mixed-boundary work checks, rejection
and restart, and complete-step resource measurements.

## Saturated field-aligned heat flux

Add `electron_mass` and `alpha` to the field-aligned tuple to cap the
heat flux at the free-streaming value. Both must be finite and strictly
positive, and both are required once either one is present.

```julia
electron_conductivity = (
    parallel = 0.10,
    perpendicular = 0.01,
    reference_temperature = 1.0,
    magnetic_scale = 0.1,
    electron_mass = 1 / 1836,
    alpha = 0.4 * sqrt(2 / pi),
)
```

The cap at node i follows the periodic flux-limited closure:

```text
c_i = α p_i sqrt(Θ_i / m_e)
```

The kernel evaluates it in exact rationals and rounds the square root
downward, like the Spitzer factor. Each node sample keeps the classical
edge fluxes above. Its face heat-flux components are
`q[d] = m[d] (s K v)[d]`, and their 1-norm is `S = Σ_d |q[d]|`. The
sample's transfers and ideal entropy rate are then multiplied by one
harmonic factor:

```text
λ = c_i / (c_i + S),    q_limited = λ q
```

The limited flux satisfies `|λq|₂ ≤ λS < c_i`, so it stays strictly below
the cap. `λ` tends to 1 for a weak gradient, which recovers the classical
law. Because one positive factor scales the whole sample, each edge
transfer stays antisymmetric and the extensive powers still sum exactly
to zero. The sample entropy rate `λ (V_i/2) s vᵀKv` stays nonnegative,
and `|λ s K[d,a]| ≤ κ∥`, so the controller row bound above applies
unchanged. The cap is evaluated at the sample node. The two samples of
one edge can therefore saturate differently. This is part of the
discrete law.

The bound configuration records the policy
`:insulated_limited_spitzer_entropy_edges_v1` with both constants.
Checkpoints use schema 19 with CIC or 20 with TSC for every exterior
heat policy, with the same payload layout as schema 7. Native pencil
models reject the saturated form. Hosted runtime acceptance is pending.
