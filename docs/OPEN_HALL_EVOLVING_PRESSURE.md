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
qualification remain pending. Cold states, evolving field-aligned or
flux-limited conduction, spatially varying wall heat flux, dissipative
heating, inertia and material or sheath physics remain open.
