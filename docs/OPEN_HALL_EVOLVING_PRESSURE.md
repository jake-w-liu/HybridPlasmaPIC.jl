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

This source-reviewed closure covers strictly positive scalar ideal pressure
and the perpendicular numerical reservoir. Cold states, conductive heat
flux, dissipative heating, electron inertia, material/sheath physics and
transparent open outflow remain separate work. Runtime, refinement,
boundary reflection and resource qualification remain pending.
