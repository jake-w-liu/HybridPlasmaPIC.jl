# Quasineutral hybrid PIC with finite electron inertia

`QuasineutralInertialHybrid` advances kinetic positive ions and an electron
fluid on a periodic one-dimensional CPU grid with three velocity and field
components. Electron charge is −1 and magnetic permeability is one in the
model's units. The electric field comes from the electron momentum equation
and the differentiated ion current. Faraday advances the two transverse
magnetic components, and the longitudinal guide field stays constant.
The quasineutral equations describe evolution below charge-separation and
light-wave scales. [Quasineutral inertial equations](https://arxiv.org/abs/1612.03818)

Construct the model from ordinary grid-precision `ParticleSet` populations in
the half-open periodic domain. The positive ion charge density determines the
electron number density. Every stage requires positive density at every node
and checks `nfloor` against the unmodified deposit. A population may be
empty if the other populations maintain that coverage. All reservoirs,
fields and particle coordinates use Float32 or Float64 CPU storage.

```julia
using HybridPlasmaPIC

g = YeeGrid((32,), (1.0,); boundaries = (:periodic,))
ions = ParticleSet{1,Float64}(32; q = 1, m = 1)
ions.x[1] .= ((0:31) .+ 0.5) ./ 32
ions.weight .= 1 / 32
model = QuasineutralInertialHybrid(g, [ions]; electron_mass = 0.02,
                                  guide_field = 0.2, adiabatic_index = 5/3,
                                  internal_energy = fill(0.01, 32))
step!(model, 0.01)
state = quasineutral_inertial_state(model)
budget = quasineutral_inertial_diagnostics(model)
```

The constructor initializes a synchronized trajectory. Optionally supply
`magnetic=(By,Bz)` with one transverse value per periodic edge. With
`adiabatic_index=nothing` the electrons are pressureless. Otherwise supply
positive nodal internal energy and use `pₑ=(γ−1)Uₑ`. All electric components,
density and fluid velocity are nodal. Node `i` is at `(i−1)L/N`, and magnetic
edge `i` lies midway between that node and its successor. Use `init!` to
initialize new physical data with the configured population counts, charges
and masses. `quasineutral_inertial_state` returns detached snapshots.

## Electric field and motion

Let `n` be the CIC ion charge density, `I` the ion charge current and
`J=curl(B)` the discrete nodal magnetic current. The electron velocity
satisfies `n uₑ=I−J`. At each stage the current derivative from the ion
trajectory is `K+A E`. The terms in `K` come from the directional derivative
of the actual CIC stencil and from the magnetic force gathered at the
particle. At an exact knot the derivative follows the direction of flight.
The electric response operator `A` is built from the same gather and
scatter used in the ion mover. For each marker it adds
`(w q²/(m dx)) s sᵀ`, where `s` is its two-node shape row.

The code solves the original periodic rows

```text
[n Id + mₑ A + mₑ curl curl] E =
      −n uₑ × B − D₀ pₑ − mₑ [K + D₋(F ūₑ)] + Rₑ − mₑ F_I .
```

`Rₑ` and `F_I` are the collisional friction terms described below. Both
are zero when every collision rate is zero.

Here `F` is the instantaneous flux of the CIC charge across each edge,
`ūₑ` is the arithmetic mean of the two adjoining nodal velocities, `D₋`
is the oriented edge divergence, and `D₀` is the centered nodal difference
in the longitudinal component. The longitudinal equation retains `A` and
the full forcing. The transverse equations also contain the positive
forward/backward curl pairing. Positive density and nonnegative marker
weights give a positive definite matrix. The cyclic band solve factors the
two transverse right-hand sides together and checks all original rows in
rational arithmetic.

The same `F` differentiates CIC density and transports electron momentum
and specific internal energy. The centered velocity in the momentum flux
cancels electron advective kinetic work against the change in density.
The pressure gradient and internal-energy compression use the same
centered difference with opposite work. The ion electric response and its
energy rate use the same particle stencil, and the transverse magnetic
energy pairs with Faraday. The diagnostic calculates the four signed
semidiscrete energy rates from the original right-hand sides and checks
that their exact sum is zero.

A call to `step!` uses classical RK4 on the ion positions and velocities,
transverse magnetic flux and optional electron internal energy. Every
intermediate state is privately materialized and checked. A rejected
stage leaves the old state and clock intact. The energy ledger also reports
actual stored endpoint changes, which include time discretization and
rounding. Choose a timestep by resolving the physical modes and checking
convergence. Changes in which cell a marker occupies limit smoothness
at CIC knots.

## Collisional friction

`collision_rates=(ν₁, …)` assigns one constant, finite, nonnegative
electron-ion momentum-transfer rate to each ion population. The default is
all zero. A positive rate requires `adiabatic_index` because the
dissipated energy heats the electron internal energy. The rates are a
selected law, not derived from Coulomb collisions; state-dependent rates
are not implemented.

Each population `s` deposits its own charge density `ρₛ`, charge current
`Iₛ` and electric response `Aₛ` with the same CIC samples as the totals.
The nodal relative velocity is `Δₛ=uₑ−Iₛ/ρₛ` where `ρₛ>0` and zero
elsewhere. The three terms are

```text
Rₑ = −mₑ Σₛ νₛ ρₛ Δₛ             electron force density
aₚ = (qₛ/mₛ) mₑ νₛ Sₚ·Δₛ         recoil of marker p (gathered with its shape row Sₚ)
Q  =  mₑ Σₛ νₛ ρₛ |Δₛ|² ≥ 0      Joule heating of the electron internal energy
```

The ion current derivative gains `F_I=mₑΣₛνₛAₛΔₛ`. Neither `Rₑ` nor `F_I`
depends on `E`, so the field matrix and its positivity are unchanged. With
one population, or equal rates, `Rₑ=mₑνJ` with `J=I−n uₑ`, which is a
resistivity `η=mₑν/n`. Friction acts on the population's mean velocity
rather than on individual markers, so ion thermal spread is not converted
to electron heat.

The recoil is the exact adjoint of the nodal force under CIC. Total ion
momentum therefore gains `−dx ΣRₑ` and ion recoil work, electron friction
work and Joule heating sum to exactly zero. The diagnostics report
`friction=(; electron_work, ion_work, joule)`. The ion work is summed
independently over markers, and the exact zero sum is checked along with
the full energy balance.

`step!` records the exact RK4 quadrature of the Joule rate as
`last_joule_heating` and adds it to `cumulative_joule_heating`. That
quadrature is the Joule part of the internal-energy update before storage
rounding. `quasineutral_inertial_state` returns both receipts and the
rates. Because the cumulative receipt is an exact rational sum, its
denominator can grow over long runs with nonuniform states.

## Conductive heat

Set `electron_conductivity=κ` with a finite, positive, representable
coefficient to evolve Fourier heat on the periodic mesh. The default is
zero. The policy requires adiabatic electrons. Initialization, stepping and
restore require positive electron internal energy and CIC density, so
`Tₑ=pₑ/n=(γ−1)Uₑ/n` is strictly positive in the conducting domain.

At each RK4 stage, the face between nodes `i` and `i+1` transfers heat
at the signed rate `H[i]=κ(Tₑ[i]−Tₑ[i+1])/dx`. The nodal energy rate
`H[i−1]−H[i]` enters the internal-energy density equation after division
by `dx`. The nodal gains and losses sum to zero, including the transfer
across the periodic seam. The heat flux acts on the electric and particle equations
through the pressure at subsequent stages. It composes with Joule heating
in the same internal-energy equation.

Each face produces exact conductive entropy at the rate
`H[i](1/Tₑ[i+1]−1/Tₑ[i])=κ(Tₑ[i]−Tₑ[i+1])²/(dx Tₑ[i] Tₑ[i+1])`.
At each of the four stages the exact CIC density must satisfy
`2*dt*κ*(γ−1) < dx²*minimum(n)`. This gives a positive center weight in
the forward-Euler diffusion row with frozen density. The coupled RK4
update also checks each intermediate and final stored internal energy
for positivity. Resolve coupled modes with the timestep as usual.

`quasineutral_inertial_diagnostics(model).conduction` reports the signed
nodal heat rates and nonnegative entropy rate at the synchronized state.
`quasineutral_inertial_state(model).conduction` records the exact RK4
integrated `last_nodal_heat` and `last_entropy_production` and the
`cumulative_entropy_production`. Positive nodal heat denotes gain.
`last_other_internal_work` integrates the other internal-energy terms,
including any Joule heating. The signed `last_internal_rounding` is the
final stored internal-energy change minus both ideal work terms. It
measures storage of the complete internal-energy update from the rounded
RK stages, where all terms are added before one rounding at each node.

## Restart and qualification

Raw checkpoints and archives retain the synchronized populations including
weights, IDs and tags, the two magnetic arrays, optional internal energy,
clock and energy receipts. Restore verifies the configuration, reconstructs
density and electric and electron-velocity fields from the saved primitives,
and checks the endpoint energy before swapping the complete state.
With zero conductivity, collision-free models keep schema 1 and models with
positive collision rates keep schema 2. Schema 2 adds the collision rates
and the exact Joule receipts. Conducting models use schema 3 without
friction and schema 4 with friction. Both add the represented conductivity
and latest conductive heat, internal-energy rounding and entropy history.
The destination model selects the schema and must match the source
configuration. Restore checks the global zero sum of the conductive
transfer and reconciles the signed internal-energy work and rounding with
the stored change. Joule and entropy histories require
`0 ≤ last ≤ cumulative`, both zero at initialization and equal after the
first step.

Runtime qualification needs independent warm and cold dispersion,
multispecies force and drifting-ion friction comparisons, the massless
limit, seam refinement, late rollback and fresh-process restart. For
conductive heat, an even ring with uniform stationary ions, zero field and
alternating internal-energy perturbations gives a pure diffusion mode with
decay rate `4κ(γ−1)/(n dx²)`. The centered pressure gradient vanishes for
this mode. Compare to classical RK4 with the represented stage rounding,
then exercise nonuniform density and simultaneous friction. The cyclic
solve uses a linear number of exact arithmetic operations. Rational
operand sizes and complete-step costs need measurement. Higher-dimensional
and nonperiodic geometries, broader shape and closure combinations, and
rank and device implementations remain open.
