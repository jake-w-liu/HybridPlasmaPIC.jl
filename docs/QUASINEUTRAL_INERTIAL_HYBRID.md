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
      −n uₑ × B − D₀ pₑ − mₑ [K + D₋(F ūₑ)] .
```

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

## Restart and qualification

Raw checkpoints and archives retain the synchronized populations including
weights, IDs and tags, the two magnetic arrays, optional internal energy,
clock and energy receipts. Restore verifies the configuration, reconstructs
density and electric and electron-velocity fields from the saved primitives,
and checks the endpoint energy before swapping the complete state.

Runtime qualification needs independent warm and cold dispersion, one
nonuniform multispecies derivative and force comparison, the massless
limit, knot and periodic-seam refinement, positive density/pressure
admission, late failure and restart. The cyclic system uses a linear
number of exact arithmetic operations per solve. The rational operand
sizes and complete-step costs need measurement. Higher-dimensional and
nonperiodic geometries, broader shape and closure combinations, and rank
and device implementations remain open.
