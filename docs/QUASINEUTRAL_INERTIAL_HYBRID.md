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

The constructor initializes a synchronized trajectory. Choose `shape=CIC()`
(the default), `TSC()` or `PCS()` for all populations. Optionally supply
`magnetic=(By,Bz)` with one transverse value per periodic edge. With
`adiabatic_index=nothing` the electrons are pressureless. Otherwise supply
positive nodal internal energy and use `pₑ=(γ−1)Uₑ`. All electric components,
density and fluid velocity are nodal. Node `i` is at `(i−1)L/N`, and magnetic
edge `i` lies midway between that node and its successor. Use `init!` to
initialize new physical data with the configured population counts, charges
and masses. `quasineutral_inertial_state` returns detached snapshots.

## Electric field and motion

Let `n` be the deposited ion charge density, `I` the ion charge current and
`J=curl(B)` the discrete nodal magnetic current. The electron velocity
satisfies `n uₑ=I−J`. At each stage the current derivative from the ion
trajectory is `K+A E`. The terms in `K` come from the directional derivative
of the selected stencil and from the magnetic force gathered at the
particle. At an exact knot the derivative follows the direction of flight.
The electric response operator `A` is built from the same gather and
scatter used in the ion mover. For each marker it adds
`(w q²/(m dx)) s sᵀ`, where `s` is its nodal shape row.

The code solves the original periodic rows

```text
[n Id + mₑ A + mₑ curl curl] E =
      −n uₑ × B − D₀ pₑ − mₑ [K + D₋(F ūₑ)] + Rₑ − mₑ F_I .
```

`Rₑ` and `F_I` are the collisional friction terms described below. Both
are zero when every collision rate is zero.

Here `F` is the instantaneous flux of ion charge across each edge,
`ūₑ` is the arithmetic mean of the two adjoining nodal velocities, `D₋`
is the oriented edge divergence, and `D₀` is the centered nodal difference
in the longitudinal component. The longitudinal equation retains `A` and
the full forcing. The transverse equations also contain the positive
forward/backward curl pairing. Positive density and nonnegative marker
weights give a positive definite matrix. The cyclic band solve factors the
two transverse right-hand sides together and checks all original rows in
rational arithmetic.

The edge weights are one spline degree lower than the node weights.
CIC places the full flux on the crossed edge. TSC uses a linear pair
and PCS uses a quadratic triple centered on the staggered grid. Their
negative divergence differentiates the nodal weights. On short rings
all aliases contribute, including both symmetric entries when the ends
of a response link coincide. TSC and PCS use a periodic LDLᵀ solve
with two or three forward bands and the corresponding wrap rows.

The same `F` differentiates the density and transports electron momentum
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
at CIC knots. When many markers cross a knot in the same step, as a cold
lattice does, the RK4 stages miss part of the flux and internal energy drifts
from its density. Resolve the crossing in time or use TSC or PCS.

## Collisional friction

Each `collision_rates` entry assigns one ion population either a scalar rate
or a `(parallel=ν∥, perpendicular=ν⊥)` pair. All rates are constant,
finite and nonnegative. The default is all zero. Equal parallel and
perpendicular rates select the same policy as a scalar. Active friction
requires `adiabatic_index` because it heats the electron internal energy.

Each population `s` deposits its charge density `ρₛ`, charge current
`Iₛ` and electric response `Aₛ` using the same marker samples as the totals.
The nodal relative velocity is `Δₛ=uₑ−Iₛ/ρₛ` where `ρₛ>0`. For anisotropic
rates, `B` contains the guide field and the two transverse edge fields
averaged to the node at the current RK stage. The mass-scaled drag vector is

```text
Gₛ = mₑ [ν⊥ Δₛ + (ν∥−ν⊥) B (B⋅Δₛ)/|B|²]
```

The scalar law gives `Gₛ=mₑνₛΔₛ`. A node with zero population support
has no drag. A zero field is also admitted when the supported population
has exactly zero relative velocity or its rates are isotropic. At a
drifting anisotropic node, initialization, trial stages, endpoint
completion and restore require a nonzero field to define the direction.

The same nodal vector determines all four channels.

```text
Rₑ = −Σₛ ρₛ Gₛ               electron force density
aₚ = (qₛ/mₛ) Sₚ·Gₛ           marker recoil from its nodal shape row Sₚ
F_I = Σₛ Aₛ Gₛ               differentiated ion current from the recoil
Q = Σₛ ρₛ Δₛ⋅Gₛ ≥ 0         electron Joule heating per unit volume
```

The heat is the sum of parallel and perpendicular squared relative
speeds weighted by their nonnegative rates. `Rₑ` and `F_I` are known from
the stage before solving for `E`, so the original electric matrix and its
positivity carry over to the tensor law. With one population, or equal
scalar rates, `Rₑ=mₑνJ` with `J=I−n uₑ`, corresponding to
`η=mₑν/n`. Drag resolves each population's mean flow while leaving its
thermal spread outside the dissipation law.

The marker recoil is the exact deposition adjoint of the nodal force. Its total
ion force is `−dx ΣRₑ`. The independent ion recoil work, electron work
and Joule heating sum to exactly zero. Diagnostics report these work
rates in `friction`. With anisotropic drag, `tensor_drag` also exposes
the exact population `nodal_drag` vectors and total three-component
`ion_force` at the synchronized state.

The timestep records exact RK4 quadrature of the Joule rate as
`last_joule_heating` and `cumulative_joule_heating`. These receipts
describe the Joule part of the internal-energy update before storage
rounding. The tensor policy also records the two signed works and
three-component `ion_impulse` in `tensor_drag.last` and
`tensor_drag.cumulative` in `quasineutral_inertial_state`. These use
the same four stages as the accepted particle and field advance.
Exact rational histories can grow in denominator over long runs.
In a [four-node TSC study](../benchmark/measurements/quasineutral_inertial_history_2026_12_27/README.md),
the raw checkpoint grew by 3.60× with scalar drag and 3.73× with
tensor drag between 16 and 64 steps at fixed population. Both exceeded
the 1.5× size screen. Without friction the same grid and loading gave
1.001×. Budget for history growth when planning long runs.

## Conductive heat

Set `electron_conductivity=κ` with a finite, positive, representable
coefficient to evolve Fourier heat on the periodic mesh. The default is
zero. The policy requires adiabatic electrons. Initialization, stepping and
restore require positive electron internal energy and ion density, so
`Tₑ=pₑ/n=(γ−1)Uₑ/n` is strictly positive in the conducting domain.

At each RK4 stage, the face between nodes `i` and `i+1` transfers heat
at the signed rate `H[i]=κ(Tₑ[i]−Tₑ[i+1])/dx`. The nodal energy rate
`H[i−1]−H[i]` enters the internal-energy density equation after division
by `dx`. The nodal gains and losses sum to zero, including the transfer
across the periodic seam. The heat flux acts on the electric and particle equations
through the pressure at subsequent stages. It composes with Joule heating
in the same internal-energy equation.

For field-aligned conduction, pass a named tuple such as
`electron_conductivity=(parallel=0.4, perpendicular=0.1, magnetic_scale=0.2)`.
The parallel value bounds the perpendicular value, and the magnetic scale
must be positive. At each stage the face uses the same regularized
projection as the Yee electron fluid, with the guide field and both
transverse magnetic edge values.

```text
κ[i] = κ⊥ + (κ∥ − κ⊥) (Bscale² + Bx²) / (Bscale² + Bx² + By[i]² + Bz[i]²)
```

At zero field this gives the parallel value. Equal coefficients reduce to
the scalar policy unless the tuple includes a positive
`reference_temperature`. With that option, multiply the projection by
`min(1, (Tface / reference_temperature)^(5/2))` using the arithmetic mean of
the two stage temperatures. The square root rounds down at grid precision
after exact binary scaling. This temperature dependence also applies when
the two coefficients are equal.

For either scalar or aligned heat, `electron_heat_flux_limit=α` with
positive α and active conductivity replaces the classical flux H by
`H C / (C + abs(H))`, where `C = α p_hot sqrt(T_hot / electron_mass)`.
The hotter node supplies both pressure and temperature. Zero flux needs
no donor. The implementation takes a scaled downward root of the squared
cap. The signed limited flux feeds both the energy and entropy equations.

Without limiting, each face produces conductive entropy at the rate
`H[i](1/Tₑ[i+1]−1/Tₑ[i])=κ(Tₑ[i]−Tₑ[i+1])²/(dx Tₑ[i] Tₑ[i+1])`.
With limiting, use the actual flux in the first expression.
At each stage the exact deposited density must satisfy
`dt*(κ[i−1]+κ[i])*(γ−1) < dx²*n[i]` using classical face coefficients.
For constant κ this is `2*dt*κ*(γ−1) < dx²*minimum(n)`. This gives a positive center weight in
the forward-Euler diffusion row with frozen density. The coupled RK4
update also checks each intermediate and final stored internal energy
for positivity. Resolve coupled modes with the timestep as usual.

`quasineutral_inertial_diagnostics(model).conduction` reports the signed
nodal heat rates and nonnegative entropy rate at the synchronized state.
Aligned or limited models also report `face_conductivity` before limiting
and the signed `face_heat_flux` after limiting, oriented toward the next node.
`quasineutral_inertial_state(model).conduction` records `last_nodal_heat`,
`last_entropy_production` and `cumulative_entropy_production`. Positive
nodal heat denotes gain. Each face entropy rate is rounded to 128
significant binary digits before summation. The RK4 quadrature and
cumulative sum use exact arithmetic on these rates. The nodal heat
balance uses the fluxes directly.
`last_other_internal_work` integrates the other internal-energy terms,
including any Joule heating. The signed `last_internal_rounding` is the
final stored internal-energy change minus both ideal work terms. It
measures storage of the complete internal-energy update from the rounded
RK stages, where all terms are added before one rounding at each node.

## Reference campaign

`julia --project=. benchmark/quasineutral_inertial_reference.jl` checks
uniform drift with tensor friction against a matrix exponential, entropy
production of aligned heat against exact integrals, and warm two-ion waves
against the linear symbol of each shape and the continuum. A moving frame
checks advection with TSC and PCS. `benchmark/aligned_heat_reference.jl`
checks the saturated face flux. Both passed at
`4c40de80` in [run 50443739132](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/50443739132).

## Restart and qualification

Raw checkpoints and archives retain the synchronized populations including
weights, IDs and tags, the two magnetic arrays, optional internal energy,
clock and energy receipts. Restore verifies the configuration, reconstructs
density and electric and electron-velocity fields from the saved primitives,
and checks the endpoint energy before swapping the complete state.
The initial and preceding magnetic energies must each include at least
`L Bₓ²/2` from the fixed longitudinal field. With adiabatic electrons the
thermal energy of both states must be positive. These bounds also apply
when no opening state was saved for replay. The default archive description
names the configured spline.

The following numbers apply to CIC. TSC adds 15 and PCS adds 30.
Both store the shape in the configuration and use a distinct policy.
With zero conductivity, collision-free models keep schema 1 and models with
positive collision rates keep schema 2. Schema 2 adds the collision rates
and the exact Joule receipts. Conducting models use schema 3 without
friction and schema 4 with scalar friction. Both add the represented
conductivity and latest conductive heat, internal-energy rounding and
entropy history. Active anisotropic drag uses schema 5, or schema 6 with
conductivity. These store the represented rate pairs, signed work and
ion impulse and the latest opening particle phase space, magnetic field
and internal energy. Restore replays that RK4 step to check the stored
endpoint and latest work receipts. It also verifies that cumulative
signed work closes against cumulative Joule heating.

For aligned heat, schemas 7, 8 and 9 correspond to no drag, scalar drag
and tensor drag. Limited scalar heat uses 10–12 in the same order and
limited aligned heat uses 13–15. These policies keep one opening state
per accepted step, shared with tensor drag when present. Restore
recomputes the four thermal and magnetic stages, all ion coordinates
and velocities, Joule work, nodal heat and entropy before publication.

The destination selects the schema and must match the source
configuration. Restore verifies the global zero sum of conductive
transfer and reconciles the signed internal-energy work and rounding
with the stored change. Joule and entropy histories require
`0 ≤ last ≤ cumulative`, both zero at initialization and equal after the
first step.

Runtime qualification needs independent warm and cold dispersion,
multispecies force and drifting-ion friction comparisons, the massless
limit, seam refinement, late rollback and fresh-process restart. Compare
each spline against a dense response on two- to six-node rings, including
knots, coincident wrapped nodes and oppositely drifting populations. For
conductive heat, an even ring with uniform stationary ions, zero field and
alternating internal-energy perturbations gives a pure diffusion mode with
decay rate `4κ(γ−1)/(n dx²)`. The centered pressure gradient vanishes for
this mode. Compare to classical RK4 with the represented stage rounding,
then exercise nonuniform density and simultaneous friction. For aligned
heat, check zero, oblique and transverse fields, both sides of the Spitzer
threshold, hot-side reversal at the seam and rejection of altered opening
data or receipts in every drag mode. For tensor
drag, compare parallel and perpendicular drifts and an oblique field
against the projector, including rank-one rates, zero-field admission
and rollback, and raw and archive replay. The cyclic solve uses a linear
number of exact arithmetic operations. A step rounds each position,
velocity and field value once. It first uses double-double numbers with an
error bound, and exact fractions only where a rounding is uncertain.
`benchmark/model_steps.jl quasineutral_inertial` measures a complete step.
Longer runs and larger meshes still need resource qualification. Higher-dimensional
and nonperiodic geometries, additional closures, and
rank and device implementations remain open.
