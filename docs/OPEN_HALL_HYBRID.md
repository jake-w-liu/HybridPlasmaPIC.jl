# Synchronous open Hall hybrid

`OpenHallHybrid` is a serial CPU hybrid PIC model in D2 or D3 with Float32 or
Float64 state. It carries mobile positive ions with CIC, TSC or PCS shapes and
fluid electrons. Each x face can absorb or reflect ions, and the
transverse axes are periodic. Fields use the mixed SBP/Fourier operators of
[`MixedShockOperators`](MIXED_HALL_OPERATORS.md) with the restrictive
perpendicular face space `Bx = Jx = 0`, or with a
[uniform normal field](#a-uniform-normal-field) through both faces. The differentiated
Jx and divergence pass configured residual gates; they are not exact operator
identities. The model supplies full nonlinear Hall and pressure induction and
is separate from the reduced `PerpShock`.

Electrons are isothermal by default. With `PolytropicElectrons(pe0, n0, γ)` they are adiabatic,
and their pressure `pe0 (n/n0)^γ` also follows from the density. The [axial current-inertia policy](#axial-electron-current-inertia)
adds the leading constant-coefficient inertia term on singleton transverse
grids. [Ohmic induction](#axial-ohmic-induction) can use the same grid
with or without current inertia. [Mixed Ohmic induction](#mixed-ohmic-induction)
also supports transverse structure, a normal field and polytropic electrons
without current inertia. With `EvolvingElectrons`, the model
advances a scalar pressure with optional interior conduction and Robin or
prescribed heat at each face; see
[evolving electron pressure](OPEN_HALL_EVOLVING_PRESSURE.md). The MPI pencil
counterpart is [live ions on mixed Hall pencils](DISTRIBUTED_MIXED_HALL_PIC.md).

The reservoir uses prescribed material laws and optional thin ion sheaths.
Transparent Hall outflow, stability guarantees, self-consistent sheath
fields and full open-boundary energy closure remain outside this model.

## Construction and phase

```julia
model = OpenHallHybrid(op, physics, species, sources;
    rng, max_levels, max_births, max_particles, max_draws,
    targets, sat_speeds, shape = CIC(), ion_boundary = (:absorbing, :absorbing),
    ion_sheath_potential = nothing, pressure_force = :pressure_gradient)
```

- `op`: a `MixedShockOperators(n, L)` of the grid precision `T`.
- `physics`: `HybridModel` with `IsothermalElectrons`, `PolytropicElectrons` or `EvolvingElectrons`
  (γ > 1 in the last two), `ηH = 0` and a positive `nfloor`. Positive `de2`
  requires the axial isothermal policy. Positive `η` requires isothermal or
  polytropic electrons. Both coefficients default to zero.
- `species`: 1 to 65536 ordinary `Vector`-backed `ParticleSet`s of precision `T`.
  Charges, masses and population order stay fixed.
- `sources[s] = (left, right)`: a pair of `OpenHallReservoir{T}` records. Each
  binds density, inward normal drift and spread, two tangential drifts and
  spreads, a positive macro weight and a `UInt32` tag.
- `ion_boundary` selects `:absorbing`, `:specular` or an absorption
  fraction independently for the two ion faces. Reflecting faces require
  zero represented source flux.
- `targets`: two constant tangential B targets; `sat_speeds`: nonnegative SAT
  face coefficients. By default each coefficient is the mean inward drift of the
  sources at its face, or zero for an outflow; see
  [the magnetic penalty](#the-magnetic-penalty-at-an-inflow). An inflow into a
  supplied `B` needs `targets`. The default B seed is the exact convex interpolation
  between the targets with Bx = `normal_field`. A supplied `B` is copied and must pass the
  direct constraints at `init!`; it is never silently projected.
- `normal_field`: a [uniform Bx](#a-uniform-normal-field) through both faces, by default zero.
- `shape`: `CIC()` (default), `TSC()` or `PCS()`. Moments
  and the Boris gather use the same tensor-product stencil. Normal weights that
  fall beyond the first or last node fold onto that endpoint. At the lower wall,
  TSC gives 7/8 and 1/8 to the first two nodes, PCS gives 5/6 and 1/6. The shape is
  fixed for the model's lifetime and is bound in restart.
- `namespaces`: distinct 16-bit species namespaces, default `0, 1, ...`.
  Particle IDs must be nonzero and unique within the 48-bit index; prepare them
  with `assign_global_particle_ids!`. The model never rewrites IDs.
- `rng`: a `Xoshiro` or `MersenneTwister`. It becomes model-owned; do not draw
  from it externally.
- Required limits `max_levels`, `max_births`, `max_particles`, `max_draws`.
  Birth and particle limits count every predicted birth before exits. No limit
  grows or truncates a batch; exceeding one rejects the step.
- Tolerances: `field_rtol = sqrt(eps(T))`, `field_atol = 0`, projection, state
  and work relative tolerances `100eps(T)` with absolute ones 0,
  and `log_bits = precision(T) + 16` (at most 4096).

Fill positions, velocities, weights and IDs, then call `init!(model, species)`
once. Initialization draws nothing and does not prime velocities. To reset,
construct a new model. Advance with `step!(model, species, dt)` or
`step!(model, dt)`. A nonnegative finite `dt` must survive conversion to `T`.
`dt = 0` leaves all physical, source, RNG and report state unchanged. External
mutation of a ready model is unsupported.

## Barotropic pressure force

For isothermal or polytropic electrons, `pressure_force=:enthalpy_gradient`
uses the [specific enthalpy gradient](MIXED_HALL_OPERATORS.md#barotropic-pressure-force)
in Ohm's law. The default `:pressure_gradient` divides the pressure gradient
by density. Evolving pressure requires that default.

The serial model uses the chosen force in the initial fields, every trial
and accepted field stage, the Boris kick and the deposited endpoint. The
same choice applies to a specular wall in a normal magnetic field. The
magnetic target current, SAT penalty, projection gates and separate Ohmic
and current inertia terms are unchanged. Boundary enthalpy in the energy
ledger still uses the physical enthalpy density, independent of the
additive constant chosen for the force. This discretization alone gives
no conservation or shock convergence guarantee.

Run `julia --threads=1 --project=. benchmark/open_hall_enthalpy.jl` for
a manufactured force and a short paired inlet test. On Julia 1.13.5 in
Float64, the manufactured cubic enthalpy gave maximum x-force errors
`dx²/8` in the interior and `(3dx−dx²)/8` at the faces to rounding on
16, 32 and 64 cells. The projected magnetic rate stayed below 2.2 × 10⁻¹⁴
RMS with the enthalpy gradient.

The paired test loads an 8 × 4 box with 1% He++ and a 65° field. At
initialization, setting the bulk velocity to zero at fixed deposited
density isolates the pressure source in the projected magnetic rate.
The live steps use the original velocity. The last column measures the
difference between the two magnetic fields after ten steps of 0.01.
Each value averages the vector RMS over all nodes for seeds 17, 43 and 101.

| Cell width | Proton and He++ markers per cell | Source with −Dp/n | Source with −Dh | Magnetic difference |
| ---: | ---: | ---: | ---: | ---: |
| 0.5 | 64 + 16 | 0.01850 | 2.99 × 10⁻¹⁷ | 0.001995 |
| 0.5 | 20 + 5 | 0.05366 | 5.42 × 10⁻¹⁷ | 0.004256 |
| 0.25 | 64 + 16 | 0.07894 | 1.81 × 10⁻¹⁶ | 0.005468 |
| 0.25 | 20 + 5 | 0.22948 | 2.98 × 10⁻¹⁶ | 0.012726 |

The [paired measurements and independent checks](../benchmark/measurements/oblique_pressure_2026_12_28/README.md)
show that the early field responds to this choice, but the test ends before the
profile comparison and cannot explain its discrepancies.
[Case 42](../validation/42_preisser2020_oblique_shock/README.md) and
[case 46](../validation/46_oblique_shock_mesh/README.md) retain the default
policy, original comparisons and unresolved discrepancies.
The [full Case 42 enthalpy run](../benchmark/measurements/oblique_pressure_2026_12_28/README.md#full-four-run-comparison-with-the-enthalpy-gradient)
passed all twelve internal checks and still failed the same six
comparisons with published data.

[Upstream wave packets](../benchmark/measurements/oblique_upstream_2026_12_28/README.md)
on the alternating branch of the centered difference travel toward the
inflow. A paired wall and escape experiment found 84.79–97.96% of the
upstream vector difference power above half the axial Nyquist frequency.
This result covers times up to 6. Its effect on the averaged downstream
profiles at ages 20–40 remains unresolved.

## Completed external interval

All of x, v, B, E and the moments are synchronous integer-time values. One step
is a first-order Lie map:

1. Hold the old moments n and ui fixed and advance B with the nonlinear mixed
   Hall right-hand side, tangential SAT and a projected RK4 controller.
   The default evolving closure advances pressure in the same stages
   with electron enthalpy inflow and outflow. The
   [planar donor option](OPEN_HALL_EVOLVING_PRESSURE.md#coupled-planar-warmcold-pressure)
   uses donor SSP stages with the accepted longitudinal velocity and
   density held fixed over the field macro step. It supports scalar diffusion
   with an optional hot-donor cap and finite-capacity Robin face heat at
   nonnegative pressure. The
   [multidimensional donor option](OPEN_HALL_EVOLVING_PRESSURE.md#coupled-multidimensional-warmcold-pressure)
   uses the resolved graph and couples its pressure to magnetic induction.
   It supports scalar or positive-stencil tensor diffusion and shares one
   finite heat reservoir across the nodes on each active x face.
2. Complete E from the accepted B and the same frozen moments. Gather at the
   old positions and apply the Boris velocity map for the whole duration.
3. Transport at the post-kick velocity through the configured x-face laws.
   A face reached exactly at the end of the step applies its law. Transverse
   motion wraps. Reservoir births drift only for their remaining age, using
   their sampled velocities.
4. Deposit endpoint moments and complete pressure, current and Ohm fields.
   Particles, fields, source state and clocks publish together only after every
   check passes.

Surviving particles keep their order and newborns follow in species, left,
right and birth order. A particle that is born and exits in the same step
counts as both and consumes its ID; IDs are never reused.

Moments divide the exact shape-weighted charge and momentum by
`H[ix] * prod(dx_transverse)`. Every node needs finite n, momentum and ui and
`n >= nfloor`; there is no clipping.

## The magnetic penalty at an inflow

At a face where plasma enters with the speed `V`, a disturbance `b` of the tangential
field gains the energy `V b²/2` per area and time. The penalty with the coefficient `s`
removes `s b²`. The energy of small waves on a uniform plasma therefore stays bounded for
`s ≥ V/2`. With a smaller coefficient, waves can grow at the face without limit.

`benchmark/open_hall_waves.jl` compares the model with a separate solution of the linear
equations for a uniform field `By = 1` between two open faces. All 28 settings agree within
2e-4 in [this run](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/51311440653).
Time is in inverse ion gyrofrequencies, and `ky` is the wave number along the face.

| `V` | `ky` | growth rate at `s = 0` | at `0.45 V` | at `V/2` | at `V` |
|---:|---:|---:|---:|---:|---:|
| 1.5 | 0.5 | 0.351 | 0.0074 | none | none |
| 1.5 | 1 | 0.122 | 0.0047 | none | none |

The default `s = V` is twice the limit. A smaller coefficient can be set explicitly, for
example where the field at the face is zero.

A face also reflects waves that arrive from inside. Without a flow, a whistler packet with
the wave numbers `(kx, ky)` returns with this part of its energy:

| `(kx, ky)` | `s = 0` | `s = 0.5` | `s = 2` |
|---|---:|---:|---:|
| (1, 1) | 1.00 | 0.59 | 0.75 |
| (1, 0.5) | 1.00 | 0.59 | 0.82 |
| (2, 1) | 1.00 | 0.52 | 0.72 |

No coefficient makes the face transparent, so waves must be damped before they reach it, or
the run must end before they return.

## A uniform normal field

`normal_field = Bn` adds a uniform field along x, `B = Bn x̂ + b`, for oblique shocks. Bx equals
`Bn` at both faces at all times. Each face must be a specular wall or an inflow with magnetic
targets and a positive penalty. Outflows, partial or sheathed ion faces, donor pressure and
current inertia are refused. Constant resistivity uses the mixed policy.

The Hall term now carries the energy `Bn (Jy by + Jz bz)/n` through a face, with the difference
`b` from the target. The penalty cannot bound it, because the current contains the slope of `b`.
Two rules replace it:

- **Inflow:** the current of the face row is `J = curl B + (b × n)/H`, with the outward normal `n`
  and the SBP weight `H`. This is the adjoint of the curl in the SBP norm. The power of the
  field is then exactly `−J·E`, without a face term, and the Hall force does no work. The face
  reflects whistlers, so they must be damped before they reach it, or the run must end before
  they return.
- **Wall:** electrons do not cross field lines there, so `−u_e × B = 0` and only the pressure
  leaves an electric field, `E = −∇pe/n` or the selected `−∇h`. The sheath takes up its
  part along the wall. Such a wall conducts, so a current may cross it, and the
  projection leaves `Jx` free there.

At every specular wall, with or without a normal field, the electrons carry enthalpy through the
face only with the current, at the local pressure. No ion crosses the wall, so the mean ion velocity
of its row does not count. This holds for all electron laws, including
when a sheath is present and the absorption fraction is zero. Older
[sheath configurations](CHECKPOINT_MIGRATIONS.md#reflecting-faces-with-a-sheath)
without this policy are rejected on restore.

These rules were chosen from the growth rates of small waves on a uniform plasma of cold ions
between two faces: 1404 settings with `Bn` from 0.1 to 0.9, inflow speeds up to 3.3, penalties
from half the speed, three meshes and wave numbers up to 4. With them no wave grows faster than
the rounding, 1e-13. With the plain current at the inflow, or
with the electric field of the interior at the wall, waves grow at rates up to 0.3. This is a
linear result for a uniform plasma. The tests check the energy balance of the discrete model.
The model itself follows separate linear solutions within 7e-4 in 16 settings of
`benchmark/open_hall_waves.jl`, with `Bn` of 0.42 and 0.9, with and without an inflow, and beside a
wall. [None of these waves grows](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/51355621595).

## Axial electron current inertia

Set `HybridModel(IsothermalElectrons(Te); de2=...)` with a positive resolved
coefficient in grid precision. Use a D2 or D3 mixed grid with singleton
transverse axes and stored `Bx = 0` at every node.
Magnetic targets seed the default field, and the [penalty](#the-magnetic-penalty-at-an-inflow)
pulls the field at an inflow towards them.
The ion face laws and particle reservoirs retain their own settings.

This policy uses a constant reference electron inertial length squared.
The equations below use `η = 0`.
With the longitudinal closure and the Hall force in the ideal Ohm field
`E₀`, it keeps the term `de2 ∂t J` on the interior tangential rows.
Let `D` be the same one-sided/centered SBP derivative used by curl and
`H` its diagonal norm. Faraday gives `∂t Jₜ = D² Eₜ`, so the actual
electric solve is

```text
(I - de2 D²) Eₜ = E₀,ₜ  at the interior x nodes
Eₜ = E₀,ₜ               at both x faces
Ex = E₀,x               at every node
```

The penalty `S` of a face adds its own current, and the electrons resist that
current too. The source `de2 curl(S)` therefore joins `E₀` in the interior row
beside the face. With this term, the penalty takes exactly the power `s b²` out of
the field energy below. For a uniform flow that enters with the speed `V` at the right
face, a disturbance `b` of the field obeys

```text
d/dt (bᵀHb + de2 JᵀHJ)/2 = V (b_right² - b_left²)/2 - η JᵀHJ - s b_right²
```

where the products of `J` leave out both faces. The energy of small waves is thus
bounded for `s ≥ V/2`, as without inertia and resistivity. Without a penalty, nothing
pulls the field at the inflow back to its target.

The face condition supplies the ideal tangential electric trace and leaves
a current-energy reaction at the two boundary rows. Multiplying the
interior rows by `H` makes their matrix the principal interior block of
`H + de2 Dᵀ H D`, which is positive definite. The two parity chains of its
interior stencil share one cached exact factorization for both components.
The solved field is rounded once per interior node. Completion and the
stage RHS check the represented interior residual using the projection
relative and absolute tolerances. The final Faraday rate uses that electric
field. Axial field and rate projections must preserve the represented
transverse rows and retain zero longitudinal field or rate.

The model uses the same solve at each RK stage and when completing the
integer-time electric field for the ion kick and the accepted endpoint.
The active field energy is `∫ (|B|² + de2 |J|²)/2` with the existing SBP
weights. The signed outward inertia work rate at each face node is
`-de2 * V_face * J⋅∂t J`, where `V_face` includes the half axial SBP
weight and the transverse face area. Adding this to the electromagnetic
Poynting term pairs the active field power with `∫ J⋅E₀`. The exact
stored-field ledger includes the remaining differentiated and time-integration
defects.

`open_hall_diagnostics(model).electron_inertia` reports the current
energy and the latest signed change, per-face outward inertia work,
electromagnetic Poynting work and worst accepted represented equation
residual. With inertia active, the existing field ledger's
`delta_magnetic` carries the extended field energy change,
`outward_poynting` carries both boundary terms, and `sat_work` is the work
of the penalty. The top-level
`magnetic` diagnostic remains the ordinary magnetic energy.

Checkpoint and archive records bind the coefficient and trace policy.
Their latest witness stores the opening B and frozen density and ion
velocity, along with the two face receipts. Restore replays the accepted
coarse/fine field segments, checks the magnetic endpoint and signed work,
and verifies the completed electric field and total endpoint energy before
publishing. The inertia policy adds 8192 to the corresponding
isothermal payload schema. It covers axial reference current inertia.
A density-dependent inertia coefficient, the convective electron momentum
terms and transverse magnetic structure require additional boundary and
work equations.

## Axial Ohmic induction

Set `HybridModel(IsothermalElectrons(Te); η=eta, de2=de2)` with positive
resistivity, optional nonnegative inertia and the axial grid and face
conditions above. The transport coefficient acts only at interior nodes.
The time-varying tangential face values come from the ideal Ohm law.

```text
(I - de2 D²) Eₜ = E₀,ₜ + η Jₜ      interior
Eₜ = E₀,ₜ                          both x faces
Eₓ = E₀,ₓ                          all nodes
```

Faraday advances with the full electric field. The ion kick removes the
direct interior `η J` term before rounding the force. This cancels the
opposite collision force on the ions and retains the inertial response.
The completed public electric field keeps the resistive contribution.

Several ion species share the friction by the squares of their charges.
Species `s` feels the force density `-κ q_s² n_s (u_s - u_e)` with
`κ = η n²/P`, `n = Σ q_s n_s` and `P = Σ q_s² n_s`. The opposite force acts
on the electrons, so the resistive field becomes

```text
E_R = η (J + G),     G = (n/P) Σ q_s² n_s u_s - Σ q_s n_s u_s
```

at the interior nodes, also along `x`. Species `s` is pushed by `E - R_s`
with `R_s = (n q_s/P) η (J + n u_s - Σ q_s n_s u_s)`. The total momentum of the
ions then receives no friction, because `Σ q_s n_s R_s = n E_R`. The magnetic
flow uses the opening moments of each species. A step must satisfy
`dt η n² q_s²/(P m_s) ≤ 2`, since a longer one would overshoot the common
velocity by more than the initial difference.

For the purely diffusive linear part with fixed electric traces, the
largest eigenvalue of the interior negative second derivative is bounded
by `1/Δx²` from the SBP absolute row sums. Current inertia maps its
eigenvalues to `λ/(1 + de2 λ)`. The controller requires each coarse
segment of length `δ` to satisfy `δ η/(Δx² + de2) ≤ 2`, inside the RK4
negative-real stability interval. The coupled field error check still
compares the coarse proposal against two half segments.

The isothermal reservoir receives `η |Jₜ|²` integrated over the interior
SBP volumes and the accepted RK stages. With several species it receives the
heat `κ Σ q_s² n_s |u_s - u_e|²` of the whole friction instead, and
`ohmic.last.ion_friction_work` reports the work on the ions. The field ledger's `current_work`
includes this loss and the ideal current work. The total plasma energy
residual includes the outward heat once. Rounding and time integration
defects remain visible in the field ledger.

`open_hall_diagnostics(model).ohmic` reports the rate bound and cumulative
heat and ideal current work. After an advance, `.last` separates positive
outward heat, negative magnetic work, ideal current work and the largest
electric equation residual. Checkpoint restore replays the last accepted
segments and checks the cumulative heat for nonnegativity and consistency
with the last increment. It does not reconstruct earlier segments.
The layout adds 32768, independently of the inertia and ion wall offsets.

## Mixed Ohmic induction

With `de2 = 0`, a positive `HybridModel.η` also works with transverse structure,
a uniform normal field or polytropic electrons. In units of the ion inertial
length `d_i` and Alfvén speed `V_A`, this coefficient is the magnetic
diffusivity divided by `V_A d_i`. It multiplies the normalized curl of B.
Converting a dimensional electrical resistivity requires the electromagnetic
unit convention of the source.

All three components of the interior field satisfy `E = E₀ + η (J + G)`,
with the species velocities, `G` and `R_s` defined above. Each ion receives
`E − R_s`. Both x faces retain their ideal electric field, including the
target or wall law when a normal field is present. The dissipated heat
leaves the model through an external reservoir. The pressure still follows
the selected density law. The magnetic ledger records the work of the
projection separately from the current and boundary work.

For the diffusive part alone, let `C` be curl and `P` restrict to the interior.
The boundary term vanishes for the resistive field. Summation by parts then
gives `−η C* P C`, where the adjoint uses the SBP volume weights. Each squared
curl component is bounded by twice the sum of the two squared derivatives.
The interior x derivative has norm at most `1/Δx` with the half-weighted end
nodes. Each periodic derivative has norm `k_max`, the largest magnitude of
its stored wavenumbers. The orthogonal projection onto admissible rates
cannot increase the norm. The controller therefore requires
`δ · 2η (1/Δx² + Σ k_max²) ≤ 2` for each coarse segment of duration `δ`.
The independent step-doubling check still applies to the coupled evolution.

`open_hall_diagnostics` reports scope `:mixed_ohmic_reservoir` with the same
work and heat entries as the axial policy. A restart checks for zero
opening friction at the faces and for `η S ≥ |η G|² / η` in the interior
before replay. This inequality keeps the local heat
`η |J|² + 2 J·(η G) + η S` nonnegative for any current.

## Stationary ion walls

Set `ion_boundary=(:specular, :absorbing)` for a reflecting left wall and an
absorbing right outlet. Specular reflection reverses only the normal ion
velocity. It preserves the ion's kinetic energy exactly. A particle
starting on a wall with outward velocity reflects at time zero. A
final-time reflection stores the inward velocity. With two reflecting
faces the exact axial drift counts repeated crossings by quotient and
remainder. A particle that reflects at one face can exit through the
opposite absorbing face in the same interval.

A newborn from an absorbing face uses the same trajectory during its
sampled age. Its birth receipt records the sampled momentum, and any
return exit records the outgoing momentum. Magnetic SAT and electron
heat laws have independent controls.

`open_hall_diagnostics(model).source.ion_wall` gives the latest opening
ion momentum and the `last` and `cumulative` wall receipts by species and
face. The signed wall impulse is negative at the left face and positive
at the right. Plasma momentum gains the opposite impulse. The receipts
also include the number of contacts and signed and absolute normal
position rounding, attributed to the final reflecting face of each
retained reflected particle. Outlet events stay in the separate exit
ledger and the stationary wall does zero kinetic work.

Set `ion_boundary=(0.25, :absorbing)` to absorb one quarter of the
incoming marker weight at each left contact. Numeric zero and one select
the specular and fully absorbing laws. A partial contact rounds the
surviving weight once to grid precision, reflects its normal velocity
and retains the same marker ID and tag. The represented difference in
weight carries the incident charge, kinetic energy, and signed normal
and tangential momentum into the wall. Reflection transfers only normal
impulse. If the positive remainder rounds to zero, the full incident
record leaves as an exit. Contact order applies to both old and newborn
particles. The partial law uses no random draws.

`max_ion_wall_contacts` bounds the reflections and depletions on each
trajectory when a fractional face is active. Exceeding it rejects the
interval before particles, fields, clock or RNG state are published.
The partial wall rows expose `reflection`, `absorbed`, `incident_mass`,
`absolute_mass_rounding` and `depletions`. The absorbed receipt counts
nonzero weight losses on surviving records. The separate exit count
counts whole records, including depletions. The signed external energy
term subtracts both classes of kinetic loss from birth energy.

### Prescribed thin ion sheath

Set `ion_sheath_potential=(Vleft, Vright)` to prescribe the signed
material-minus-plasma potential on each x face. A zero or `nothing` entry
selects the bare material face. For example, use
`ion_boundary=(0.25, :absorbing)` and `ion_sheath_potential=(V, 0)`
to impose a barrier in front of a partially absorbing left face. The
active sheath face requires zero represented ion injection. Births from
the opposite face obey the sheath during their remaining flight.

The first and later wall contacts use the exact post-kick
species factors and incident normal kinetic energy. At a face with
potential `V`, compare `m vₓ²/2` with `q V`. At or below the barrier an
ion reflects specularly before reaching the material. An admitted ion
has material normal kinetic energy `m vₓ²/2 − q V` and its original
tangential kinetic energy. The material applies its absorption fraction
to the incident weight. A remaining marker leaves the idealized sheath
with the reversed plasma-side normal velocity and its original tangential
velocity. The sheath has zero transit time, including a contact at the
end of the step. The contact limit also counts complete exits.

Sheath wall rows retain the bare-material channels under `wall` and
report `blocked_contacts`, `blocked_charge`, and the normal energy of the
blocked ions. `collected_normal_energy` is the plasma-side normal energy
of collected weight. `material_normal_energy` and `material_energy`
are the normal and total arrival energies. `sheath_work` is the signed
work on collected ions, `−V * collected_charge`. Therefore the material
arrival energy equals the plasma-side kinetic loss plus sheath work.
The loss and recoil in the particle balance use plasma-side momentum
and energy. The same receipts cover full absorption and remainder
depletion. A negative potential accelerates positive ions toward the
material.

Checkpoint and archive restore bind the prescribed potential and material
fractions and verify the signed work, barrier receipt and collected
energy identities. For blocked normal energy K, total reflected normal
impulse I and barrier qV > 0, same-side impacts give 8mK² ≤ qV I².
When every reflection is blocked, I² ≤ 8MK, where M is the blocked
mass. A single reflection requires equality. The [turning and flux
checks](../benchmark/measurements/hall_turns_2026_12_27/README.md) include zero-weight
contacts and both signs of charge.

The thin law is a stationary numerical boundary
with prescribed potential. Self-consistent sheath fields, electron
currents, finite sheath flight time and material evolution remain open.

## Field controller, work and limits

Each RK stage uses the exact original-duration expression with one final
rounding (`:exact_original_duration_rk4_v1`). Intermediate and final magnetic
candidates are projected. Each segment compares one full map with two half maps
using the exact infinity-norm difference and accepts the two-half result, with
no extrapolation or global error bound. A failed trial restarts the whole
duration at the next dyadic level, so a level budget `L` allows at most
`2^(L+1) - 1` segments and 12 field projections per segment. Each half map must
pass `_require_resolved_dt` (a nonzero half of at least `2floatmin(T)`). Only
the controller's own error, nonfinite and projection failures trigger a retry;
other errors propagate. An Ohm field that underflows as a whole rejects the step;
see [mixed operator qualifications](MIXED_HALL_OPERATORS.md).

`max_draws` bounds the stock uniform requests, including normal and
negative-drift rejection draws. Exhaustion rejects the step; the distribution is
never truncated and the stream is never reseeded.

`open_hall_diagnostics(model)` returns detached exact particle and source
totals, represented-grid versus particle charge, stored-norm versus declared
geometry, kick energy minus work, per-species and per-face birth and exit
exchanges, and fixed-`log_bits` energy intervals. The boundary enthalpy of
isothermal and polytropic electrons is an endpoint trapezoid estimate; the
evolving closure reports its stage quadrature. The logarithms of isothermal
electrons are enclosed by intervals. The energy `pe/(γ − 1)` of the others is
the exact sum of the stored pressures. The total energy residual includes reservoir, coupling,
spatial and time terms and is not identified with numerical error alone.

## Restart

Save only an initialized model at a completed step boundary:

```julia
save_checkpoint("hall.chk", model, species)
load_checkpoint!(model, species, "hall.chk")

archive_run("hall.run", model, species; rng_seed = provenance_seed)
load_archive!(model, species, "hall.run")
archive = load_archive("hall.run")  # inspect without restoring
```

The raw checkpoint is written atomically without a checksum. The archive uses
run container schema 4 with a SHA-256 checksum; `load_archive!` verifies it and
then runs the same restore as `load_checkpoint!`. `rng_seed` is provenance only:
continuation uses the saved RNG state.

The payload schema depends on the shape and thermal policy
(`src/io/open_hall_checkpoint.jl`):

| Thermal policy | CIC | TSC |
| --- | --- | --- |
| Isothermal or polytropic | 1 | 8 |
| Evolving pressure, no conduction | 2 | 9 |
| Scalar conduction, insulated faces | 3 | 10 |
| Robin bath | 4 | 11 |
| Constant prescribed face heat | 5 | 12 |
| Fixed-axis (diagonal) conduction | 6 | 13 |
| Capped field-aligned conduction | 7 | 14 |
| Affine prescribed face heat | 15 | 16 |
| Relaxing Robin bath | 17 | 18 |
| Flux-limited field-aligned conduction (`electron_mass`, `alpha`) | 19 | 20 |
| Finite-capacity Robin bath | 21 | 22 |
| Planar adiabatic donor pressure | 66 | 73 |
| Planar donor pressure with scalar diffusion | 67 | 74 |
| Planar donor pressure with finite-capacity Robin faces | 85 | 86 |
| Multidimensional adiabatic donor pressure | 514 | 521 |
| Multidimensional donor pressure with scalar diffusion | 515 | 522 |
| Multidimensional donor pressure with positive-stencil tensor diffusion | 1539 | 1546 |
| Multidimensional donor pressure with finite-capacity Robin faces, with optional scalar diffusion | 533 | 534 |
| Multidimensional donor pressure with finite-capacity Robin faces and positive-stencil tensor diffusion | 1557 | 1558 |

PCS adds 2048 to the corresponding CIC schema, preserving all wall and
thermal policy offsets. Axial current inertia adds 8192 and Ohmic induction
adds 32768. Ohmic induction with several ion species adds a further 65536.
Mixed Ohmic induction adds 262144 to the corresponding Ohmic layout.
The enthalpy gradient adds 524288 and records
`pressure_force = :barotropic_enthalpy_gradient_v1` in the configuration
and diagnostics. Both restart formats require the same force policy.
The default retains the original schema and configuration.
`test/models/open_hall_checkpoint_schema.jl` and
`test/models/open_hall_mixed_ohmic.jl` check these numbers.

Ohmic runs with several ion species store
`friction_policy = :charge_square_species_drag_v3`. V1 formed the field
from a difference of two bulk fluxes. V2 suppressed that difference when
all species had zero drift relative to the rounded moments. V3 resolves
nearby velocities from the [individual deposits](EVOLVING_ELECTRONS.md#friction-with-several-ion-species)
even when the total flux has rounded. A raw checkpoint or archive with
either older policy must match the electric field computed by its writer
exactly. Restore then completes the synchronous electric field with v3
and retains the original particles, magnetic field, reports and opening
work. The next save uses v3. A continued trajectory can therefore differ
from a run under the older policy. The
[restart checks](../benchmark/measurements/species_friction_totals_2026_12_27/README.md)
cover both policies at initialization and after a step.

When policies combine, a finite-capacity bath takes precedence, followed by
flux-limited conduction, relaxing Robin, affine heat, aligned conduction,
directional conduction, and a constant bath. A reflecting ion face adds
128 to the selected payload schema and binds the pair of ion face laws.
A normal field adds 131072 and binds its value and the rule of each face.
A partial face adds a further 4096 and binds the represented fractions,
contact limit and exact absorption and reflection receipts. An active
ion sheath adds 16384 to the specular-face layout and binds the potential,
material law and sheath receipts.
An active donor hot-donor heat cap adds 256 and binds its represented
electron mass and saturation coefficient.

The payload holds the fixed configuration, the ordered particles (positions,
three velocities, weights, IDs, tags, q and m), every `HybridFields` role, the
clock and last report, the exact source and energy ledgers, any thermal,
conduction, bath and ion wall histories, and the full RNG state with a
runtime stamp.
Private plans, trial solutions and buffers are not saved.

Restore requires the same configuration, shape, thermal policy, species order,
namespaces, q/m, RNG algorithm and Julia runtime. It checks the density floor,
prescribed normal field at both faces, direct constraints, pressure and heat
histories before preparing replacements. On a private copy it deposits the saved
particles again. The density and velocity must exactly match this deposit, and
the pressure, current and electric quantities must match a fresh completion.
After a step the deposited charge and energy interval must agree with the
saved report. Each species must balance its retained marker count, mass and
charge against its initial population, births, whole-record exits and
absorbed weight.
The latest and earlier face totals separately respect the direction of
crossing and any prescribed cold velocity components. A single crossing
or a fully cold birth stream has zero velocity variance.

Restore recovers the opening clock from the
reported rounding error and bounds its difference from the exact source time.
It also checks the latest birth count against each face's flux and fractional
carry. Each birth requires at least `D + 2` uniform requests for its age,
one position on each transverse axis and two tangential normal samples.
The sampler draws both normals even for a cold beam. The normal speed
sampler and rejection draws can increase this count.

At the end of the first step, the face exchanges, field work, kick, enthalpy and
energy residual must match the corresponding cumulative records exactly.
For resistive and current-inertia runs, the saved opening density, velocity
and magnetic field also allow a check of the latest opening grid charge,
energy change and boundary enthalpy. Restore subtracts the ion kick energy
and net energy of births and losses from the closing kinetic energy to
recover the opening value. Earlier field states are absent from the
checkpoint, so this replay covers only the latest interval.

Field and pressure tolerances must be attainable from the configured
absolute and relative tolerances and a finite grid magnitude. Donor
policies replay the latest pressure step from its saved opening witness,
including active conduction and finite-capacity face work. The
multidimensional replay also checks coupled magnetic induction. Specular restart validates the latest
and cumulative momentum balances and wall receipt bounds before
publishing. It stores aggregate contacts and work. Restore publishes
fields, particles, source state and clocks together. A rejected restore
leaves public state unchanged.

## Manufactured Hall induction

[`benchmark/open_hall_induction.jl`](../benchmark/open_hall_induction.jl)
compares the instantaneous Float64 rate from `mixed_hall_rhs!` and its
`project_mixed_rate!` projection with an analytic solution at fixed ion
moments and pressure. It uses 16, 32 and 64 axial intervals on [0, 1] and
eight nodes on each periodic interval of length 2π. Run it with
`julia --startup-file=no --threads=1 --project=. benchmark/open_hall_induction.jl`.

Let k be 0 in D2 and 1 in D3. Write θ = y + kz, e = (0, 1, k),
w = (0, −k, 1) and S = 1 + k². For f = sin²(πx), A = V = 1/4 and
b = A f cos θ, the prescribed state and exact rate are

```text
d = 1/n = 1 + x/2,   u = (1 + x)/2
B = e + b w,   ui = u x̂ + V e,   pe = 2 + f sin θ
∂t B = S² d b x̂ + [−u′ + S ∂x(d ∂θ b)] e
       + [−∂x(u b) − S V ∂θ b + d′ (S b ∂θ b + ∂θ pe)] w
```

Both nonlinear Hall and pressure terms survive the curl because d varies.
The exact rate obeys both face constraints since f and f′ vanish there.
The one-sided discrete derivative of f leaves nonzero w modes at the
faces. Removing just these modes preserves divergence and magnetic power.
The campaign checks this correction, every interior row, the normal rate,
and raw and projected divergence. It requires second-order interior RMS
convergence, first-order face convergence and order 3/2 in the SBP norm.

After division by S times the transverse area, the net outward Poynting
flux is u′. Magnetic power is −u′ + A(d′ − A u′/2) 3/16. In the SBP
quadrature the factor 3/8 from integrating f² becomes
1/4 + cos(2πΔx)/8 from integrating f times its two-neighbor average.
The campaign checks the discrete magnetic power, current work and net
flux and requires second-order convergence to the continuum power.
It does not advance particles or measure SAT reflection.

[The hosted run](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/49448692592/job/152216425390)
passed 137 regression checks and the six manufactured meshes. Across both
dimensions and both stages, observed orders were 2.004–2.010 in the
interior, 0.983–1.000 at the faces, 1.522–1.553 in the SBP norm and
1.986–1.997 for magnetic power.

## Tests

`test/models/open_hall_hybrid.jl` follows two steps of the isothermal model
with TSC ions, reservoirs, a reflecting face and the SAT penalty. It
compares fields, ions and receipts with independent equations, and repeats
the first step in three dimensions and single precision. It also checks the
diagnostics, both restart formats, damaged checkpoints and rejected steps.
`test/models/open_hall_current_inertia.jl` does the same in one row for
axial current inertia and resistivity with PCS ions, with and without the penalty.
`test/models/open_hall_mixed_ohmic.jl` uses a transverse sinusoid with known
longitudinal current and decay rate. A second species with opposite drift
tests the individual ion forces, the work on the ions and the heat loss.
An oblique inflow with nonuniform density separately checks the polytropic
pressure gradient, the target Poynting flux and the magnetic penalty.
`test/boundaries/open_hall_ion_wall.jl` compares specular, partly absorbing
and sheathed ion faces with exact flights in both precisions, including
repeated reflections and the contact limit. The tests of the electron
pressure are listed in
[Evolving electron pressure](OPEN_HALL_EVOLVING_PRESSURE.md#tests-and-scope).

## Measured step cost

The [paired job](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/51873909401/job/160377290599)
compared `28a97b35` with `34346e38` on Julia 1.13.5, one thread and 16 ions per cell.
The second revision reuses the particle totals already validated within one step.
For each revision and grid, the table gives the median of three fresh processes.
Each supplied its minimum step time and minimum allocated bytes across three measured
steps after one warm-up, divided by the initial number of particles. The first pair matched
the saved positions, velocities, weights, magnetic and electric fields and birth
and exit counts. Each case used 11 field stages at level zero.

| Grid and precision | Earlier μs per ion | Revised μs per ion | Earlier bytes per ion | Revised bytes per ion |
| --- | ---: | ---: | ---: | ---: |
| 33 × 16 Float64 | 1.701 | 1.586 | 510.3 | 620.3 |
| 33 × 16 Float32 | 1.528 | 1.424 | 472.5 | 526.6 |
| 17 × 8 × 8 Float64 | 2.014 | 1.881 | 488.7 | 487.5 |
| 17 × 8 × 8 Float32 | 1.862 | 1.830 | 452.2 | 451.0 |

The [allocation trace](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/51875782330/job/160383275453)
located the D2 increase in the first measured step. For Float64 the three samples
were 4.18, 9.26 and 5.10 MB before the change and 15.76, 9.25 and 5.08 MB after it.
For Float32 they were 3.87, 8.97 and 4.32 MB before and 15.45, 8.96 and 4.31 MB
after. The minima therefore came from different steps.
The [repeat](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/51877434878/job/160388610766)
at `0a756ff0` records compilation separately. The allocation gate remains open.

These times cover an isothermal step with zero resistivity. For the
[restart comparison](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/51877431997/job/160388600416),
run `benchmark/open_hall_pic_step.jl --restart` with one Julia thread. It times
initialization, steps, diagnostics and both restart formats, then checks the
complete state, diagnostics and next accepted step in a fresh process. The
second workload uses polytropic protons and He++ with oblique inflow and
`η = 1/8`. It tests continuation independently of the published shock data.
The peak memory includes compilation and all earlier work in that process.

## Package gates

Record of P32 for the [gates of every package](OPENCODE_IMPLEMENTATION_HANDOFF.md#acceptance-contract-for-every-package).
It covers the serial model with isothermal electrons, live reservoirs and
reflecting walls in two and three dimensions. Evolving pressure, electron inertia
and the wall laws belong to P33, pencils to P34 and the CUDA model to P14.

| Gate | Result | Evidence |
| --- | --- | --- |
| G1 model | pass | Equations, phases, boundary conditions, exchanges, precision and limits are in this guide. |
| G2 architecture | pass | One Hall rate, one projection and one ion push serve all closures and walls. |
| G3 discriminators | pass | [Seeded faults](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/51380610989) in the model, its operators and its energy receipts: 50 of 60 noticed. One gap was real, and a [test of a step with waves across the domain](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/51397418697) closes it. The others change a repeated check, the margin of an error bound, or a part that other files test. |
| G4 independent result | fail | [Manufactured induction](#manufactured-hall-induction) reaches its orders. Waves at the faces agree with [a separate linear solution](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/51311440653) in 28 settings. [Case 41](../validation/41_open_hall_shock/README.md#results) passed 78 of 81 original checks and [all 11 additional zero-flux checks](../validation/41_open_hall_shock/run_51974675496/README.md). The density and electron pressure differed by 7.753% and the magnetic field by 6.670% from `PerpShock`, above 5%. [Case 45](../validation/45_open_hall_shock_plane/README.md#results) passed all 69 checks over three seeds. Doubling the markers changed the mean density profile by 4.494%. |
| G5 failure | pass | `test/models/open_hall_hybrid.jl` checks that a rejected step leaves fields, ions, clock, receipts and random numbers unchanged. |
| G6 persistence | pass | The [axial](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/51876339317/job/160385062294) and [mixed](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/51876339317/job/160385062251) restart tests passed at `da442055`. The [particle deposit tests](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/51923902590/job/160537375023) rejected inconsistent moments. At `e7d90544` [fresh processes](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/51933098210/job/160566389842) reproduced the saved state, diagnostics and next step for ideal and oblique inflow from raw and archive files. |
| G7 compiler and CI | pass | [Full CI](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/51936386500) passed all eleven jobs at `a34fc618`. [Focused and quality checks](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/51873912496) passed at `34346e38`. At `da442055` the [projection and mixed Ohmic tests](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/51876339317/job/160385062251) passed 151 and 314 checks on Julia 1.13.5, including the [formerly rejected harmonic](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/51875336166/job/160381855919). |
| G8 backends | not applicable | This model is serial. |
| G9 resources and review | pending | [Case 41](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/51873906351/job/160382990272) took 10,136 s and peaked at 4,436 MB. [Case 45](../validation/45_open_hall_shock_plane/README.md#results) took 12,210 to 13,790 s per seed on three hosts and peaked at 6,093 MB. HALL-COST-001, HALL-COST-002 and HALL-AXIAL-COST-001 in the [cost record](DEEP_DEBUG_TRACKER.md) cover earlier revisions. The resource audit and axial qualification remain open. |
| G10 documentation | pending | The case guides record the failed gates and the planned checks. Qualification awaits the final measurements and the matching acceptance record. |
