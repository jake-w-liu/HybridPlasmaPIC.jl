# Evolving electron pressure in open Hall PIC

[`OpenHallHybrid`](OPEN_HALL_HYBRID.md) uses isothermal electrons by
default. Evolving electrons carry scalar pressure for an ideal massless gas
and support interior conduction and heat exchange through the two open x faces.
The planar donor policy admits cold electron pressure, including with
scalar heat diffusion, a hot-donor flux cap and finite-capacity Robin face
heat.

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

Thermal keywords of the constructor:

| Keyword | Meaning |
|---|---|
| `pe` | Initial pressure array. Fill `model.fields.pe` before `init!` to set it directly |
| `electron_inflow_pressure` | `(left, right)` inlet pressures |
| `electron_pressure_transport` | `nothing` for positive-pressure RK4, `:planar_donor` for singleton transverse axes, or `:multidimensional_donor` for nonnegative pressure on a resolved mixed grid |
| `electron_conductivity` | Interior conduction. Both donor policies accept scalar Fourier conductivity with an optional hot-donor cap. The multidimensional donor accepts a field-aligned tensor and an optional shared donor cap in its positive stencil range. The centered policy also accepts fixed-axis tuples |
| `electron_thermal_bath` | `(left, right)` face heat policy. Donor pressure admits finite-capacity Robin faces ([Boundary heat](#boundary-heat)) |
| `electron_temperature_relaxation` | Volumetric thermostat `(rate=ν, temperature=Θref)` |
| `pressure_rtol`, `pressure_atol` | Controller tolerances; defaults `sqrt(eps(T))` and `0` |

`EvolvingElectrons` must use the grid precision. The inlet pressure applies
only where the stage electron velocity enters the domain. It draws no
particles and sets no electron number flux; ion births still come from the
`OpenHallReservoir` sources.

## Pressure and boundary work

With the default pressure policy, initial and inlet pressures must be
strictly positive. At each projected Hall stage the electron velocity is
`u_e = ui − J/n`, and the stored stage pressure gives the `∇pe` term in Ohm's
law. The pressure follows the enthalpy form of adiabatic advection:

```text
p_t = −γ div(p u_e) + (γ−1) u_e·∇p
U_e = p/(γ−1),   U_t + div((U_e + p) u_e) = u_e·∇p
```

Derivatives are SBP in x and Fourier across the periodic axes. At each x face
the normal flux is replaced by an upwind enthalpy flux using the outward
electron velocity: the configured inlet pressure on inflow, the interior
pressure on outflow, divided by the SBP endpoint weight. No ion crosses a specular
wall, so only the current carries electrons through it, at the local pressure.

The magnetic field and pressure share the RK4 trials of the step-doubling
controller. The pressure error uses `pressure_atol + pressure_rtol × max(‖p₀‖∞, ‖p_fine‖∞)`.
A nonfinite or nonpositive pressure candidate rejects that trial, and the
controller may refine within `max_levels`. Pressure is never clipped, and a
failed step leaves the public state unchanged. The accepted pressure enters the
ion kick and the completed Ohm field; moments are frozen during the field and
pressure advance, so the coupling is first-order split.

## Standalone warm/cold pressure transport

`open_hall_pressure_transport` evolves a pressure array with a supplied,
fixed electron velocity on the same mixed grid. Use ordinary arrays in
the grid precision. Supply the three velocity components in `(x,y,z)`
order and the two nonnegative inlet pressures in `(left,right)` order.
For example,

```julia
result = open_hall_pressure_transport(op, pe, (ux, uy, uz), dt;
    adiabatic_index = 5 / 3,
    electron_inflow_pressure = (0.1, 0.0))
next_pressure = result.pressure
```

At each interior or periodic face, positive volume flow `F` goes from
its lower-side node to its upper-side node. It uses the arithmetic mean
of the two nodal velocities times the dual-face area. The two external
faces use the outward nodal velocity times their area. Every outgoing
flow carries its own donor's internal-energy density `e=p/(γ−1)`.
An incoming flow on an open face carries the prescribed inlet density.
Each interior transfer enters the receiver with the donor's opposite sign.

For a dual node of volume `V`, let `O` be its sum of outgoing flows
and `D` the sum of outward signed flows. The local compression power
is `−pD`. In each Euler leg of length `δ=h/2`, the method requires
`δ[O+(γ−1)max(D,0)] ≤ V`. The exact energy update then has a nonnegative
center coefficient and nonnegative incoming terms. SSPRK(4,3) combines
these legs with nonnegative weights, so mixed warm/cold input remains
nonnegative. The method rounds the completed pressure once and records
the exact signed storage difference in `ledger.rk_defect`. The input
arrays are read-only, including when the row bound or endpoint is rejected.

The discrete compression sum is the graph pressure-gradient work
`Σ Fᵢⱼ(pⱼ−pᵢ)` minus the outward endpoint pressure flux. The step
reports the gradient work and the additional inlet-pressure correction
`F(p_donor−p_endpoint)`, integrated with the actual SSP weights. Together
they balance the change in electron energy plus the two donor enthalpy
fluxes, up to the recorded final storage rounding. A uniform x velocity
with transverse-constant pressure gives the usual donor flux with zero
compression, and a stationary velocity leaves the opening pressure intact.

## Coupled planar warm/cold pressure

Set `electron_pressure_transport=:planar_donor` with `EvolvingElectrons` on
a mixed grid shaped `(nx,1)` or `(nx,1,1)`. Initial and inlet pressures may
be zero. Density must still meet the ordinary positive floor admission. A scalar
`electron_conductivity` adds Fourier diffusion through the internal faces.
Finite-capacity Robin baths can exchange heat at either open face. The
volumetric thermostat uses the centered pressure policy.

The singleton derivatives are exactly zero. Thus `Jx=0`, and the electron
normal velocity is the longitudinal ion velocity accepted at the previous
completed boundary. That velocity is fixed throughout the field macro
step. The pressure gradient is longitudinal, so its electric field has
zero curl and does no magnetic current or normal Poynting work. Each
magnetic RK segment can use the segment's opening pressure in Ohm's law
while the pressure follows the donor SSP stage map. The segment controller
gates both the magnetic and pressure coarse/fine discrepancies and
publishes only the accepted two-half trajectory. The usual trial
refinement handles a failed donor row bound. Exhausting it leaves fields,
particles, source state, RNG, clocks and receipts unchanged.

At a [specular wall](OPEN_HALL_HYBRID.md#stationary-ion-walls) no ion leaves. Without a normal field
no current crosses the face either, so both donor policies move no electrons through it.

In x, `Σ Fᵢⱼ(pⱼ−pᵢ)` is the ideal SBP 2–1 pairing
`Σ Vᵢ uₓᵢ (Dₓp)ᵢ`, because each internal face uses the average
of its two nodal velocities. The stored Ohm gradient can round.
The accepted donor pressure enters the actual ion Boris force and the
completed Ohm field with the newly deposited moments. The thermal ledger
uses the SSP work with the inlet correction and the signed pressure
storage rounding. The full energy residual also includes the coupling
split and numerical defects.

### Insulated scalar diffusion on the planar grid

Set `electron_conductivity=κ` to a positive constant. The existing SBP
node volume is `Vᵢ=A Hᵢ`, where `A` is the transverse area. The normalized
electron charge magnitude is one, so the opening ion charge deposit is
the electron number density `nᵢ`. Each internal x face has conductance
`K=κ A/dx`. With nodal internal energy `Uᵢ=Vᵢpᵢ/(γ−1)`, its temperature
is `Θᵢ=Uᵢ/Cᵢ` for fixed heat capacity `Cᵢ=Vᵢnᵢ/(γ−1)`. Thus `Cᵢ` has units
of energy per temperature and the face power `K(Θᵢ−Θᵢ₊₁)` has units of
energy per time.

Each SSP Euler leg transfers `δ K(Θᵢ−Θᵢ₊₁)` from node i to node i+1. This
amount is truncated to 128 significant bits. The truncated amount is then
subtracted at one endpoint and added at the other. The transfer is
well-defined when one or both endpoints are cold. The scalar diffusion
operator owns the internal faces. The separate finite bath law controls any
x boundary heat.

Let `mᵢ` be the number of internal faces at node i. The combined row
admission for each leg is

```text
δ [(Oᵢ + (γ−1) max(Dᵢ,0))/Vᵢ + mᵢ K/Cᵢ] ≤ 1
```

where `Oᵢ` and `Dᵢ` come from the donor transport. This sufficient bound
makes the joint Euler update's center coefficient and all inputs
nonnegative in exact arithmetic. Each coarse and fine pressure trial
uses the same frozen density and includes both transport and diffusion.
The pressure discrepancy gate compares the joint endpoints. Only the
accepted fine SSP stages enter the thermal and face heat receipts.

`electron_pressure.conduction.history` stores the exact sums of these
truncated amounts in each direction on every internal face. The `last` and
`cumulative` summaries give signed `face_transfer` (positive to the right),
positive `nodal_heating` and `nodal_cooling`, and their signed
`nodal_net_heat`. Both directional transfers are retained if the heat flux
reverses within a step. The sum of nodal heat gains equals the sum of
losses. Pressure rounding is included in the common signed `rk_defect`.

### Donor heat entropy

Call `open_hall_diagnostics(model; donor_entropy=true)` for planar or
multidimensional donor pressure. The field `electron_pressure.donor_entropy`
is `nothing` before the first step. It then reports the latest accepted
step for `interior`, the two axial `faces` and their `total`. Disabled
channels give zero. The default diagnostic skips the replay.

For each actual heat transfer of magnitude `Q` from `Th` to `Tc`, the
warm contribution is `Q (Th − Tc)/(Th Tc)`. Zero heat contributes zero
even if both temperatures vanish. The replay uses the opening density
and each stage's gas and reservoir energies. It includes both accepted
half steps per segment, with Euler weights `(1/3, 1/3, 1/3, 1)`. It checks
`gross_heat` against both directions of the stored heat history.

For a cold recipient, adding a common positive ε to both temperatures
in the reciprocal law gives the asymptotic production
`cold_heat/ε + regular_part + O(ε)`. Here `cold_heat` sums heat received
at zero temperature and `regular_part` equals `warm_production` minus
the sum of `Q/Th` for those transfers. The field `production` is the
exact warm value when `cold_heat` vanishes and `:positive_infinity`
otherwise. No temperature floor enters the update. This is the ideal
stage quadrature for heat exchange alone. It excludes advection,
compression, mixing and rounding, and does not estimate the change of
a finite-step state entropy.

### Hot-donor cap on planar internal faces

Set `electron_conductivity=(scalar=κ, electron_mass=mₑ, alpha=α)`
to limit the scalar Fourier transfer. The represented mass and `α`
must be finite and positive. Zero `κ` disables diffusion. For a face with
nonzero classical transfer, let the hot node be the one losing heat.
The pressure uses that Euler leg's joint stage energy and the actual
SBP volume `V`. Temperature uses the same energy and the heat capacity
`C=Vn/(γ−1)` from the frozen represented opening density.

```text
q_cl = δ K (Θ_left − Θ_right)
Q_cap = δ A α p_hot sqrt(Θ_hot/mₑ)
q_limited = q_cl Q_cap/(Q_cap + |q_cl|)
```

Both `q_cl` and `Q_cap` are energies transferred over the leg. A nonzero
classical transfer selects a strictly positive donor temperature even when
the recipient is cold. Equal temperatures give zero transfer without a root
evaluation. The scaled, downward-rounded root keeps the represented cap
positive and bounded by the ideal free-streaming value. The limited energy
is truncated to 128 significant bits. The same truncated amount is
subtracted from one node and added to the other. The multiplier lies between
zero and one, so the classical joint row bound still guarantees nonnegative
SSP stages.

Each accepted fine stage records the limited transfer in the existing
directional heat history. Diagnostics show the represented cap parameters
under `electron_pressure.conduction.saturation`. Finite Robin faces can
run in the same stages under their reciprocal conductance law. The cap
applies to the internal plasma faces.

### Finite-capacity planar Robin face

Use `(coefficient=g, temperature=Θ0, heat_capacity=C_b)` on either face
and `nothing` to insulate the other. Each finite bath starts with
`E_b=C_b Θ0>0`. At the adjacent SBP endpoint with heat capacity
`Cᵢ=Vᵢnᵢ/(γ−1)`, the gas receives

```text
W = G(E_b/C_b − Uᵢ/Cᵢ),    G = A g
```

and the bath receives the opposite power. An Euler leg of duration `δ`
truncates `δW` to 128 significant bits, adds the result to the gas node and
subtracts it from the reservoir. The same leg adds `δG/Cᵢ` to the joint
plasma transport and diffusion row bound. The reservoir requires
`δG/C_b < 1` so its own contribution stays strictly positive even with a
cold plasma endpoint.

The SSP pressure and bath use the same opening, midpoint, endpoint and
blended-midpoint stage inputs within each segment. Both use the same
convex blend. The finite bath is autonomous, so stage time enters through
the step duration and the staged gas and bath energies. The controller
compares the coarse and fine bath energy scaled by `nᵢ/C_b`, alongside
the pressure discrepancy. Only the accepted two-half path contributes
heat to the receipts.

`electron_pressure.bath.history` gives the separate exact sums of these
truncated amounts inward and outward by face. Finite bath energy equals its
initial inventory plus cumulative outward minus inward heat. The stage
exchange can warm an electron node at zero temperature.
[Donor heat entropy](#donor-heat-entropy) resolves each transfer. Pressure
rounding belongs to the common signed `rk_defect`. The bath energy is not
rounded.

## Coupled multidimensional warm/cold pressure

Set `electron_pressure_transport=:multidimensional_donor` with
`EvolvingElectrons` to advance a cold front across resolved periodic
transverse axes. The model uses the planar policy on a singleton
transverse grid. At each SSPRK(4,3) stage it samples the projected magnetic
field and the stage pressure together. Donor face flows use
`u_e = u_i - J*ninv` from that stage, with the opening ion moments held
throughout the field macro step. The outgoing, expansion and inlet rules
are the same as in the standalone donor. Each stage must pass its own
nonnegative row bound. Both pressure and magnetic coarse/fine gates apply
before accepting the two half segments.

On an oriented edge from `i` to `j`, the ideal Ohm pressure gradient
adds `A*(p[j]-p[i])/(2V)` to the corresponding axis at both nodes, with
each node's own volume `V`. Its electron work equals the donor graph's
compression pairing. A two-cell periodic axis has two physical, oppositely
oriented edges. Their centered gradient cancels, and their donor
transfers remain separate. A singleton axis has zero gradient and no
internal transverse transfer.

`electron_pressure.donor_pressure_work` reports the latest ideal electron,
magnetic current and ion pressure-gradient work, which sum to zero. The
record also gives the separate inlet-pressure work and the signed
difference between the ideal and materialized gradient pairing. That
difference enters the thermal `spatial_defect`. The stored Ohm field drives
the projected magnetic stages and the final ion mover. Their usual
rounding, projection and time-splitting receipts still apply. The ideal ion
channel uses the frozen grid velocity in the field stages.

### Insulated scalar diffusion on the mixed grid

A positive scalar `electron_conductivity=κ` uses the same physical edges
as donor transport. A face of area `A` and spacing `Δx` has conductance
`G=κA/Δx`. Each Euler leg subtracts `δG(Tᵢ−Tⱼ)` from node `i` and adds
it to node `j`, using `Tᵢ=(γ−1)Uᵢ/(Vᵢnᵢ)` at that leg. The reciprocal
capacity uses positive density and volume, so zero temperature is admitted.
There is no conductive boundary flux.

The combined stage bound is

```text
δ [Oᵢ + (γ−1) max(Dᵢ,0) + (γ−1) ΣⱼGᵢⱼ/nᵢ] ≤ Vᵢ
```

Both periodic faces on a two-cell axis contribute to the row and the signed
transfers. The diffusion exchanges sum to zero before pressure storage
rounding. Their direction-resolved energy receipts are ordered by axis,
then column-major node order, with the periodic wrap following the last
node along an axis. Restore replays the latest per-face amounts with the
saved opening density. Scalar zero selects the adiabatic schema.

Use `electron_conductivity=(scalar=κ, electron_mass=mₑ, alpha=α)` to cap
each internal face independently. The same hot-donor law as on the planar
grid uses that face's area and the stage pressure and temperature of
the node losing heat. The cap applies to the normal flux on each face.
Equal temperatures exchange zero energy and require no root. The
limiter only reduces the classical transfer, so the joint row bound
still applies. Restart binds the represented cap parameters and checks
the latest limited transfers face by face. Zero `κ` selects the adiabatic
schema. Boundary and volumetric heat use their dedicated policies.

For either scalar or tensor heat, `electron_pressure.conduction.links[e]`
gives the Cartesian `origin` and `destination` and the logical grid
`offset` of link `e` before transverse wrapping. These entries index
`history.last.forward` and `backward`, the cumulative channels and both
`face_transfer` vectors. Positive signed transfer runs from origin to
destination. Distinct axial or diagonal paths keep separate receipts even
when they share endpoints on a two-cell periodic axis.

The `nodal_heating`, `nodal_cooling` and `nodal_net_heat` arrays have shape
`op.n`. They give extensive energy for each grid node in the same units as
the signed transfers. The sum of net nodal heat is zero, and each direction
contributes its gross loss and gain at its actual endpoints. This is the
interior conduction contribution before pressure storage rounding. Robin
reservoir heat is reported separately under `electron_pressure.bath`.
Matching checkpoint and archive restores use the same canonical link order
for accepted-stage replay and diagnostics.

### Field-aligned diffusion in the positive stencil range

The multidimensional donor also accepts the
`(parallel, perpendicular, reference_temperature, magnetic_scale)` form.
Each leg evaluates the existing regularized, temperature-scaled
conductivity tensor `K(T,B)` using its represented pressure and projected
field. The tensor is zero at a cold node. A shared link averages the two
endpoint weights, so the warm side can conduct into the cold node.

On the resolved spatial axes, let `M[d,e] = K[d,e]/(Δx[d] Δx[e])`.
The axial weight is `M[d,d] − Σₑ≠d |M[d,e]|`. Each pair of axes also carries
a diagonal link in direction `e_d + sign(M[d,e]) e_e` with weight
`|M[d,e]|`. These directions recover the diagonal and cross coefficients
in the interior when the tensor is constant. A leg with a negative axial
weight rejects through the controller. The range therefore depends on
field direction, anisotropy and cell aspect ratio. Strong obliquely
aligned tensors can fall outside it.

Conductances multiply the averaged weights by the link's dual volume.
An axial link uses face area times spacing. A diagonal crossing x uses
the full interior cell volume. A diagonal in one x plane uses that
plane's SBP dual volume, including its half weight at either axial end.
The interior diffusion stencil omits edges leaving x, and transverse edges
wrap. A finite face bath adds its own normal Robin links.
Singleton axes contribute no links. Two-cell periodic axes keep their
distinct wrapped paths even when paths have the same endpoint pair.

Every accepted link truncates `δG(Tᵢ−Tⱼ)` to 128 significant bits, and
subtracts and adds the same truncated amount. The sum of its conductances
enters the same joint node bound as scalar diffusion. The directional heat
history lists axial edges first, then diagonal edges by increasing axis
pair, sign `(-1,+1)` and column-major node order. Raw and archive replay
rebuild the stage tensors and latest accepted exchanges from the opening
pressure, density and magnetic field. The heat update does not divide by
temperature.

### Shared hot-donor cap for the tensor

Add finite positive `electron_mass` and `alpha` to the tensor configuration
to cap the combined outgoing link flux from each node. A link uses an
effective area `A=V/ℓ`, where `V` is the same link volume used in its
conductance. The length `ℓ` is the axial spacing or the Euclidean length
of a diagonal. Use the physical link length across the periodic seam.
The implementation uses the exact axial length and an upward-rounded
diagonal length so the represented inverse area safely bounds `1/A`.

For a leg of duration `δ`, sum `S=Σ_out |Q_cl|/A` at the donor, using
the represented inverse areas. Here `Q_cl` is the signed classical energy
through a link, already truncated to 128 significant bits. All outgoing links share the factor `C/(C+S)`, where
`C=δ α p sqrt(T/mₑ)` uses the donor's stage pressure and temperature
and the existing downward-rounded root. The sum of limited outgoing
flux magnitudes is less than the free-streaming cap whenever it is
nonzero. It also bounds the magnitude of their vector sum without
relying on cancellation. Incoming heat keeps its donor's own factor.

Zero transfers require no square root. A nonzero transfer selects a
strictly warmer donor, so a cold node can receive heat and contributes
no outgoing budget. Each limited energy keeps the classical sign and
reduces its magnitude. It is truncated to 128 significant bits, and both
nodes take the same amount. The joint classical row bound still applies.
Restart binds the cap parameters, repeats the stages of the last step and
compares their directional heat receipts.

### Finite-capacity Robin baths on resolved faces

Each active entry of `electron_thermal_bath=(left, right)` has
`(coefficient=κb, temperature=Θb0, heat_capacity=Cb)`. The capacity is for
one entire face. Set an entry to `nothing` for insulation. The reservoirs
compose with adiabatic transport, scalar diffusion or positive-stencil
tensor diffusion, including the optional interior heat caps.

A leg of duration `δ` exchanges

```text
ΔUi = δ κb Ai (Eb/Cb - pe[i]/n[i])
ΔEb = -Σi ΔUi
```

Here `Ai` is the same transverse node area used by the boundary transport
graph. It multiplies the face conductance while the plasma node uses
its own half-weight axial SBP volume `Vi`. The joint plasma loss row adds
`κb Ai (γ-1)/n[i]` in volume units alongside transport, expansion and
interior diffusion. The reservoir separately requires
`δ Σi κb Ai/Cb < 1`, including every node on its face. Cold plasma nodes
can receive heat, and the bath state stays positive.

All four projected stages use the opening plasma pressure and reservoir
energy of that stage. The bath follows the same two-thirds/one-third
blend before the last Euler leg. Thus the first three receipts contribute
one third each and the last contributes in full. `bath.history` records
gross inward and outward heat separately by side. One face can do both
in a single leg when its nodes have different temperatures. The accepted
reservoir energy follows from the initial inventory plus cumulative
outward minus inward heat. Plasma stage rounding is accounted for in the
thermal ledger. Optional [entropy replay](#donor-heat-entropy) resolves
each gas–bath link before summing the face totals.

The controller compares the coarse and fine bath endpoints in pressure
units using `max(n_face)/Cb`. Each trial starts from the same reservoir
opening; the second fine half uses the first half's reservoir endpoint.
Only the accepted fine path contributes to the physical histories.

## Thermal ledger and restart

`electron_pressure.history` holds `last` and `cumulative` exact ledgers with
`delta_energy`, `pressure_work`, `outward_enthalpy` (per face),
`spatial_defect` and `rk_defect`:

```text
ΔU = pressure_work − Σ outward_enthalpy − bath_net_outward
     + thermostat_net_work + spatial_defect + rk_defect
```

For the centered policy, `spatial_defect` collects derivative, flux and
rate rounding, including the heat sources described below. Its `rk_defect`
compares the stored endpoint change with the RK integral of the represented
rate. The planar donor policy has zero `spatial_defect` and records the
signed final pressure storage difference in `rk_defect`.

Checkpoints and archives store the thermal configuration, pressure and its
histories. Restore checks pressure admission and the thermal balances
before publishing. The multidimensional donor payload includes the opening
magnetic field, pressure, density and ion velocity. Restore replays the
accepted coarse/fine segments and checks field and pressure endpoints, their
error gates, and the magnetic and thermal work. With finite reservoirs it
also checks each bath gate, both directional receipts and the reservoir
endpoint. The planar donor payload stores the opening
pressure and frozen longitudinal velocity of the latest accepted step.
With active scalar diffusion or finite face heat it also stores the
opening density. Restore reconstructs each bath's opening energy from the
initial inventory and cumulative-minus-latest heat. It replays the accepted
subdivision and checks the pressure, controller tolerances and work,
including the outgoing and incoming bath receipts and final bath energy.
The first matching schema in the table applies.

| Configuration | CIC | TSC |
|---|---|---|
| Multidimensional donor pressure with finite-capacity faces and positive-stencil tensor diffusion | 1557 | 1558 |
| Multidimensional donor pressure with finite-capacity faces, including optional scalar diffusion | 533 | 534 |
| Planar donor pressure with finite-capacity faces, including optional scalar diffusion | 85 | 86 |
| Planar donor pressure with scalar diffusion | 67 | 74 |
| Planar adiabatic donor pressure | 66 | 73 |
| Multidimensional adiabatic donor pressure | 514 | 521 |
| Multidimensional donor pressure with scalar diffusion | 515 | 522 |
| Multidimensional donor pressure with positive-stencil tensor diffusion | 1539 | 1546 |
| Multidimensional donor pressure with capped positive-stencil tensor diffusion | 1795 | 1802 |
| Finite-capacity Robin face | 21 | 22 |
| Saturated field-aligned conduction | 19 | 20 |
| Relaxing Robin face | 17 | 18 |
| Affine prescribed face | 15 | 16 |
| Field-aligned conduction | 7 | 14 |
| Fixed-axis (D-tuple) conduction | 6 | 13 |
| Constant prescribed face flux | 5 | 12 |
| Fixed Robin face | 4 | 11 |
| Scalar conduction, insulated faces | 3 | 10 |
| Evolving pressure, no conduction or face heat | 2 | 9 |
| Isothermal or polytropic | 1 | 8 |

An active donor heat cap adds 256 to the selected payload schema and binds
its represented mass and `α`. Restore recomputes the
cap throughout the latest accepted pressure subdivision and checks both
directions of heat transfer. On the planar grid with insulated faces,
zero conductivity selects the applicable adiabatic donor schema.
An active volumetric thermostat adds 32 to the selected centered
evolving-pressure schema and saves its signed work history. The general restart contract is in [Open Hall hybrid](OPEN_HALL_HYBRID.md).

## Volumetric temperature relaxation

Set `electron_temperature_relaxation=(rate=ν, temperature=Θref)` to
relax the stored pressure toward `p_ref=n Θref` during each pressure
stage. The rate has units of inverse time and is nonnegative. The
reference temperature is strictly positive. Each value can be a scalar
or an ordinary grid-precision array matching `op.n`. A zero rate
everywhere disables the thermostat.

With frozen stage density, the pressure source is `ν(p_ref-p)`.
Multiplying by the SBP node volume and dividing by `γ−1` gives the
signed power on the electron internal energy. The controller adds the
local `ν` to the conductive and Robin pressure-row bound, and requires
the proposed segment duration times the combined bound to be below one.
It still checks actual positive pressure at every stage and samples the
accepted fine trajectory for all work receipts.

The thermostat can heat and cool different nodes in the same interval.
`electron_pressure.thermostat` reports ideal heating and cooling
separately in its last and cumulative histories, the signed net ideal
work, and the signed represented-minus-ideal storage defect. The
represented power compares the two rounded pressure rates at the same
stage before and after the volumetric source. It follows conductive and
Robin effects in that rate assembly, so each effect keeps its separate
storage receipt. For finite-capacity Robin faces, thermostat energy
comes from or goes to the external volumetric reservoir. The finite
face bath still receives only its reciprocal face work.

The thermostat uses the positive-pressure RK4 policy. A planar donor
thermostat would require a positivity-preserving source stage and an
entropy law defined at zero temperature.

## Insulated conductive heat flux

For the centered pressure policy, set `electron_conductivity` to a
positive scalar for isotropic diffusion, or a tuple of D nonnegative
coefficients in grid-axis order, e.g.
`(0.01, 0.01, 0.10)` in 3D. Zero, an all-zero tuple or omission disables it.
With `Θ = p/n` at the stage pressure and frozen density, the law is
`q[d] = −κ[d] ∂_d Θ`.

The discretization uses two-point face transfers. An internal x face has the
transverse area and length `dx[1]`; a transverse face has area `V_i/dx[d]` and
length `dx[d]` and wraps periodically. There is no conductive flux through
the x faces. A face with conductance `G = κ[d]·area/length` adds power
`G(Θ_j − Θ_i)` to node i and the negative to j, so the stage sum is zero and
the entropy production `G(Θ_j − Θ_i)²/(Θ_i Θ_j)` is nonnegative. The power
enters the pressure rate as `(γ−1)/V_i` times the power.

The controller skips any level whose segment `Δ` violates `Δ·ρ ≤ 1`, with

```text
ρ = max_i (γ−1)/n_i × (κ[1] m_x/(dx[1] H_i) + Σ_{d>1} 2κ[d]/dx[d]²)
```

where `m_x` is the number of x neighbours and `H_i` the SBP x weight. The
pure diffusion operator then has spectrum in `[−2ρ, 0]`, which RK4 admits.
Pressure positivity and error checks still govern the step.

`electron_pressure.conduction` reports the `history` (`last`/`cumulative`
`energy_defect`, `ideal_entropy`, `represented_entropy`), the entropy
roundoff (represented minus ideal) and the advective spatial defect with the
conduction and face-heat defects removed. Represented entropy can differ in
sign from the ideal value in nearly uniform states, because it is measured
after the pressure rate rounds.

## Field-aligned conductive heat flux

Pass a named tuple for a temperature-dependent, field-aligned law:

```julia
electron_conductivity = (
    parallel = 0.10,
    perpendicular = 0.01,
    reference_temperature = 1.0,
    magnetic_scale = 0.1,
)
```

with `parallel ≥ perpendicular ≥ 0` and positive reference temperature and
magnetic scale. Using the stage `Θ = p/n` and full three-component stage `B`:

```text
q = −s(Θ) K(B) ∇Θ
s(Θ) = min((Θ/Θref)^(5/2), 1)
K(B) = κ∥ I − (κ∥ − κ⊥)(|B|² I − B Bᵀ)/(|B|² + B₀²)
```

`s` follows the Spitzer scaling below `Θref` and is capped at one
([Spitzer & Härm](https://doi.org/10.1103/PhysRev.89.977)). `B = 0` gives
isotropic `κ∥`; the perpendicular coefficient tends to `κ⊥` for `|B| ≫ B₀`.

Each node contributes a forward-edge and a backward-edge sample, each with half
its SBP volume; an x endpoint uses its inward neighbour for both, and there is
no conductive flux through the x faces. On an edge with orientation `σ`,
harmonic mean `m = 2Θ_iΘ_j/(Θ_i + Θ_j)` and entropy-variable gradient
`v[d] = m σ (1/Θ_i − 1/Θ_j)/dx[d]`, the transfer into i is
`F[d] = (V_i/2) m σ (s K v)[d]/dx[d]` and j receives `−F[d]`. Powers sum to
zero and each sample's ideal entropy rate `(V_i/2) s vᵀKv` is nonnegative
([anisotropic diffusion](https://arxiv.org/abs/0707.2616)).

The controller requires `Δ·max_i ρ_i < 1` (strict) with

```text
ρ_i = (γ−1)/n_i × A (m_x/H_i + Σ_{d>1} 2/dx[d]),   A = 4κ∥ Σ_d 1/dx[d]
```

summing over axes with more than one node, plus the Robin face term when
present. The native-pencil solver uses the same aligned stage operator
([distributed mixed Hall operators](DISTRIBUTED_MIXED_HALL_OPERATORS.md)).

## Saturated field-aligned heat flux

Add `electron_mass` and `alpha` (both finite and positive; both or neither) to
the field-aligned tuple to cap the flux at the free-streaming value:

```julia
electron_conductivity = (
    parallel = 0.10, perpendicular = 0.01,
    reference_temperature = 1.0, magnetic_scale = 0.1,
    electron_mass = 1 / 1836, alpha = 0.4 * sqrt(2 / pi),
)
```

At node i, with cap `c_i = α p_i sqrt(Θ_i/m_e)` and the sample's face fluxes
`q[d] = m[d](s K v)[d]` with 1-norm `S = Σ_d |q[d]|`, the whole sample is scaled by

```text
λ = c_i/(c_i + S),   q_limited = λ q
```

so `|λq|₂ < c_i`, and `λ → 1` recovers the classical law. One positive factor
per sample keeps transfers antisymmetric, powers summing to zero, ideal entropy
nonnegative and the controller bound unchanged. The two samples of an edge can
saturate differently. The configuration records policy
`:insulated_limited_spitzer_entropy_edges_v1`. The native pencils use the same
node cap and send the limited transpose transfers across rank boundaries.
See [distributed interior conduction](DISTRIBUTED_MIXED_HALL_OPERATORS.md#interior-conduction).

## Boundary heat

`electron_thermal_bath = (left, right)` sets each x face independently:

| Face value | Policy |
|---|---|
| `nothing` | Insulated |
| `(coefficient = g, temperature = Θb)` | Robin exchange with a fixed bath |
| `(coefficient = g, temperature = (initial = Θ0, asymptote = Θ∞, timescale = τ))` | Robin with relaxing bath temperature |
| `(coefficient = g, temperature = Θ0, heat_capacity = C)` | Robin exchange with a finite-capacity bath |
| `(outward_flux = q,)` | Constant prescribed flux per unit area |
| `(outward_flux = (intercept = q0, slope = q1),)` | Affine prescribed flux in source time |

A zero coefficient, a zero constant flux, or a zero slope with zero intercept
disables that face; a zero slope alone selects the constant flux; equal
relaxing endpoints select the fixed bath. Face heat composes with any interior
conduction policy and is evaluated at every RK stage.

**Robin.** A face node owns area `A = prod(dx[2:end])` and volume
`V = A H[x]`. With `Θ = pe/n` at the stage,

```text
W = A g (Θb − Θ),   dp/dt += (γ−1) W/V
```

Positive `W` heats the plasma. The controller adds `g/H[x]` per face node to
the row bound above (scaled by `(γ−1)/n`), and with an active Robin face the
bound is strict. A relaxing bath uses
`Θb(t) = (τ Θ0 + t Θ∞)/(τ + t)` at the exact source time of each stage; it
reaches the halfway temperature at `t = τ`.

**Finite-capacity Robin with centered pressure.** One well-mixed bath spans
a complete x face in the serial model. The planar SSP policy is described
[above](#finite-capacity-planar-robin-face). `C` is its total heat capacity in
normalized energy per unit temperature. The seed temperature `Θ0` and
`C` must be positive and finite
at grid precision. For each face node the inward plasma power is the same
Robin power `W_i = A g (Θb − Θ_i)`. The bath exchanges exactly its opposite:

```text
E_b = C Θb
dE_b/dt = −Σ_i W_i
```

Each RK stage evaluates `Θb` from the trial bath energy. The dyadic controller
requires positive trial and final energies and includes the bath loss
`g A_face / C` in its row bound, with `A_face` the sum of the nodal quadrature
areas. It also compares the coarse and fine bath temperatures after scaling
by the largest frozen plasma density on that face, using the existing
pressure tolerances. Only the accepted fine trajectory contributes work.

The accepted bath energy is its initial energy plus cumulative ideal
outward face heat. Restore binds the capacity and verifies positive bath
energies before and after the latest accepted step. Diagnostics give each
finite face's temperature, initial and current energy, and latest energy
change under `bath.finite_reservoirs`. `bath.energy_with_plasma` adds all
finite-bath energies to the ion kinetic, electron internal and magnetic
energies. The storage defect tracks the rounding difference between ideal
exchange and stored plasma heating. The finite face's represented entropy uses the
represented plasma power and ideal opposite bath power, so storage
rounding can change its sign near thermal equilibrium.

**Prescribed flux.** `W = −A q` per face node; positive `q` removes heat. It
adds nothing to the row bound, but each RK stage and endpoint must keep
pressure positive, so a strong cooling flux can reject trials. For the affine
form `q(t) = q0 + q1 t` in exact accumulated source time, every coarse trial
and fine half samples its own stage times; the net ideal outward heat over
`[a, b]` is `A_face (b − a)(q(a) + q(b))/2`, where `A_face` is the total face
area. The [native-pencil solver](DISTRIBUTED_MIXED_HALL_PIC.md#affine-electron-heat-flux)
supports the affine and relaxing forms.

**Centered-pressure diagnostics.** `electron_pressure.bath` reports `faces`, `history`
(`last`/`cumulative` with per-face `inward`, `outward`, `represented_inward`,
plus `ideal_joint_entropy` and `represented_joint_entropy`),
`last_net_outward`, `cumulative_net_outward` and the storage defects
(represented inward heat minus ideal net inward heat). On Robin faces the
ideal gas-plus-bath entropy rate is `W(1/Θ − 1/Θb) ≥ 0`; prescribed faces carry
no exterior entropy term. The total `energy_residual` of the model includes
the ideal net outward face heat along with Poynting work and electron
enthalpy. Only accepted fine stages enter the ledgers.

## Interior cold front

[`benchmark/open_cold_front.jl`](../benchmark/open_cold_front.jl) starts a
unit-temperature gas against a cold half of an insulated interval. The
second geometry reflects the same step into a periodic transverse axis.
The two cases exercise the planar and multidimensional donor policies.
Each takes a full Hall step of duration 1/64. During the field stages
the opening density is one, velocity is zero and the magnetic field
vanishes. With γ = 2 and unit conductivity the reference solves the heat
equation by a cosine series with insulating ends.

The [run at `9e038dce`](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/51898328489/job/160455631727)
gave first-mode orders 2.007 and 2.002 in both geometries. With 8, 16
and 32 cells per unit length the largest absolute temperature errors
were 0.00660, 0.00176 and 0.000449. Each run transferred positive heat
to cold receivers, kept the temperature between zero and one, and
reproduced the signed energy change from the rounded pressures. The
largest absolute energy change was below 1.54 × 10⁻¹⁶.

## Finite-bath reference

Run `julia --project=. benchmark/open_donor_reference.jl` for a single
field interval at frozen unit density, zero flow and zero magnetic field.
The three x nodes have unit spacing and γ = 2. Each end plane has gas
capacity 1/2 and exchanges heat with a bath of unit capacity at conductance
G = 1/2. The mean gas–bath temperature jump decays as `exp(−3Gt)`.
On the two-cell periodic axis, the left gas nodes start at 0 and 2 around
a common bath at 1. Their deviations decay as `exp(−2Gt)`, with equal and
opposite gross heat. The right gas cools from 2 toward its bath at 1.
Its joint entropy change is `log(Tgas/2)/2 + log(Tbath)`.

The campaign requires orders 2.65–3.35 across 4, 8 and 16 accepted
substeps for pressure, heat and warm entropy, with final absolute errors
below `1e-7`. It checks the cold pole from the first Euler leg, energy
closure, the ion kick and drift, rejected-step rollback and checkpoint
replay for both planar and two-cell donors. The order applies to the
frozen-moment field interval. The coupled ion and field map uses Lie
splitting.

[Julia 1.13.5 at `7b829601`](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/49456619874/job/152243145021)
passed 137 regressions and both face layouts. Pressure and heat orders
were 3.020–3.040 and warm entropy orders were 3.012–3.022. At 16 substeps
the largest errors were `4.68e-8`, `2.34e-8` and `4.43e-8`, respectively.
Both layouts reproduced the kick and drift exactly and passed the cold
pole, energy, rollback and restore checks.

## Limited steady heat reference

Run `julia --project=. benchmark/open_heat_reference.jl` for saturated
conduction between two walls. The opening temperature solves the steady
limited-flux equation, so every face must carry the wall heat. Face fluxes are
rebuilt from the bath receipt and nodal energy changes. The centered aligned
law with prescribed wall flux must be second order. The planar hot-donor law
with finite Robin baths must be first order. This campaign passed at
`4c40de80` in [run 50443739132](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/50443739132).

## Tests and scope

`test/models/open_hall_pressure_stage.jl` compares one centered pressure
rate with rational arithmetic: advection, every heat conduction law, the
bath faces, the thermostat and all receipts.
`test/models/open_hall_pressure_transport.jl` does the same for
`open_hall_pressure_transport` and for the planar and multidimensional donor
stages. Two files follow complete steps of moving plasmas, with their
diagnostics, restarts and rejected steps:
`test/models/open_hall_centered_pressure.jl` the centered scheme, and
`test/models/open_hall_donor_pressure.jl` both donor schemes with cold
cells, conduction and finite baths.
`test/mpi/pencil_mixed_hall_pic.jl` compares the centered scheme on four ranks
with the serial model. The capped policy needs separate warm-to-cold, equal-temperature and
cap-dominated comparisons. The multidimensional donor needs resolved-axis
work pairing, two-cell periodic, warm/cold transport, restart and rollback
qualification. The tensor path also needs diagonal-dominance, oblique-link,
cold transfer, and oriented checkpoint comparisons. Compare the nodal
diagnostics with the signed incidence of the saved links on a resolved
periodic plane and on a two-cell transverse axis with coincident diagonal
endpoints. The shared tensor cap also needs diagonal-area and
simultaneous-outflow comparisons. Sheath laws remain open.
