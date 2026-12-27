# Persistent adaptive Yee hybrid PIC

`AdaptiveYeeHybridPIC` evolves the magnetic field and a population of
kinetic ions together on its accepted fully periodic adaptive Yee complex
(`CartesianAMRHierarchy{3}` in `Float32` or `Float64`). The electron
closure is an ideal or resistive Hall law in normalized units with unit
magnetic permeability. Optional extras are a passive per-leaf electron heat
reservoir with several diffusion laws, a barotropic electron pressure, or
an evolving adiabatic electron pressure. External and resistive Joule
heating can drive the leaf heat reservoir or the adiabatic pressure.

Source: `src/models/adaptive_yee_hybrid_pic.jl`,
`src/models/adaptive_yee_hybrid_conduction.jl`,
`src/models/adaptive_yee_hybrid_regrid.jl`,
`src/fields/adaptive_yee_hybrid_step.jl`,
`src/fields/adaptive_yee_hybrid_local_ions.jl`,
`src/fields/adaptive_yee_path_ion_density.jl`,
`src/fields/adaptive_yee_hybrid_pressure.jl`,
`src/io/adaptive_yee_hybrid_checkpoint.jl`,
`src/io/adaptive_yee_hybrid_archive.jl`.

```julia
model = AdaptiveYeeHybridPIC(mesh, magnetic, ions, nq;
    dt, edge_atol, face_atol, position_atol, velocity_atol,
    max_iterations, max_orbit_iterations,
    resistivity = nothing,
    electron_heat = nothing,
    electron_diffusivity = nothing,
    electron_heat_flux_cap = nothing,
    electron_heat_power_density = nothing,
    electron_heat_envelope = nothing,
    electron_heat_sources = nothing,
    electron_pressure = nothing,
    electron_entropy = nothing,
    electron_diffusion_substeps = nothing, ion_substeps = nothing)
step!(model)                       # one step of model.dt
state = adaptive_yee_hybrid_state(model)
regrid!(model, new_mesh)
```

## Inputs

- `magnetic` holds the exact face fluxes on `mesh`.
- `ions` is a one-based vector of records
  `(position=x, velocity=v, charge=q, mass=m)`. `x` and `v` are Cartesian
  triples in mesh precision, and `x` starts in the canonical periodic box.
  `q` is the represented macrocharge, which may be signed or zero. `m` is
  the positive macromass. Scale charge and mass by the same macro weight.
  The Lorentz coefficient is the exact ratio `q/m`, and deposition uses the
  same stored `q`.
- `nq` is the ion charge density in the Hall row. Pass a strictly positive
  scalar, a per-leaf vector in canonical leaf order, or
  `AdaptiveYeePathIonDensity(background)` (see
  [Path-derived ion density](#path-derived-ion-density)).
- The four tolerances are finite, nonnegative absolute limits in units of
  electric line integral, magnetic flux, length and speed. Both iteration
  budgets must be in `1:(typemax(Int)-1)`.
- `resistivity` is an optional fixed nonnegative scalar or per-leaf
  profile.

## Coupled step

`adaptive_yee_hybrid_step(operator, coupling, magnetic, ions, nq, dt;
edge_atol, face_atol, position_atol, velocity_atol, max_iterations,
max_orbit_iterations, leaf_joule_work=false, electron_pressure=nothing)`
is the single-step engine that the model wraps. It is exported for
one-off use. Pass an `AdaptiveYeeHallInduction` and an `AdaptiveYeeCoupling`
built on the same canonical mesh. Inputs are read-only, and a rejected call
leaves them untouched.

Let `h` be the stored duration, `C` the oriented edge-to-face curl and `M₂`
the magnetic Hodge. The outer fixed point starts from zero electric field.
Each trial uses one electric edge vector `e` stored in mesh precision:

```text
b₁    = b₀ - h C e
b_mid = (b₀ + b₁)/2
```

Every ion is advanced by the
[prescribed orbit solve](ADAPTIVE_MAXWELL_SOURCED.md#prescribed-periodic-ion-orbit)
at `e` and `b_mid`, gathering along its straight lifted trajectory,
including periodic windings. The trajectories are deposited with
`adaptive_yee_deposit_current`. The edge impulse divided by `h` is the weak
ion current `w_i`. The
[adaptive Hall row](ADAPTIVE_YEE_HALL_INDUCTION.md#compatible-field-equation)
then gives `e_ideal` and `f_B = -C e_ideal`. The residuals are

```text
r_E = e - e_ideal
r_B = b₁ - b₀ - h f_B          (identity: r_B = -h C r_E)
```

and `‖r_E‖∞`, `‖r_B‖∞` must meet `edge_atol` and `face_atol`. The edge test
also constrains curl-free electric errors that would change the ion force
without changing `b`. Each outer iteration evaluates the coupled trial once
from the opening state. Both `receipt.iterations` and
`receipt.coupled_evaluations` count these trials, including the accepted
one. They exclude inner orbit iterations and are zero for a zero duration.
The step checks the accepted trial for nodal continuity, leaf magnetic
divergence and the exact identity
`r_B = -h C r_E`. The ion electric work must equal `h w_iᵀ e`, and the
signed energy identity is

```text
ΔW_B + Σ ΔK = (M₂ b_mid)ᵀ r_B + h w_iᵀ r_E + Σ (m v̄ · r_v + q E_avg · r_x)
```

with `r_v` the orbit velocity residual and `r_x = h v̄ - Δx`. The result
holds the exact `magnetic` fluxes, the stored `electric` edge field,
detached `ions`, their `orbits`, the deposited `current` and a work
`receipt`. The receipt holds the face, edge, velocity and drift residual
work, the endpoint energies and the maximum field residuals.

With nonzero resistivity, Faraday uses the total electric cochain. The ion
kick gathers the difference with the resistive cochain, which applies
electron-ion friction with the same gather. The result adds
`ohmic.electric` and nonnegative `ohmic.joule_work`, and Joule work enters
the energy balance. `leaf_joule_work=true` adds the per-leaf vector
`h η[k] J[k]ᵀ M₁[k] J[k]`, whose sum equals `ohmic.joule_work`. This option
requires resistivity.

### Friction of several ion species

The common friction is exact for ions that move together. Name the species in
the path density to give each one its own friction:

```julia
density = AdaptiveYeePathIonDensity(
    background;
    ion_species = [1, 1, 2],       # the species of each ion
    charge_numbers = [1, 2],       # the charge number of each species
    background_charge_number = 1,  # the background is a species at rest
)
```

The electrons then pull on the species `s` with the force density
`−κ z_s ρ_s (u_s − u_e)` and `κ = η n²/Σ z_s ρ_s`, as in the
[periodic hybrid](EVOLVING_ELECTRONS.md#friction-with-several-ion-species). The
density `ρ_s` and the flux `Φ_s = ρ_s u_s` of a leaf are averages over the time
that the ion paths spend in it. With `Γ = Σ Φ_s`, `P = Σ z_s ρ_s` and
`G = (n/P) Σ z_s Φ_s − Γ`, Ohm's law gains the field `ηG` in each leaf, and a
unit of charge of the species `s` feels

```text
f_s = η (G − (z_s n/P − 1) J − (z_s n/P)(n u_s − Γ)),      Σ ρ_s f_s = 0
```

in addition to the common force. `J` is the mean current of the leaf. The friction
conserves the momentum of each leaf, and a background at rest takes its share.
The heat `h η (∫|J|² + V (2 J·G + S))` of a leaf is never negative and replaces the
Joule work above in `ohmic.joule_work`, `leaf_joule_work` and all electron
reservoirs. `ion_exchange.ion_work` is the work of `f_s`. The iteration also stops
only when `ηG` and `f_s` times the longest edge of their leaf are within `edge_atol`.
The heat is rounded to twice the mesh precision, so the stored energies do not get
longer with each step. `ion_exchange.residual_work` books both differences. The ions
need nonnegative charges. Without resistivity there is no friction.
The persistent model copies the species indices and charge numbers at
construction. Later changes to the input density policy leave the model
and its checkpoint configuration unchanged.

A zero duration keeps the input fields and ions. It returns the stationary
nodal deposit with zero impulse, zero work, zero applied electric field and
`nothing` for the residual norms. A positive duration must stay positive
and finite in mesh precision. The call is rejected on failed admission, an
unsuccessful orbit solve, nonfinite storage, stagnation or an exhausted
iteration budget.

## Path-derived ion density

`AdaptiveYeePathIonDensity(background)` takes a finite, strictly positive
background charge density, either a scalar or a per-leaf vector. In each
coupled trial the leaf density comes from the trial's own lifted
trajectories:

```text
Q_live[ℓ] = Σ_p q[p] f[p,ℓ]
nq[ℓ]     = background[ℓ] + Q_live[ℓ] / V[ℓ]
```

Here `f[p,ℓ]` is the fraction of ion `p`'s path spent in leaf `ℓ` and
`V[ℓ]` is the exact leaf volume. Residence comes from the same periodic
seam and conforming fan traversal as the Whitney deposit, so a path on an
interface belongs to the canonical fan owner. A stationary ion belongs to
the leaf selected by canonical point ownership. Each ion's fractions sum
exactly to one. The live leaf charge must equal both the macrocharge sum
and each endpoint's total nodal charge. Every leaf's total density must
stay strictly positive. The background carries no ion current. The step
result and model snapshot add `ion_charge_density` and `live_leaf_charge`
in canonical leaf order.

## Local ion intervals

Set `ion_substeps` to a positive cap on the number of finest dyadic intervals,
for example `ion_substeps=16`. The model derives the finest cadence from the
occupied refinement-level span. The macro interval must divide exactly in mesh
precision, and the cadence must fit the cap after each accepted regrid. This
mode uses fully periodic Hall with `AdaptiveYeePathIonDensity`.
It composes with the admitted resistive, barotropic and adiabatic models
and their supported thermal sources and diffusion. The fields still use
one coupled midpoint per macro interval.

At each local opening, an ion chooses an aligned dyadic interval from its
own leaf. The mover walks the represented trajectory and retries a shorter
interval if the path spends time in a finer leaf. A particle that remains on
a coarse level can advance with a larger interval than a fine-level particle.
Each local solve gathers the trial macro midpoint fields on its actual lifted
trajectory. Position and velocity tolerances scale with the local fraction
of the macro interval.

The accepted currents sum the Whitney impulses of all pieces. The macro
charge deposit uses only the first and last positions of each ion. Leaf
occupation weights each piece by its duration divided by the macro duration,
then by its exact residence fractions. The per-ion work telescopes through
the intermediate kinetic endpoints and pairs with the same edge impulse
used by the Hall equation. Barotropic work pairs with this summed ion
impulse. The adiabatic tracer uses the summed ion impulse minus the
macro Ampère impulse, and both field and ion work enter its energy
balance. With resistivity the ion mover uses the friction-corrected
electric cochain while Faraday uses the full cochain. Joule heat enters
the accepted reservoir once per macro interval. The existing source
quadrature and diffusion stages retain their own clocks.

The model snapshot groups consecutive entries in `paths` by
`ion_substeps.counts` and gives each path's time interval in
`ion_substeps.durations`. Initial and pending-remesh states carry one
stationary zero-duration path per ion. A pending remesh also exposes
`last_physical_ion_paths` and `last_physical_ion_substeps` on the original
mesh if a physical step preceded it. Fixed schema 59 and remesh schema 60
bind the ideal mode. Other compositions add 128 to their existing
material or thermal schema. For example, barotropic local ions use
165/166 and resistive adiabatic local ions without temperature
conduction use 183/184. Raw and archive restore replay the latest paths,
intervals, current, density, work and thermal update before publication.

### Orbit accuracy and cost

[`benchmark/adaptive_yee_gyration.jl`](../benchmark/adaptive_yee_gyration.jl)
follows two ions through one radian in a uniform field. One stays in a
refined cell, the other in a coarse cell. Both contribute current. Their
charges are small enough for the zero electric trial to be accepted.
Every step checks the fields, nodal continuity and final kinetic energy.
The analytic reference integrates the rotating velocity in continuous
time. The uniform grid uses the fine interval for both ions.

The [Float64 run at `a78ac444`](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/51897709144/job/160453645417)
gave position and velocity orders from 1.961 to 1.997 over two halvings.
The fast ion set the maximum error, identical at each refinement on the
two meshes. The slow ion was more accurate on the uniform mesh.
At the finest interval the maximum errors were 5.08 × 10⁻⁶ in position
and 2.03 × 10⁻⁵ in velocity.

| Mesh | Leaves | Complete steps | Setup (s) | Stepping (s) | Step allocations in total (MB) |
| --- | ---: | ---: | ---: | ---: | ---: |
| One refined cell | 15 | 8 | 0.89 | 0.146 | 78.76 |
| Uniform fine | 64 | 16 | 2.50 | 1.957 | 486.56 |

The totals exclude diagnostic readout. Neither stepping interval included
compilation. These timings cover two dilute tracers with no interface crossing.

In a [four-tracer crossing test](../benchmark/measurements/adaptive_crossings_2026_12_27/README.md),
the orbits cross both the internal interface and the periodic seam. The
observed orders range from 1.188 to 1.998 as the fraction of steps split
into halves changes. The discrete rotations, residence and current
checks agree at both crossing times. All eight raw and archive restores
reproduce the next step in a fresh process.

## Electron number flux and work

With path ion density, request `electron_flow=true` in
`adaptive_yee_hybrid_step` or `adaptive_yee_hybrid_state`. The diagnostic
uses the accepted physical interval and returns the nodal volumes, positive
electron numbers before and after, and three integrated oriented edge loads.
The electron numbers include the fixed background integrated against the
same Whitney nodal basis as for barotropic pressure.

Let `Iᵢ` be the accepted path ion impulse and let
`I_A = dt Cᵀ M_B B_mid` be the magnetic Ampère impulse on the same edges.
The electron number impulse is `Iₙ = Iᵢ − I_A` in normalized units with
electron charge −1. The exact identities `C G = 0` and
`Q_after − Q_before = Gᵀ Iᵢ` imply
`N_after − N_before = Gᵀ Iₙ`. The diagnostic checks the electron identity
on every node, including periodic and coarse/fine interfaces.

The record's `work` gives signed ion, magnetic and electron pairings
`Iᵢ·E`, `−I_A·E` and `−Iₙ·E`. They sum to zero exactly. All three
use the same electric cochain. By default it is the accepted stored field,
or pass `electron_work_field=E` to evaluate any oriented edge cochain on
the physical interval's mesh. For example, supplying the barotropic
pressure cochain recovers positive ion gain as an equal electron loss
and zero magnetic work. In resistive runs the actual ion mover uses the
additional friction correction, whose work is in the model receipt.
The diagnostic computes cochain pairings and does not change the state.

The initial state and a low-level zero step have `electron_flow=nothing`.
A regrid keeps the last accepted interval on its original mesh, returned
as `last_physical_electron_flow` with `physical_refinements`. Pass any
custom work field in that original edge ordering. After the next physical
step the diagnostic uses the current mesh again. Raw checkpoints and
archives reconstruct the diagnostic from the retained magnetic midpoint
witness and accepted nodal continuity data. The diagnostic is a component
of a future thermal-pressure closure. An evolved closure also needs
electron enthalpy transport and pressure work on this same electron flux.

## Model lifecycle

The constructor starts at time and step zero with a stationary nodal
deposit, zero applied electric field and an empty receipt.

- `step!(model)` advances by `model.dt`. `step!(model, dt)` requires a
  positive `dt` that represents the same duration. A zero interval,
  including `-0.0`, changes nothing. A successful step also checks that its
  initial nodal charge matches the previously accepted charge. A failed
  step leaves the accepted state in place.
- `adaptive_yee_hybrid_state(model)` returns a detached copy of `time`,
  `step`, `dt`, `magnetic`, `electric`, `ions`, `paths`, `current` and
  `receipt`, plus the optional records described below. The clock is a
  repeated sum in mesh precision.
- Stepping, regridding, inspection and checkpoint IO take an exclusive
  busy flag. An overlapping call raises an error.

## Electron Joule heat

Set `electron_heat` to a nonnegative initial energy density, either uniform
or per leaf. The model stores extensive energy (density × exact leaf
volume). The reservoir must be fed by resistivity, diffusion or external
power, otherwise the constructor rejects it. With resistivity, each step
adds the per-leaf Whitney Joule work of the accepted current. The
increments sum exactly to `ohmic.joule_work`. The reservoir is passive and
does not feed back on the fields or ions.

The snapshot field `electron_heat` holds `energy`, `deposited` and
`previous` (the energy at the start of the latest physical step), all in
canonical leaf order.

## Barotropic electron pressure

`electron_pressure=κ` with finite `κ > 0` enables `p = κ n²/2`. It requires
ideal Hall (no resistivity) and `AdaptiveYeePathIonDensity`, and it cannot
be combined with `electron_heat`. `κ = 0` selects the pressureless step.

Whitney nodal shapes give exact lumped nodal volumes `Vᵥ`, with each
tetrahedron contributing a quarter of its volume to each vertex. The same
weights give the background nodal charge `Qbgᵥ`. The endpoint nodal
density is `nᵥ = (Qᵥ + Qbgᵥ)/Vᵥ` and must be positive. The pressure term
added to the edge-field target is `-G(κ (n_before + n_after)/2)`, where `G`
is the gradient. Its curl and its work against the Ampère current vanish.
Because `Q_after - Q_before = Gᵀ I` for the integrated edge impulse `I`,
the pressure work on the ions equals minus the change in electron energy
`U = κ Σ Vᵥ nᵥ²/2`. The reported coupled energy adds `U` to the magnetic
and ion kinetic energy. The snapshot's `electron_pressure` record holds the
gradient cochain, `U` before and after, the pressure work on the ions and
the total coupled energy change.

## Adiabatic electron pressure

`AdaptiveYeeHybridPIC` and the low-level `adaptive_yee_hybrid_step` accept
`electron_entropy=S` for a γ=2 electron fluid with positive path-derived
density. The input is one positive extensive tracer per Whitney vertex. With nodal volume `V`, electron number `N` and tracer
density `s=S/V`, the internal energy is `U=S²/(2V)` and pressure is
`p=s²/2`. The specific tracer `a=S/N=sqrt(2p)/n` is the adiabatic
invariant. With the low-level ideal Hall step, pass the returned
`electron_adiabatic.entropy_after` as the next `electron_entropy`. With
resistivity, pass `electron_adiabatic_heat.entropy_after`. The persistent
model carries the accepted tracer into `step!` and exposes the work record
beside the synchronized magnetic flux and ions.

Each edge uses the arithmetic mean `ā` of its two opening specific
tracers. The same edge value determines the conservative tracer transport
and the pressure electric cochain:

```text
S₁ − S₀ = Gᵀ(ā Iₙ)
Eₚ      = −ā G[(S₀ + S₁)/(2V)]
```

Here `Iₙ` is the electron number impulse on the actual candidate path
and magnetic midpoint. When the specific tracer is not uniform, each edge
transfer `ā Iₙ` is rounded once to twice the mesh precision (106 bits for
Float64), and `ā` in `Eₚ` is that transfer divided by `Iₙ`. This keeps the
length of the stored tracer from growing with the step count, and the tracer
and work balances below remain exact. A uniform specific tracer stays exactly
uniform. The step requires the total outgoing tracer at
each node to be less than its opening inventory. It also verifies
positive closing tracer and electron number. The source-free policy
conserves total `S` and uses the midpoint identity
`Σ(U₁−U₀) = −Iₙ·Eₚ`. The ion pressure work is `Iᵢ·Eₚ` and the
magnetic pressure work is `−I_A·Eₚ`. The pressure curl participates in
the Faraday target and its residual, including for nonuniform specific
tracer. The energy receipt includes the same field and orbit residuals
as the Hall step. For spatially constant `a`, the pressure force reduces
to the barotropic law with `electron_pressure=a²` at admitted timesteps.

Select one of adiabatic tracer, barotropic pressure or the separate
per-leaf heat reservoir. Both the adiabatic transport and pressure work
use the accepted trajectory on the fully periodic complex.

### Heat sources for adiabatic pressure

With `electron_entropy`, the persistent model accepts
`electron_heat_power_density` and its optional pulse envelope, or a
collection passed through `electron_heat_sources`. It first solves the
adiabatic pressure and ion/field step. It then integrates the source over
that physical interval and distributes each leaf's heat to the vertices
using its Whitney nodal-volume weights divided by the leaf volume. The
nonnegative weights preserve the exact ideal heat.

With positive resistivity, the ion mover uses the electric cochain less
its Ohmic part, and Faraday uses the full cochain. The pressure tracer
still follows the difference between the accepted ion and midpoint Ampère
impulses. The resistive field loses exactly `h J_A·E_η` to Joule work.
The heater projects the exact accepted leaf Joule work with the same
Whitney weights and can add external power from the same interval. Both
persistent and low-level resistive steps return the heated closing tracer.
The persistent model also supports simultaneous external heating.

At each heated vertex the model recovers `S=sqrt(S₀²+2V ΔU)` with
nearest rounding to twice the mesh precision, where `S₀` is the
post-adiabatic tracer. A source too small to increase the stored tracer
preserves exactly `S₀`. An unheated vertex bypasses rounding altogether.
This split applies the resulting pressure starting with the next physical step.

The `electron_adiabatic_heat` record saves the signed
`storage_rounding = energy_after − energy_before − sum(nodal_heat)`
alongside the ideal leaf and nodal deposits and the accepted tracer.
In a resistive step, `leaf_joule_heat` and `leaf_external_heat` identify
the two source contributions to `leaf_heat`. Opening heater energy is the
adiabatic solver's closing energy. The system energy change is the pressure
step's `coupled_energy_change` plus the heater energy gain. This credits
the Ohmic magnetic loss using the accepted represented thermal gain and
keeps source storage rounding in its own receipt.
Construction and remeshing deposit zero heat. A pending remesh retains
the last physical heater record on its original hierarchy in
`last_physical_electron_adiabatic_heat`, and remaps the already heated
tracer. Mesh work compares the accepted electron energies before and
after remapping.

### Temperature conduction for adiabatic pressure

With `electron_entropy`, a positive scalar `electron_diffusivity=κ`
enables a conduction pass after adiabatic transport and any external or
Joule heating. At each vertex it uses the accepted temperature
`Tᵢ=Uᵢ/Nᵢ`. Each adjacent leaf pair supplies an integrated scalar face
conductance `2 dt κ A/(w_left+w_right)`, including periodic seams and
coarse/fine face tiles. The pass distributes that conductance across
vertex pairs by multiplying the two normalized Whitney nodal-volume
weights. Repeated pairs add to a single symmetric conductance `Gᵢⱼ`.
The projection changes the effective conductivity. For a long wave along
one axis of a uniform cubic mesh, the stencil gives a conductivity of
`5κ/2`. The derivation below assumes a constant electron density.
Accuracy at refinement interfaces still needs measurement.

A pair moves `Gᵢⱼ(Tᵢ−Tⱼ)` from vertex `i` to vertex `j`. The step
requires `sum_j Gᵢⱼ < Nᵢ` at every vertex, which leaves a strictly
positive coefficient on the opening energy in each row. The ideal nodal
increments sum to zero. Each pair contributes the nonnegative opening
affinity `Gᵢⱼ(Tᵢ−Tⱼ)²/(TᵢTⱼ)` to the conductive entropy receipt.

The `electron_adiabatic_conduction` record holds the ideal signed nodal
heat, opening-temperature entropy production, accepted tracer, and signed
storage rounding. The pass recovers the tracer from the new energy with
a square root rounded to twice the mesh precision and retains the opening
tracer for unresolved transfers. The next pressure step uses the accepted
conductive endpoint. Conduction has no flux cap or leaf subcycling in
this closure. It makes no transfer at construction or remesh. A pending
remesh exposes the original interval's
`last_physical_electron_adiabatic_conduction` and rebuilds the links for
the next physical step.

#### Conductivity of a periodic temperature wave

On a periodic mesh of cubes with side `a`, each corner has one eighth of
the leaf's nodal volume. Take a mode that varies only along x, with phase
`θ = ka` per cell and electron number density one. Averaging the mode over
the corners gives the amplitude factor `cos(θ/2)`. Projecting back to
vertices gives the same factor again. The two neighbouring cell centres
contribute `2cos(θ)` along x and `2` along each transverse axis. Subtracting
the six outgoing contributions gives the following decay rate.

```text
λ = (2κ/a²) [3 − cos²(θ/2)(2 + cos θ)]
  = (κ/a²) [10 sin²(θ/2) − 4 sin⁴(θ/2)]
```

The ratio `λ/k²` tends to `5κ/2` as `a` decreases. This factor applies to
the projected adiabatic temperature law. The separate leaf reservoir uses
the two-point face flux described below.

[`benchmark/adaptive_yee_conduction.jl`](../benchmark/adaptive_yee_conduction.jl)
uses complete Float32 and Float64 steps with a stationary unit background,
no live ions and zero magnetic field. It checks both harmonics of the
temperature pointwise against `(1 − dt λ)` per step. The first harmonic
estimates the spatial order from 8, 16 and 32 cells along x at fixed
length. Two transverse cells keep the mesh cubic. The time study fixes
eight cells along x and takes one, two and four steps over the same
interval. Its reference is `exp(−λt)`. The expected orders are two in
space and one in time. The benchmark logs elapsed time, compilation,
recompilation and garbage collection for geometry, model setup, stepping
and readout. The summary includes the bytes allocated in each phase and
the process peak memory so far.

The [Float32](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/51900048911/job/160461183397)
and [Float64](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/51900048911/job/160461183196)
jobs passed all five configurations each at `048adb77` with `-O0`. The
two spatial orders were 1.930 and 1.982. The time orders were 1.042
and 1.021. Both precisions gave 2.4824 for the effective conductivity
at 32 cells. The largest pointwise discrepancies from the discrete
reference were 2.49 × 10⁻¹⁴ and 4.44 × 10⁻¹⁶ respectively. An earlier
[combined run](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/51878690836/job/160392682190)
at `5bf4304d` reached 180 minutes without reporting the first measurement.
A [combined rerun](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/51904084160/job/160474058024)
at `6a4f5170` with Julia's default optimization also passed all ten
configurations with the orders shown above. The timeouts supply no
baseline for estimating a speedup.

## Electron heat diffusion

For the separate leaf reservoir, `electron_diffusivity` runs with or
without resistivity. Heat capacity per volume is fixed and uniform, so temperature
is the energy density `u_i = E_i/V_i`. Diffusion runs after the Joule
deposit and any external heat, and it uses that state for all transfers.
After the exact transfers, each changed leaf energy is rounded down to twice
the mesh precision and the largest changed leaf takes the exact remainder, so
the total is unchanged and stored energies keep a bounded length.
The snapshot's `electron_diffusion` vector holds the resulting net energy moved
into each leaf in the latest step. It is zero after construction or a regrid.

**Scalar or diagonal.** Pass a nonnegative scalar or an `(κx, κy, κz)`
tuple. Equal entries are the scalar policy. Zero coefficients mean Joule
heating only. A face segment or periodic seam with area `A` moves
`h κₐ A (u_i - u_j)/d` from leaf `i` to leaf `j`. Here `a` is the normal
axis and `d` is the sum of the two normal half-widths. At a refinement
interface each fine segment contributes once, and a self-seam contributes
nothing. Every leaf must satisfy

```text
h Σ_f κ_axis(f) A_f / d_f ≤ V_i
```

so the update is a convex combination that conserves energy exactly and
keeps densities in range. The bound is checked at construction, regrid
and restore, and a violation is rejected. The two-point flux can give a
nonzero normal flux for a purely transverse temperature gradient at a
refinement interface. The [refined slab test](../benchmark/measurements/adaptive_crossings_2026_12_27/README.md#transverse-heat)
measures a flux density error of 1/3 at all three resolutions for a unit
transverse slope and unit normal diffusivity.

### Limited transverse reconstruction

Use `electron_diffusivity=(coefficient=κ, reconstruction=:limited_linear)`
to account for the transverse displacement of the two centres. This
option accepts one constant scalar or diagonal coefficient with at
least one positive entry. The optional heat-flux cap, Joule work and
external sources still apply. The diffusion stage takes one pass.
Regional coefficients, Spitzer diffusion and diffusion substeps use
separate policies.

The four tiles on a 2:1 face have equal area. For tile i, reflect its
centre through the coarse face centre in the two tangential directions
to find the opposite tile j. This also works on a periodic seam. Let
C be the coarse temperature and Tᵢ, Tⱼ the two fine temperatures.
The linear fit to the four fine values gives a tangential offset
(Tᵢ − Tⱼ)/2 at i. Limit the slope on each diagonal by taking the
smaller magnitude of the two one-sided changes when their signs agree,
and zero otherwise.

```text
Cᵢ = C + minmod(Tᵢ − C, C − Tⱼ)
heat from coarse to fine i = dt κₐ Aᵢ (Cᵢ − Tᵢ) / d
```

The reconstructed value lies between C and Tᵢ. The limiter cannot
reverse a two-point transfer or increase its magnitude. The original
per-leaf positivity bound therefore suffices. After any flux cap, the
step checks each donor's outgoing total against its opening energy and
applies the same signed transfer to both leaves. Equal-level faces
retain the original two-point law.

The opposite offsets sum to zero. Before capping, the total over the
face is unchanged and an affine temperature varying only across the
tangents gives zero flux on each tile. An oblique gradient can activate
the limiter and redistribute flux between the tiles. In the
[oblique test](../benchmark/measurements/adaptive_face_heat_2026_12_27/README.md),
the mean gradient error on the face falls as one third of the coarse
cell width. Individual tile errors persist under refinement. Applying
a cap separately to each tile can also change the total over the face.

### Fixed regional diffusivity

A vector gives one scalar or one 3-tuple per leaf. A face combines the
half-cell resistances `w_l/(2κ_l) + w_r/(2κ_r)` and transmits `h A` divided
by their sum. A zero coefficient on either side insulates the face. On
regrid, refined leaves inherit the parent region, and coarsening requires
each new leaf to lie in one region. Equal sibling profiles combine at their
parent.

Worked example: two unit cubes on a periodic x axis with `(1,0,0)` and
`(4,0,0)`, `h = 1/4`, energies `(1,0)` and no Joule work. Each x face moves
`2/5`, giving `(1/5, 4/5)`.

### Bounded Spitzer diffusivity

```julia
electron_diffusivity = (
    reference_temperature = 1,
    reference_diffusivity = 1//8,
    maximum_diffusivity = 1//2,
)
```

All three values are finite and positive, and `maximum ≥ reference`
diffusivity. With `θ = E/V`,
`κ = min(κ_max, κ_ref (θ/θ_ref)^(5/2))`. Below the cap the power factor is
a downward-rounded mesh-precision mantissa times an exact rational scale.
The default `discretization=:cell_resistance` evaluates `κ` per leaf and
combines half-cell resistances, so a face next to a cold leaf
(`θ = 0`, so `κ = 0`) is insulating. The positivity bound uses `κ_max` on
both sides. The actual `κ` and the optional flux cap only shrink the
weights.

#### Cold leaves with interpolated face temperature

`discretization=:face_temperature` evaluates one coefficient at
`θ_f = (w_r θ_l + w_l θ_r)/(w_l + w_r)` and moves
`2h A κ(θ_f)(θ_l - θ_r)/(w_l + w_r)`. A hot–cold face therefore conducts
heat into the cold leaf. Since `0 ≤ κ(θ_f) ≤ κ_max`, the same bound keeps
the update convex and conservative. Worked example: two unit leaves with
`θ = (1, 0)`, `h = 1/4`, `θ_ref = 1/2` and `κ_ref = κ_max = 1`. Each common
face moves `1/4`, or `1/8` with cap `1/2`. Cold-front convergence is not
qualified.

### Prescribed external electron heat

`electron_heat_power_density` is a nonnegative scalar or an array of size
`mesh.nbase`. Refined leaves inherit their base cell's value. Each step adds
exactly `dt · V_leaf · power` to each leaf, after the Joule deposit and
before diffusion. It needs the heat reservoir but no resistivity or
diffusion, and an all-zero source is ignored. The snapshot field
`electron_external_heat` holds `power_density`, `next_leaf_supply`,
`last_supply` and `cumulative_supply`. A regrid rebuilds the per-leaf
supply from the base profile. Regrids and rejected steps add no heat.

`electron_heat_envelope=(times=..., gains=...)` scales the source by a
nonnegative piecewise-linear pulse that is zero outside its knots. The
pulse is integrated exactly over each interval
`[(step-1)dt, step·dt]`, including knot crossings. Worked example:
`times=(0,1,2)`, `gains=(0,1,0)`, unit cell, power 2 and `dt = 1/2` give
additions `1/4, 3/4, 3/4, 1/4`.

Use `electron_heat_sources` to combine independent sources. Each entry
has a `power_density` scalar or base-cell array and may include its own
`envelope`. A source without an envelope supplies constant power. Pass the
entries as a nonempty tuple or vector in place of the single-source keywords.
Initialize the reservoir with `electron_heat`, which may be zero. For example,
`heater` can target a subset of base cells while the scalar background heats
every cell.

```julia
electron_heat_sources = (
    (power_density = 1//8,),
    (power_density = heater, envelope = (times = (0, 1, 2), gains = (0, 1, 0))),
)
```

At each leaf the sources add `V_leaf Σ_s P_s ∫ g_s(t) dt` over the
physical step. The integral uses each source's represented knots, and
zero-power sources are discarded. The snapshot combines
`next_leaf_supply`, `last_supply` and `cumulative_supply` across the
schedule. Its `sources` field reports each active source's base profile,
envelope and total supply for the last step and since initialization.
Regrids keep each source's total power and rebuild its leaf distribution.
The model checks the source order, base profiles, leaf supplies and
integrals at the pulse knots before stepping, regridding, reporting or
restarting. A change to the cached leaf supply alone could otherwise
deposit a different heat from the reported integral.

### Constant tensor transport

```julia
electron_diffusivity = (tensor = ((1, 1, 0), (1, 1, 0), (0, 0, 0)), displacement = 1)
```

The tensor is symmetric positive semidefinite and fixed in the Cartesian
frame. `δ` is at most half the shortest period. An exact LDLᵀ gives
`K = Σ a_s u_s u_sᵀ` with `a_s > 0` and `max(abs, u_s) = 1`. Each leaf is
translated by `δ u_s`. An overlap of volume `V` with another leaf has
exchange weight `dt a_s V/δ²`, and its projected area for the flux cap is
`V/δ`. Incident weights must not exceed each leaf's volume. On a uniform
grid aligned with the shift, the update is a centered second difference.
On refined meshes it is a leaf-averaged nonlocal stencil, so convergence
needs joint mesh and `δ` refinement. A zero tensor turns diffusion off.

### Field-aligned transport

```julia
electron_diffusivity = (parallel_diffusivity = 1//16, displacement = 1//2)
```

The heat stage freezes the accepted endpoint magnetic cochain. Each leaf's
direction is the exact volume average `B` of the Raviart–Thomas field on
its tetrahedra. For nonzero `B`, the leaf is translated by
`±δ B/max(abs, B)`. Each overlap of volume `V` contributes the paired
coefficient

```text
dt κ max(abs, B)² V / (2 δ² B·B)
```

times the difference of the post-deposition densities. With a cap `F`, each
half-weight overlap moves at most `dt F V/(2δ)`. A zero leaf mean starts no
overlaps, but it can still be reached by others. A uniform field reproduces
the rank-one tensor `κ B Bᵀ/(B·B)`. The incident-weight bound is checked
before the cap, and failure rejects the whole step.

#### Bounded Spitzer transport along the field

`parallel_diffusivity` may be the three-parameter Spitzer tuple. Each
overlap uses `κ(θ_link)` with `θ_link = (θ_l + θ_r)/2` from a single frozen
snapshot. Two cold leaves exchange nothing. The positivity check uses
`κ_max` on every realized link, even with zero heat. The `discretization`
choice does not apply here.

### Face heat-flux cap

`electron_heat_flux_cap=F` (finite, positive, energy per area per time)
limits each face segment's transfer to `h A F` and keeps its sign. The
positivity bound still uses the uncapped weights. Worked example: two
unit cubes with diffusivity `(1,0,0)`, `h = 1/4`, heat `(1,0)` and `F = 1/2`.
Each x face moves `1/8`, giving `(3/4, 1/4)`.

### Level-local diffusion substeps

`electron_diffusion_substeps` splits the diffusion stage so that fine leaves
do not limit the whole hierarchy:

- an integer `m ≥ 1` gives every leaf `m` substeps;
- `:level` gives leaf `i` the count `m_i = 2^(ℓ_i - ℓ_min)`;
- `(base=m, per_level=flag)` gives `m·2^(ℓ_i - ℓ_min)` if `flag`, else `m`.

`m = 1` without level scaling is the single pass. A face between leaves `l`
and `r` uses `m_e = max(m_l, m_r)` and acts on ticks that are multiples of
`M/m_e`, where `M = max_i m_i`. It moves `(X_e/m_e)(ū_l - ū_r)`, where
`X_e` is the full-step exchange and `ū` is each leaf's density held from the
start of its current substep. A cap clips this to `±h F A/m_e`. A coarse
leaf applies the accumulated fine-face transfers at the end of each of its
own substeps, which acts as a flux register. The per-leaf bound becomes
`h Σ_f κ A_f/d_f ≤ m_i V_i`. Energy is conserved exactly, and a negative
leaf energy rejects the step. The snapshot reports the counts as
`electron_diffusion_substeps`.

Substeps need a scalar, diagonal or regional face diffusivity. Spitzer,
tensor and field-aligned laws are rejected, as is zero diffusivity. Fields
and ions still use the single global `dt`.

## Regrid an accepted boundary

`regrid!(model, mesh)` replaces the hierarchy at the accepted clock. The
new mesh must have the same periodic domain, base counts and precision.

- Magnetic flux transfers by exact Raviart–Thomas integration, with checks
  on integrated divergence and seam fluxes.
- Ions keep their represented state. The new mesh gets their stationary
  deposit, zero edge impulse and zero applied electric field.
- Fixed density, path-density background and resistivity transfer as
  piecewise-constant fields. Refined leaves inherit values, and coarsening
  across unequal values is rejected. With path density every destination
  leaf must keep a positive total density.
- Electron heat transfers by exact volume overlap, so total heat is
  conserved. The diffusion bound is rebuilt on the new mesh.
- With barotropic pressure, nodal volumes and background charge are rebuilt
  and the ions redeposited. A nonpositive nodal density is rejected.
- With adiabatic pressure, split the old tracer into fixed background and
  particle contributions by the same Whitney shape used for electron
  number. Transfer the integrated leaf background by exact volume overlap.
  Redeposit each marker's tracer, sampled from its old specific tracer, at
  the same physical position. This preserves total tracer and a uniform
  specific tracer exactly. A nonuniform tracer is shortened like the leaf
  energies above. A nonpositive closing tracer or electron number
  rejects the transfer. A request with identical refinements preserves
  the current state directly.

While a regrid is pending, the snapshot adds `last_regrid`, `mesh_work` and
`last_physical_receipt`. `mesh_work` is the sum of
`½ b_newᵀ M₂ b_new - ½ b_oldᵀ M₂ b_old` since the last physical step.
`physical_refinements` is the hierarchy of that step. The snapshot also
adds `last_physical_ohmic`, `last_physical_electron_heat` and
`last_physical_electron_diffusion` when those models are active. With
pressure it adds `pressure_mesh_work` and `coupled_mesh_work` (magnetic
plus electron). The latest physical electron record remains available as
`last_physical_electron_pressure` or `last_physical_electron_adiabatic`.
The `last_regrid.electron_pressure` report records the signed change in
electron energy caused by the mesh transfer. The clock stays fixed and the
next physical step replaces the pending history with its own receipt.

## Checkpoint and continuation

`save_checkpoint(path, model)` writes an atomic raw checkpoint, and
`load_checkpoint!(target, path)` restores it. `archive_run(path, model;
rng_seed)` writes the same payload inside a checksummed schema-4 run
archive. `load_archive(path)` returns its metadata and payload, and
`load_archive!(target, path)` verifies the checksum, then restores it.

The target must be built with the same precision, hierarchy, density
configuration, `dt`, solve controls and physics options (resistivity, heat
law, cap, external sources and envelopes, pressure, substeps). Its own fields
and ions are replaced by the saved phase. For adiabatic restart, supply
positive tracer on the target hierarchy to select the policy. The saved
tracer replaces this input. The checkpoint stores the latest accepted
phase and the input to that step. Restore replays the step from that input and checks
fields, trajectories, current, work, heat and pressure records before
publishing. A pending regrid also stores the physical origin and the
ordered replacement hierarchies, and restore replays each transfer and the
mesh work. Save runs the same validation. A failed restore leaves the
target unchanged, and continuation needs no startup kick.

The [geometry convention](ADAPTIVE_YEE_TOPOLOGY.md#geometry-and-restart)
also applies to the Hall operator, deposition and each transfer. To
continue a historical configuration without a `geometry_policy` key,
pass `legacy_numbering=true` to `AdaptiveYeeHybridPIC`. A remeshed state
and its physical origin must use the same convention.

The limited reconstruction has its own versioned policy and records
its normalized diagonal coefficient. Regridding rebuilds the opposite
tile pairs. Checkpoints cannot switch between this law and the two-point
law. Earlier models with diffusion, adiabatic pressure or an external heat source use `_v2`
policies, since bounded storage changes their replayed state. Files with the
earlier `_v1` policies are rejected. The configuration also names the solver of
the ion orbits, so files written before orbits followed Broyden's method are
rejected as well.

The configuration field `coupled_trial_policy` records that each outer
iteration evaluates one coupled trial. Earlier Broyden checkpoints counted
one extra evaluation on each physical step. Restore checks that old count,
corrects it and replays the entire step. This includes the physical step
stored as the origin of a pending remesh.

The payload schema is chosen by the first row below that matches the
configuration (`_ayhym_checkpoint_format` and `_ayhym_regrid_format`):

| Configuration | Prescribed density | Path density | Pending regrid |
|---|---|---|---|
| Ideal Hall with local ion intervals | — | 59 | 60 |
| Adiabatic tracer with temperature conduction | — | 57 | 58 |
| Resistive adiabatic tracer, with optional external heat | — | 55 | 56 |
| Adiabatic tracer with external heat | — | 53 | 54 |
| Source-free adiabatic tracer | — | 51 | 52 |
| Barotropic pressure | — | 37 | 38 |
| Limited transverse reconstruction | 61 | 62 | 63 |
| Independent external heat sources | 48 | 49 | 50 |
| Diffusion substeps (any face law, cap, source) | 45 | 46 | 47 |
| Field-aligned Spitzer | 42 | 43 | 44 |
| Field-aligned constant | 39 | 40 | 41 |
| Pulsed external heat | 34 | 35 | 36 |
| Constant external heat | 31 | 32 | 33 |
| Constant tensor | 28 | 29 | 30 |
| Spitzer, `:face_temperature` | 25 | 26 | 27 |
| Spitzer, `:cell_resistance` | 22 | 23 | 24 |
| Fixed diffusivity with flux cap | 19 | 20 | 21 |
| Fixed diffusivity, no resistivity | 16 | 17 | 18 |
| Regional diffusivity with resistivity | 13 | 14 | 15 |
| Scalar/diagonal diffusivity with resistivity | 10 | 11 | 12 |
| Joule heat reservoir only | 7 | 8 | 9 |
| Resistive, no reservoir | 4 | 5 | 6 |
| Ideal Hall | 1 | 2 | 3 |

For any other admitted path-density row, add 128 to the listed
path-density and pending-regrid schemas when local ion intervals are
enabled. Add 256 to the number of any configuration with named ion species.

## Tests and open validation

- `test/models/adaptive_yee_hybrid_pic.jl` follows complete steps with moving
  ions: uniform flow, friction, barotropic and adiabatic pressure, gyration
  with local intervals, and changes of the mesh.
- `test/models/adaptive_yee_hybrid_heat.jl` compares heat sources and every
  conduction law with closed forms, and the substeps with a separate two-level
  calculation.
- `test/models/adaptive_yee_hybrid_restart.jl` checks the format numbers in the
  table above, restarts, damaged files, and files with a pending regrid.
- `test/coupling/adaptive_yee_ion_orbit.jl` and
  `test/fields/adaptive_yee_hall_induction.jl` check one orbit and the field
  equations by themselves.

Convergence with fully coupled fields at refinement crossings and with
adiabatic pressure on refined meshes remains open. Tensor or limited adiabatic conduction,
per-leaf field stepping and device backends remain open.
