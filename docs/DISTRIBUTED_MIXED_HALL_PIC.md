# Live ions on mixed Hall pencils

`distributed_mixed_hall_pic` advances a D2 or D3 hybrid PIC state on CPU MPI
pencils. Each rank stores complete SBP x lines for one transverse tile and the
ions in that tile. Each x face can absorb outgoing ions, reflect them
specularly or absorb a fraction of their weight. Fully absorbing faces
can inject Maxwellian ion fluxes. Transverse
motion is periodic and may cross any number of pencil boundaries. The field advance and boundary laws are those of the
[fixed-moment operators](DISTRIBUTED_MIXED_HALL_OPERATORS.md); the serial
counterpart is [open Hall PIC](OPEN_HALL_HYBRID.md).

The tests run on four ranks and use the serial model, which has its own tests, as the
reference. `test/mpi/pencil_mixed_hall_pic.jl` compares complete steps of five plasmas in two
and three dimensions, which together use every ion wall, heat conduction law, bath and the
thermostat. `test/mpi/pencil_mixed_hall_step.jl` covers the step-doubling controller and
`test/mpi/pencil_mixed_hall_reservoir.jl` the injection of ions.
`test/mpi/pencil_mixed_hall_state.jl` covers checkpoints, also on another number of ranks,
and refused models and files.

## Construct and advance

Load MPI, PencilArrays and PencilFFTs, then call every operation on all
ranks of the communicator in the same order. Pass disjoint local ion seeds
with the same species order on every rank (a species may be empty on a rank).
Populations use ordinary CPU arrays, the operator precision and three
velocity components. Seeds must deposit density at least `physics.nfloor`
at every node.

```julia
using HybridPlasmaPIC, MPI, PencilArrays, PencilFFTs

op = distributed_mixed_shock_operators((9, 8), (1.0, 1.0))
B = ntuple(_ -> distributed_field(op), 3)
fill!(parent(B[3]), 0.25)
physics = HybridModel(IsothermalElectrons(0.1); nfloor = 1e-6)
sim = distributed_mixed_hall_pic(op, physics, local_ions, B; shape=TSC())
step!(sim, 1e-4)
state = mixed_hall_pic_state(sim)
```

The constructor copies and routes the seeds, projects the initial field, and
computes the ion moments and Ohm fields. `shape` is `CIC()` (default),
`TSC()` or `PCS()` on every rank.

Keywords:

- `pressure` and `electron_inflow_pressure`: positive pressure pencil and
  face pair for `EvolvingElectrons`.
- `targets`, `sat_speeds`: magnetic targets and penalty coefficients of both faces. By default
  a coefficient is the mean inward drift of the `sources` at its face, and an inflow needs
  `targets`; see
  [the magnetic penalty](OPEN_HALL_HYBRID.md#the-magnetic-penalty-at-an-inflow).
- `electron_conductivity`, `electron_thermal_bath`,
  `electron_outward_heat_flux`: as in the
  [fixed-moment API](DISTRIBUTED_MIXED_HALL_OPERATORS.md#coupled-scalar-electron-pressure).
- `electron_temperature_relaxation` sets a volumetric thermostat for
  evolving electrons.
- `ion_boundary` selects `:absorbing`, `:specular` or an absorption
  fraction separately on the low and high x faces. Both default to
  `:absorbing`. `max_ion_wall_contacts` bounds fractional or sheathed trajectories.
  `ion_sheath_potential=(Vleft,Vright)` selects an optional prescribed
  material-minus-plasma potential on each face.
- `sources`, `reservoir_seed`, `namespaces`, `max_births`, `max_particles`,
  `max_draws`, `source_flux_profiles`: ion injection (below).
- `max_levels`, `field_rtol`, `field_atol`, `pressure_rtol`,
  `pressure_atol`: field controller (below).
- `rtol`, `atol`, `state_rtol`, `state_atol`, `work_rtol`, `work_atol`:
  projection controls.

Each simulation owns its operator scratch exclusively. Pass the same simulation
on every rank. Before a step, the ranks agree on the controller and on whether
they will plan births and advance pressure. An invalid model, face pair or
timestep on one rank rejects the collective call.

### Particle layer

Particles belong to the rank that owns their lower-cell node.
All three shapes fold stencil weights onto the two physical x endpoints and
wrap transversely; a folded entry adds to its endpoint even when another
stencil entry has the same index. Migration wraps transverse coordinates.
The boundary drift completes before migration. The retained x coordinates
must lie in `[0, Lx]`, including reflected contacts stored on an endpoint. Each moment deposit sends one packet (charge plus
three charge-weighted velocity components) per receiving rank, sums exactly,
divides by the nodal volume `Hx[i]*dy` (2D) or `Hx[i]*dy*dz` (3D), and
rounds once. E and B gathers share one remote-node request.

### Stationary specular ion walls

For example, set `ion_boundary=(:specular, :absorbing)` on every rank to
reflect ions at the low x face and keep the high face open. A reflecting
face requires zero represented injector rate. Each face keeps its separate
magnetic and electron heat settings. No ion crosses the wall, so electrons
carry enthalpy through it only with the current.

The wall uses the post-Boris velocity. Exact normal displacement decides
whether the particle reaches a face, including contact at the end of the
interval and an outward trajectory starting on a face. A grazing particle
with zero normal speed has no contact. A reflection flips only the normal
velocity, which preserves kinetic energy and tangential momentum exactly.
Two reflecting faces support arbitrarily many hits by folding the exact
displacement and counting alternating contacts. At a final-time hit the
accepted state carries the inward velocity. With one reflecting face a
particle can subsequently leave through the opposite absorbing face in the
same step.

`report.ion_wall` holds an exact receipt for each species and face.
`normal_impulse` is the impulse **to the wall** in x, negative at the low
face and positive at the high face. Particle momentum gains its opposite.
`contacts` counts all reflections. For a retained reflected particle the
signed and absolute differences between stored and exact normal position
are assigned to its last reflecting face. Normal position rounds once.
The velocity flip has zero rounding and the stationary wall does zero work.
Absorbing exits carry their actual outgoing velocity and energy in
`report.exits`. The global balance adds birth and kick momentum and
subtracts wall impulse before comparing with retained plus exiting momentum.

Fractional faces use the same deterministic represented weight split and
contact order as [serial Open Hall](OPEN_HALL_HYBRID.md#stationary-ion-walls).
The rank tracing a trajectory records each contact before migration. The
global exact sum closes mass, charge, all three momentum components and
kinetic energy. `report.ion_energy_lost` includes partial removal and
whole exits, while `report.exits` counts whole records. Fractional and
specular faces require zero represented injection, also with a flux
profile. A contact-limit rejection leaves the prior distributed state
and source phase intact.

### Prescribed thin ion sheath

The native solver applies the [serial thin sheath law](OPEN_HALL_HYBRID.md#prescribed-thin-ion-sheath)
on the rank owning each privately advanced particle. Every rank agrees
on the signed potentials and face fractions. The exact per-particle
test compares the post-kick normal kinetic energy against `q V`;
a tie reflects specularly. Admitted ions lose or gain `q V` in normal
kinetic energy on reaching the material. Reflected weight returns with
its original plasma-side speed. Active sheath faces require zero source
flux, including when a flux profile is supplied.

With zero absorption, all incident ions return to the plasma. In that
case only the normal current contributes to electron enthalpy at the
face. See the [checkpoint policy](CHECKPOINT_MIGRATIONS.md#reflecting-faces-with-a-sheath).

The global `report.ion_wall` includes ordered per-species and per-face
material arrival energies, signed sheath work on collected ions and
barrier-turning receipts. `report.ion_energy_lost` remains the exterior
kinetic loss used in conservation checks. The same receipt applies to
newborns that contact a face during their remaining flight. Matching
and changed-layout restore preserve the signed aggregate histories and
check their material/exterior energy and momentum identities before
publication.

### Affine electron heat flux

For evolved pressure,
`electron_thermal_bath=((outward_flux=(intercept=q0, slope=q1),), nothing)`
prescribes an affine outward flux on the low x face and insulates the high
face. Each face independently takes insulation, constant flux, affine flux,
or a Robin bath. A zero slope gives constant flux.

The step length `h` advances an exact source clock. On an interval opening at
`t`, the four RK4 pressure stages sample `q0 + q1*s` at
`s = t, t+h/2, t+h/2, t+h`, and the ideal heat is the analytic integral over
the interval. `report.field.thermal.boundary_heat` keeps the outward and
inward stage sums apart from the net, including when the flux changes sign.

`mixed_hall_pic_state(sim).heat_phase` holds the exact elapsed source time
and cumulative boundary heat; the public `time` is rounded sequentially. With
injection active, heat and reservoir clocks agree exactly. Variable step
lengths are allowed. A relaxing Robin temperature
([serial guide](OPEN_HALL_EVOLVING_PRESSURE.md)) uses the same clock.

### Finite-capacity Robin baths

Give a Robin face a positive `heat_capacity` for the whole transverse face
to evolve its temperature with the electron pressure.

```julia
electron_thermal_bath = (
    (coefficient = 0.1, temperature = 1.0, heat_capacity = 2.0),
    nothing,
)
```

The bath starts with energy `C*T0`. Each RK4 stage uses its current
`T_b = E_b/C`, and the exact total ideal heat leaving the plasma enters
the bath with the opposite sign to the plasma source. The boundary
receipt records ideal outward heat and represented inward heat separately.
Their sum is the gas-side rounding defect paired with the ideal bath update.
The occupied finite faces use the existing cumulative heat phase, with
`E_b = C*T0 + cumulative.outward - cumulative.inward` on each face.

Each RK4 interval must satisfy the plasma heat bound and
`h*A*coefficient/C < 1` on every finite face. The full area `A` is the
transverse node area times the global transverse count. Stages and
endpoints require positive bath energy.

Low-level `advance_mixed_hall_field!` callers pass `bath_energy=(low,high)`
with exact opening energies on finite faces and `nothing` elsewhere.
Add `thermal.boundary_heat.ideal_outward` from the returned receipt in
each finite slot to obtain the next opening energy.

### Volumetric temperature relaxation

Set `electron_temperature_relaxation=(rate=ν, temperature=Θref)` in
`distributed_mixed_hall_pic` or `distributed_mixed_hall_step_workspace`.
Both inputs can be scalars, or ordinary arrays with the global grid shape
`op.n` and grid precision. Supply identical values on every rank. The
workspace copies and binds the global profile as read-only configuration.
During an advance each rank uses only its owned logical ranges of that
profile. The frequency is finite and nonnegative, and the reference
temperature is finite and positive. A zero frequency everywhere selects
the existing pressure policy.

At each pressure RK stage the local source is `ν(n Θref−pe)`, using
that stage's pressure and the frozen deposited density. It adds `ν`
to the local conduction and Robin pressure-row bound. Each attempted
interval requires its time times the combined bound to be less than one.
The collective pressure advance retains its positive stage and
endpoint checks.

The thermostat stores exact ideal heating and cooling magnitudes and
signed represented work in `thermal.thermostat`. Their accounting uses
the same SBP node volumes as electron internal energy. Step doubling
sums only accepted fine transfers. The latest thermostat record is in
`mixed_hall_pic_state(sim).report.field.thermal.thermostat` and the
componentwise sum is in `thermostat_cumulative`. The net ideal work is
`heating−cooling`, and its storage defect is `represented−(heating−cooling)`.
Conduction and each face bath retain their own separately paired work.

## State, phase and exit work

Each step follows the serial synchronous, first-order order:

1. Projected RK4 advances B, and any evolved pressure, with the current ion
   moments held fixed.
2. Ohm's law gives E at the new field phase; E and B are gathered at the
   starting ion positions.
3. Boris kick, then a full-step ballistic drift through the configured x
   face laws.
4. Survivors migrate to their new owners and give the new moments and Ohm
   field.

`mixed_hall_pic_state(sim)` returns the clock, owned particles, fields and
the last global receipt; treat it as read-only. The receipt gives exact
mass, charge, momentum, count and kinetic energy per species and face (low,
high), the kick kinetic-energy change, the electric work and their
difference, plus the field and thermal reports. Any failed check leaves the
published state unchanged.

## Field controller

By default each step makes one projected RK4 field and pressure advance of
length `h`. An integer `max_levels` enables the serial `OpenHallHybrid`
dyadic step-doubling controller:

```julia
sim = distributed_mixed_hall_pic(op, physics, local_ions, B;
                                 max_levels = 3, field_rtol = 1e-8, field_atol = 0)
```

Level `L = 0, 1, …, max_levels` splits the step into `2^L` segments of length
`δ = h/2^L`. Each segment takes one RK4 step of `δ` and two of `δ/2` from the
same base, with ion moments fixed, and accepts the fine result if (using exact
global maxima)

```text
max|B_coarse - B_fine| ≤ field_atol + field_rtol · max(max|B_base|, max|B_fine|)
max|p_coarse - p_fine| ≤ pressure_atol + pressure_rtol · max(p_base, p_fine)   # evolved pressure
```

The full step and the first half step of a segment share their first rate. A
failed segment restarts the step at the next level, where the first half step of
the failed level becomes the first full step. Levels whose `δ` breaks
the conduction or Robin heat bound are skipped. For a finite bath the
coarse and fine paths share the same opening energy, and the second half
starts from the first half's endpoint. The controller applies the pressure
tolerances to the energy difference scaled by `max_face(n)/C`.
Defaults are
`field_rtol = pressure_rtol = sqrt(eps(T))` and `field_atol = pressure_atol = 0`;
pressure tolerances are rejected for isothermal electrons. Require
`field_rtol < 1`, a positive tolerance and `max_levels < 8*sizeof(Int) - 2`.

If no level passes, every rank throws
`OpenHallControllerError(max_levels, :trial_limit, detail)`; an invalid dyadic
duration throws `OpenHallControllerError(level, :duration, err)`. As in the
serial controller, a trial that fails a projection gate, loses positive electron
pressure, empties a finite bath or leaves the grid range moves every rank to the
next level. Other exceptions reject the step, with the original error on the
originating rank and `ErrorException` elsewhere. The published state is
unchanged in all cases.

`report.field` sums the receipts of the `2^(L+1)` accepted fine RK4 calls,
with endpoint energies from the first and last, so all ledger identities hold
for the whole step. `report.field.controller` holds `level`,
`segments = 2^L` and the worst-segment `error`, `tolerance`,
`pressure_error` and `pressure_tolerance` (zero for isothermal electrons).
Each segment costs three field advances.

## Ion injection

Pass `sources` in species order, one `(low, high)` pair of
[`OpenHallReservoir`](OPEN_HALL_HYBRID.md) records per population (zero
density disables a face). Set `reservoir_seed` (nonnegative, fits in UInt64)
and the global limits `max_births`, `max_particles` and `max_draws`.
Injecting populations need positive charge and globally unique particle IDs.
IDs use 16-bit species namespaces, by default the species order from zero;
`namespaces` binds others.

Births are reserved from the exact integrated face flux before the field
advance. The report adds `born`, `ion_energy_injected` and the global
`reservoir_draws`; a newborn that leaves in the same step also counts in
`exits`. The state keeps the exact flux carry and next IDs.

### Reservoir sampling

Per face, the marker rate is
`r = density * flux_per_density * face_area / marker_weight`. A step reserves
`floor(carry + r*h)` births and keeps the exact fractional carry; the species
ID counter advances for every reserved birth. The first birth ID is one above
the largest initial index of the species.

Each birth draws from a fresh Xoshiro stream keyed by the run seed and its
global particle ID, so samples do not depend on which rank draws them (on the
same Julia version and platform). Policy tag:
`:represented_face_flux_xoshiro_by_particle_id_v1`. The sampler draws the
inward flux-weighted normal speed, an age uniform in `[0, h)`, transverse
position and two tangential normal variates. A newborn drifts ballistically
over its age without a field kick and wraps transversely. If it reaches
a specular face it reflects and can return to the absorbing injection
face before the age expires. Newborn reflections enter the same wall
receipt as existing particles. Births record the sampled momentum and
exits record the outgoing momentum.

Caps apply to the planned births and to old count plus births, and the global
draw total is checked before publication. The ranks agree on the source
parameters, seed, profiles and limits as well as the reservation before
sampling. A step with no births advances the clock and carry without drawing.
Face receipts hold signed charge, mass, momentum and kinetic energy.

### Profiled face flux

`source_flux_profiles` scales injection rates over time, in the same species
and `(low, high)` order as `sources`; `nothing` keeps a face constant.

```julia
source_flux_profiles = (
    ((times = (1, 2, 3, 4), multipliers = (1, 0, 1)), nothing),
)
```

`times` are nonnegative and strictly increasing; there is one nonnegative
multiplier per interval, piecewise constant on half-open intervals and zero
outside the window. Integer, rational and Float16/32/64 inputs keep their
exact values. The multiplier scales only the rate, not the velocity law or
marker weight. All-`nothing` reproduces the constant-source configuration.

On `[t₀, t₁]` a profiled face adds `r * (F(t₁) - F(t₀))` to its carry, with
`F` the integral of the multiplier. A birth with uniform draw `u` and
`E = F(t₁) - F(t₀)` is born at the earliest time whose dose since `t₀` reaches
`(1-u)E` and drifts for the remaining time. In the example, a step from 0 to 4
with `u = 1/2` gives birth time 2, the start of the zero-dose interval.

## Checkpoint and restart

`save_mpi_checkpoint(dir, sim)` and
`load_mpi_checkpoint!(sim, dir; repartition=false)` are collective. The
destination must match the shape, precision, geometry, electron closure,
projection and boundary controls, and ordered species charge and mass; its
time, fields and local counts may differ. `repartition=true` accepts a
different rank count or ranges: one reader decodes each saved shard and sends
only the field intersections and particles each new owner needs, appended in
shard order. Particle IDs and the reservoir phase are preserved. Save to a new
directory after restoring on a new layout.

The checkpoint holds B, evolved pressure, owned particles, the clock, the
exact last field, thermal and ion report, and the global ion inventory. Schema
numbers:

| Schema | Configuration |
| --- | --- |
| 1, 2 | CIC; absorb only, injection |
| 3, 4 | CIC with field-aligned conduction; absorb, injection |
| 5–8 | TSC versions of 1–4 |
| +8 (9–16) | affine face heat, with exact heat phase |
| 17–24 | profiled injection: `16 + s/2` for the even injection schema `s` in 2–16 |
| +24 (25–48) | relaxing Robin bath |
| +48 (49–96) | step-doubling controller (binds `max_levels` and the four tolerances) |
| +96 (97–192) | saturated field-aligned heat (binds `electron_mass` and `alpha`) |
| +192 (193–384) | finite-capacity Robin bath with exact heat history |
| +512 | volumetric temperature relaxation with global profile and exact cumulative work |
| +1024 | active specular ion wall with a bound face policy and exact latest wall receipt |
| +2048 | PCS version of the corresponding CIC layout |
| +4096 in addition to +1024 | partial ion absorption with bound fractions and contact limit |
| +16384 in addition to +1024 | prescribed ion sheath with bound potential, material law and signed work |

The destination's controls select its exact schema. Restore checks the face
carries and birth counts against the exact integrated flux, global ID
uniqueness, the controller level and gates, the affine heat quadrature,
and the opening and closing finite bath energies derived from face work.

When the latest step injected ions, save and restore both replay those
births using the ID streams. Ranks divide the trajectories and route the
survivors to their owners on the current layout. The saved data must match
the draw count, each face's birth receipt and each surviving newborn's ID,
position, velocity, weight and tag. Removing newborn escapes must leave
physically valid exit totals for older ions. This adds one sampling and
migration pass over the latest births, including on a repartitioned restart.

The first duration must match the clock. Later reservoir and heat times
must lie within the accumulated rounding bound for the clock. Each
grid tolerance must follow from the configured controls and a finite
grid magnitude. With a finite bath the worst pressure error may instead
come from the exact bath energy. Restore then checks the absolute gate
and requires a positive relative contribution when that control is active.
With a thermostat it also checks the profile, its interval bound,
and the latest and cumulative signed work. For reflecting ions the parser
checks the declared face law, contact and rounding bounds, and exact
inventory and work closure including the signed wall impulse and partial
absorption. A repartitioned destination
retains this global receipt and uses its new logical ranges for any
thermostat profile. Restore reads B and evolved pressure, rebuilds
the moments, Ohm E, J and isothermal pressure, then checks the ion inventory,
endpoint energies and magnetic constraints before publishing.

Use a shared filesystem with exclusive access to the directory. Rank files
and the manifest are checksummed, and the manifest is published only after
all rank files close, so an earlier failure keeps the previous checkpoint. A
failure while cleaning a superseded generation is reported after the new one
is published. Files use trusted Julia `Serialization`.

### Measuring growth and replay on one host

Run [the reservoir benchmark](../benchmark/pencil_reservoir_growth.jl) with
2, 4 or 8 MPI ranks. The optional batch size is a power of two at least as
large as the rank count. It defaults to 256.

```sh
gh workflow run benchmarks.yml --ref main -f ranks=4 \
    -f scripts='["pencil_reservoir_growth.jl"]'
```

Half the ranks start without ions. Stationary ions on the others deposit
unit density across all nodes. In a unit box with zero field and cold
electrons, a second species enters at unit normal speed with random
tangential velocity. The first step injects one marker. The next seven
alternate between 256 and 257 at the default size. Step four saves the
half-marker carry. The script checks the IDs, distinct per-ID seeds,
sampled ages and velocities, draw totals, mass and charge.

The same-layout restart must reproduce the accepted state and all four
remaining steps in row order, including signed zeros. A second run advances
the saved state on half the ranks and returns to the original layout.
The final fields, particles sorted by ID, clocks and receipts must agree
numerically exactly for this free flight. Separate runs exhaust the draw
budget on one rank and after the global sum. Both must leave the accepted
state unchanged.

Each step reports the slowest rank in milliseconds, maximum allocation in
decimal kB and the stored particle bytes per rank. The first two steps
include warm-up. For saves, restores and rejections the times are medians
of three warmed trials and allocation is the smallest rank maximum.
Migration and forwarding count logical particle bytes once per remote
row, excluding fields, serialization and MPI overhead. Checkpoint size
includes the manifest and all shards. Peak RSS includes compilation and
benchmark checks. Check the job's script exit status and the final
`verified_births` line. These measurements cover CPU ranks on one host.

All three runs verified 1,796 births, both draw-budget rejections and
the continuation through eight steps. The table gives the last step
on the original layout and the cost of the final reload from half as
many ranks. Only the reload is a median.

| Rank counts | Last step (ms) | Largest allocation (MB) | Particle bytes forwarded on reload | Reload (ms) | Largest process peak (GB) |
| --- | ---: | ---: | ---: | ---: | ---: |
| [2 → 1 → 2](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/51899260482/job/160458627408) | 4.28 | 4.18 | 53,220 | 5.47 | 1.40 |
| [4 → 2 → 4](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/51897972360/job/160454505171) | 7.25 | 3.08 | 81,000 | 7.06 | 1.44 |
| [8 → 4 → 8](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/51899263404/job/160458636602) | 16.90 | 3.07 | 95,820 | 13.14 | 1.59 |

The four-rank run used `e6035f2c` and the others used `ff47d5f0`.
The background grid grows with rank count. A fixed-size scaling
comparison would require a common grid.

## Waves and the start of a shock

Two tests cover different parts of the calculation. Both ran on one
host with eight periodic rows. The first holds the ion moments fixed.
The second advances all ions, including new arrivals.

### Field evolution with prescribed flow

[`pencil_hall_waves.jl`](../benchmark/pencil_hall_waves.jl) evolves a
transverse mode of amplitude 10⁻⁶ with unit density, unit upstream
field along y and flow at 0.75 along x. The left magnetic penalty has
speed 0.75. An independent dense matrix exponential gives the linear
solution on the same mesh. Its initial coefficients and boundary traces
come from the constrained basis, without using the numerical field.
The comparison includes all three components of the first Fourier mode
in the SBP norm at time 0.5.

At `c4dfaf8c` the [two](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/51909478984/job/160491210938),
[four](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/51909241326/job/160490451121)
and [eight](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/51909483085/job/160491221096)
rank runs all passed. The relative errors below round to the same values
on every layout. Both orders had to lie between 3.6 and 4.4.

| x nodes | dt = dx/8 | dt = dx/16 | dt = dx/32 | Time orders |
| --- | ---: | ---: | ---: | ---: |
| 17 | 2.723 × 10⁻⁵ | 1.702 × 10⁻⁶ | 1.064 × 10⁻⁷ | 3.9999, 3.9998 |
| 33 | 6.690 × 10⁻⁵ | 4.182 × 10⁻⁶ | 2.614 × 10⁻⁷ | 3.9997, 3.9997 |

Omitting Hall induction, reversing its sign or removing the penalty
gave relative errors of at least 0.6609 against a limit of 0.001.
This tests the time integrator and boundary law at fixed spatial resolution.

### Live ions and repartition

[`pencil_shock_front.jl`](../benchmark/pencil_shock_front.jl) starts
4,096 warm ions on 16 × 8 cells with the inflow of case 41. It compares
each step with a one-rank run on the same host and reloads that run
after step eight on the larger communicator. It checks every field
node, marker, ID, source phase, wall impulse and exchange. The integral
of density uses the endpoint half weights. Momentum and kinetic energy
include both the Boris kick and boundary exchanges.

At `f6a5d540` all direct runs produced 256 births and 258 reflections
over 16 steps. The two tolerances selected levels 0 and 2 throughout.
At the wall the mean density reached 1.9666 and the mean By reached
1.5294. The largest discrepancy across direct and restarted runs,
scaled by max(1, absolute reference value), was 3.67 × 10⁻¹⁵ or less
against a limit of 10⁻¹⁰.

The table gives milliseconds per step, taking the median of steps
10–16 on the slowest rank. Compare timings within each row. The last
column counts changes of owner by surviving ions over all 16 steps.

| Ranks and field tolerance | One rank | Direct | After restart | Moves |
| --- | ---: | ---: | ---: | ---: |
| [2, 10⁻⁵](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/51906293804/job/160481079860) | 6.21 | 6.48 | 6.24 | 164 |
| [2, 10⁻⁹](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/51906293804/job/160481080202) | 19.83 | 27.57 | 26.34 | 164 |
| [4, 10⁻⁵](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/51906297829/job/160481082293) | 7.83 | 11.58 | 9.72 | 318 |
| [4, 10⁻⁹](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/51906297829/job/160481082308) | 24.38 | 114.66 | 116.40 | 318 |
| [8, 10⁻⁵](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/51906302575/job/160481092547) | 14.50 | 118.22 | 82.81 | 603 |
| [8, 10⁻⁹](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/51906302575/job/160481092293) | 42.48 | 458.68 | 377.95 | 603 |

The [four-rank rerun](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/51907727829)
at `d756e45b` passed both tolerances with endpoint state validation.
The small grid was slower on multiple ranks. The inflow travels only
one cell in this test. Mature shock accuracy, production scaling and
multi-node and device continuation remain open.

## Scope

Self-consistent sheath coupling, material wall dynamics and GPU execution remain open.
