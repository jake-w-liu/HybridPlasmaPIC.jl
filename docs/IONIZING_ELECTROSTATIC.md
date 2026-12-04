# Neutral reactions in periodic electrostatic PIC

`IonizingElectrostaticPIC` composes the existing electron-impact MCC reaction
with the real serial CIC Poisson and particle advance. The two ordered
populations must use ordinary CPU `Vector` storage and Float32 or Float64.
The electron and ion charges are exactly opposite and initially neutral in
total. Masses and charges remain fixed. Particle weights are positive and count
particles in the same normalized units as the neutral inventory. Assign
positive, globally distinct initial ids across both populations before
construction. Every ionized pair gets two consecutive ids from one monotone
namespace, with the electron first. Keep the bound populations and their
arrays under the solver's ownership throughout the run.

```julia
using HybridPlasmaPIC, Random

g = FourierGrid((8,), (1.0,))
e = ParticleSet{1,Float64}(2; q = -1, m = 1)
i = ParticleSet{1,Float64}(2; q = 1, m = 4)
e.x[1] .= i.x[1] .= [0.125, 0.625]
e.v[1] .= 1.0
e.weight .= i.weight .= 1.0
e.id .= UInt64[1, 2]
i.id .= UInt64[3, 4]
species = [e, i]
st = IonizingElectrostaticPIC(g, species;
    neutral_inventory = 4.0, cross_section = 10.0, E_iz = 0.125, rng = Xoshiro(42),
    neutral_velocity = (0.2, 0.0, 0.0))
init!(st, species)
step!(st, species, 0.01)
d = electrostatic_diagnostics(st, species)
```

## Source, charge and carried velocity

Start each batch with homogeneous neutral density equal to the actual
remaining neutral weight divided by the periodic box volume `prod(L)`. Multiply
by the constant cross section to form the represented rate coefficient
`nσ_iz`. A cold reservoir has a prescribed, finite three-component bulk
velocity `U`, which defaults to zero. In the neutral frame put `w = v-U` and
`K* = m_e*|w|²/2`. Ionization requires the strict threshold `K* > E_iz` and
samples with probability `1-exp(-nσ_iz*|w|*dt)`. The massive-target
approximation treats the lost relative energy as binding and leaves the
primary's relative direction fixed. Its lab-frame candidate is
`U + w*sqrt((K*-E_iz)/K*)`. Moving mode uses the original represented lab
and neutral velocities through the threshold and optical-depth expressions
and rounds the complete translated cooling once.

The canonical MCC batch creates the co-located, equal-weight secondary
electron and ion, both initially at `U`. The neutral inventory debit is the
exact sum of those birth weights. If the sampled batch
cannot fit, it rejects without consuming neutral inventory or RNG state.
Shorten the interval or use a resolved macroparticle representation. The
stepper does not split macro weights or silently reduce the requested batch.
Zero stock, zero cross section or an empty electron population skips rate
conversion, the sampler and its draws.

### Finite-mass impact recoil

For a single cold target, set
`impact_recoil=(neutral_mass=5.0, electron_fraction=0.4)` for the example
electron and ion masses 1 and 4. The target can have a fixed nonzero
`neutral_velocity`. Its represented mass must equal `m_e + m_i` exactly,
and the represented energy fraction must lie strictly between zero and one.
The same finite-mass event works with prescribed velocity streams.
Elastic scattering, recombination and product reuse remain separate
source policies.

At the opening of the source batch, write `w = v-U` for the carried
incident electron velocity relative to the target. The incoming reduced
mass is `μ = m_e*m_n/(m_e+m_n)`. A primary is eligible if the exact
original represented operands give `μ*|w|²/2 > E_iz`. The event probability
uses the opening density, cross section, relative speed and accepted
interval. A tabulated cross section interpolates at the same exact
incoming center-of-mass energy used by the threshold. Each accepted event consumes the original
macro weight and creates a colocated equal-weight pair.

For the outgoing system, the first Jacobi mode is the primary minus
secondary velocity. Its reduced mass is `m_e/2`. The second is the
electron pair's mean velocity minus the ion velocity, with reduced mass
`2*m_e*m_i/(2*m_e+m_i)`. The first receives `electron_fraction` of
`μ*|w|²/2 - E_iz` and the second receives the rest. Two independent triples
of Gaussian draws set the directions after normalization. The ideal
assembly at the incoming center-of-mass velocity conserves momentum and
uses exactly the binding energy. This is a prescribed energy partition,
with no calibrated differential ionization spectrum.

The source rounds the two relative modes and then rounds each complete
lab-frame velocity from the represented modes and exact center of mass.
Nonfinite outcomes or a mode lost in the represented lab velocities
reject the candidate. `impact_recoil.last` and `.total` in the diagnostics
report the complete kinetic energy and momentum before and after the
reaction, the neutral debit, binding, both relative-mode energy rounding
terms and lab-frame energy and momentum rounding. The represented
kinetic change plus binding equals the sum of the three signed energy
rounding terms. Newborn field back-priming work is relative to the actual
post-scattering physical birth velocities and has its own receipt. The
primary-only `kinetic_loss` and `recoil` fields still refer to the primary's
measured change. The finite-mass event allocates momentum to the three
outgoing particles, with no compensating work attributed to a prescribed
background bath.

For masses 1, 4 and 5 with collinear incoming electron and target speeds
3 and 1 and binding energy 1, the available Jacobi energy is `2/3`.
The ideal outgoing kinetic energy is 6 and momentum is 8 along the flight
axis. A partition of `1/2` gives each mode energy `1/3` before storage.
Hosted qualification should also cover the strict threshold, exhausted
stock, both precisions and moving-target restart.

#### Impact recoil with velocity streams

Combine `impact_recoil` with `neutral_streams` in place of
`neutral_velocity`. All streams use the same neutral mass and prescribed
Jacobi partition. Each retains its own fixed velocity and depleting weight.

At the opening of each post-drift batch, stream `j` has density
`n_j = N_j/V`, relative speed `g_j = |v-U_j|` and incoming
center-of-mass energy `E_j = μ g_j²/2`. Streams at or below the binding
threshold contribute zero. Otherwise the hazard is
`λ_j = n_j σ(E_j) g_j`, using the constant cross section or the table
at that stream's exact `E_j`. The batch uses its existing scaled,
represented relative speed. The Bernoulli probability is
`1-exp(-dt Σ_j λ_j)`. On success, a categorical draw is used only
when more than one hazard is positive, in the declared stream order.
After all primaries have been sampled in slot order, the two Gaussian
direction triples are drawn for each accepted event in birth order.

The selected stream's original velocity enters the incoming total
momentum, binding calculation and both outgoing Jacobi modes. The
source debits the incident macro weight from that stream alone.
Densities remain fixed during the batch. Overdraw of any stream rejects
the complete candidate, including the field and the trial Xoshiro.
Both `neutral_stream_stock` and `impact_recoil` diagnostics are available.
Their stock energy and momentum use the selected stream velocities. The
legacy stream diagnostic `bath_work` is the primary's frame conversion
`Σ U_j⋅Δp_primary` from target-relative to lab energy loss. The finite-mass
reaction transfers momentum to its three outgoing particles.

For electron, ion and neutral masses 1, 4 and 5, binding energy 1 and an
incident speed 3, collinear targets at speeds 1 and 2 have exact incoming
energies `5//3` and `5//12`. Only the first stream qualifies. With both
streams above threshold, their conditional probabilities must use each
stream's own speed, opening stock and table value.

### Finite neutral velocity distribution

For spatially mixed targets with velocity dispersion, supply a finite tuple
of distinct velocity streams in place of `neutral_velocity`.

```julia
st = IonizingElectrostaticPIC(g, species;
    neutral_inventory = 4.0, cross_section = 10.0, E_iz = 0.125, rng = Xoshiro(42),
    neutral_streams = (
        (fraction = 0.75, velocity = (-0.2, 0.0, 0.0)),
        (fraction = 0.25, velocity = (0.6, 0.0, 0.0)),
    ))
```

Positive fractions are converted to the grid precision and normalized exactly
to partition `neutral_inventory`. Each stream keeps its own stock. For a primary
with carried velocity `v`, let `N_j` be the stock of stream `j` at batch start
and `V` the box volume. Its contribution to the ionization hazard is
`lambda_j = (sigma/V)*N_j*|v-U_j|` when `m_e*|v-U_j|²/2 > E_iz`. Exhausted
stocks and ineligible relative velocities contribute zero. The implementation
compares the threshold on the original represented inputs. It rounds each
relative speed as a precision-scaled root and sums the resulting weighted
hazards before materializing the optical depth. The same hazard values feed
the total event probability `1-exp(-dt*sum(lambda_j))` and the conditional
target weights `lambda_j/sum(lambda_j)`.

A positive represented probability takes one Bernoulli draw. An accepted event
with multiple eligible targets takes a categorical draw. A sole eligible target
needs no extra draw. Both newborns inherit the selected `U_j` and the primary
cools in that same frame. Each birth debits its actual macro weight from the
selected stock. A batch overdraw rejects the entire step and leaves source,
fields, particles and live RNG unchanged. The explicit velocity quadrature can
represent anisotropic velocity spread. It retains the supplied stream velocities
throughout the run and includes only those discrete targets in its rate.

Each step first privately advances the existing electrostatic particle and field
candidate. Positions and charge are at its new integer endpoint. The reaction
samples the carried half-time primary velocities at those new positions.
This field-then-reaction split is first order. It does not reconstruct a
synchronous primary velocity by altering an existing half-phase history.

The newborn pair changes the exact charge source by zero at its common
position. The code nevertheless redeposits all actual new rows and solves
Poisson again after a successful birth batch, so stored E and charge reflect
represented deposition, including rounding. It then gathers that field on the
newborns and back-primes their physical bulk birth velocity by
`-dt*q*E/(2*m)` to join the existing carried half level. Their positions stay
at the actual birth coordinates. The next normal kick uses that half interval
and half of the next actual duration. There is no electromagnetic current
snapshot in this solver, and this phase rule does not implement an EM charge
continuity contract.

### Evolving Maxwellian ionization reservoir

Give a finite nonnegative `neutral_thermal_energy` to replace the single
cold target with a finite, spatially mixed Maxwellian bath. The bath
starts with weight `W0 = neutral_inventory > 0`, bulk velocity
`U0 = neutral_velocity` and total internal kinetic energy `Θ0`.

```julia
st = IonizingElectrostaticPIC(g, species;
    neutral_inventory = 4.0, cross_section = 10.0, E_iz = 0.125, rng = Xoshiro(42),
    neutral_velocity = (0.2, 0.0, 0.0), neutral_thermal_energy = 0.3)
```

A neutral carries mass `m_n = m_e + m_i`. The bath keeps exact rational
moments `M = m_n*W`, momentum `P` and lab kinetic energy `K`, starting from
`M0 = m_n*W0`, `P0 = M0*U0` and `K0 = Θ0 + M0*|U0|²/2`. Each birth pair of
weight `w` removes the represented sampled target `u`, so
`M -= m_n*w`, `P -= m_n*w*u` and `K -= m_n*w*|u|²/2`. The thermal energy is
`Θ = K - |P|²/(2M)`. Removing mass `δ` from a bath of mass `M` at bulk
velocity `U` changes it by `-δ*M/(2*(M-δ))*|u-U|²`. `Θ` therefore never
increases. A step whose final moments give `Θ < 0`, or that empties the bath
with nonzero momentum or energy, is rejected as a whole. Such a final check
covers every intermediate state in any order.

At the post-drift source opening the bath fixes `U_b = P/M` and the
per-component thermal speed `v_t = sqrt(2Θ/(3M))`, each rounded once from
exact values. Nonzero values must remain nonzero and finite. Every
electron in slot order then draws a target `u_c = U_b,c + v_t*randn()` for
`c = 1:3`, whether or not it is eligible. With `g = |v-u|` and
`K* = m_e*g²/2`, a primary is eligible when `K* > E_iz`. Its hazard is
`(N/V)*σ(K*)*g`, with the scalar or tabulated area, and a positive
probability `1-exp(-hazard*dt)` takes one Bernoulli draw. The primary cools
in the frame of its own target, and both newborns start at `u`. When
`Θ = 0` the target is `U_b` and no normal draws are taken. This gives the
same draws, births, receipts and work as a single stream at `U0`.

Each primary samples its target independently. The estimator is therefore
`E[1-exp(-λ dt)]` and not `1-exp(-E[λ] dt)`, which is first order in the
optical depth per step. The bath moments are frozen for the batch. The
primary recoil still goes to the massive target frame and is reported as
bath work, not added to the bath. Near exhaustion a few remaining macro
weights can force `Θ' < 0`, and a warm bath can never be emptied
completely. Such a step is rejected and is not clamped, so shorten the
interval or refine the macroparticles.

### Energy-dependent ionization cross section

Supply a table instead of a scalar area to use a piecewise linear cross
section in the normalized relative kinetic energy of each neutral target.

```julia
cross_section = (
    energy = (0.125, 0.25, 1.0, 4.0),
    cross_section = (0.0, 0.1, 0.5, 0.25),
    above_table = :hold,
)
st = IonizingElectrostaticPIC(g, species;
    neutral_inventory = 4.0, cross_section, E_iz = 0.125, rng = Xoshiro(42))
```

The two sequences may be tuples or vectors. At construction the solver
stores them as immutable tuples in grid precision. Supply at least two
finite nonnegative energies with strictly increasing represented values
and one finite nonnegative area for each energy. Values that would round
a nonzero knot to zero are rejected. The table gives zero below its first
knot and its recorded area at each knot. Above its last knot, `:hold`
extends the last area and `:zero` gives zero cross section.

For each target, the independent strict binding threshold `K* > E_iz`
still determines eligibility. The rate uses
`lambda_j = (N_j/V)*sigma(K*)*|v-U_j|`, with the relative energy and
interpolation evaluated on the exact represented inputs. The density
and interpolated area multiply the precision-scaled relative-speed root
before the combined optical depth is rounded. A zero-area target makes
no contribution to either the Bernoulli probability or the conditional
target draw. A single cold or moving target only needs the Bernoulli
draw, and its newborns take its stored velocity. Finite streams still
consume their own stock and record their selected targets and work. This
table can be combined with either elastic reservoir described below.

### Elastic electron scattering

Supply a separate cold elastic neutral channel through `elastic_neutral`.
`nσ` is the positive prescribed neutral density times elastic cross section
and `mass` is the positive finite target mass. `velocity` is the target drift.
Use a Xoshiro with a different starting state from the ionization stream.

```julia
st = IonizingElectrostaticPIC(g, species;
    neutral_inventory = 4.0, cross_section = 10.0, E_iz = 0.125, rng = Xoshiro(42),
    elastic_neutral = (nσ = 0.5, mass = 4.0, velocity = (0.2, 0.0, 0.0),
                       rng = Xoshiro(18)))
```

The canonical neutral MCC operator samples at rate `nσ*|v-U|` for the fixed
target velocity `U` and scatters isotropically in the finite-mass center-of-mass
frame. Each step runs elastic scattering on the post-drift carried electrons
first. Ionization evaluates those scattered velocities and retains its own
stock, draw sequence and birth phase. Elastic scattering changes velocity only,
so the electrostatic charge source still comes from the post-drift positions.
The ordered source split permits an elastic encounter and ionization in the
same interval. Elastic scattering continues if the ionizing stock is exhausted.
Both trial streams roll back if a later ionization batch or field refresh fails.

### Recoiling elastic reservoir

For a finite elastic bath, replace the prescribed `nσ` with the bath's
`inventory`, `cross_section` and initial total `thermal_energy`.
The target mass, initial bulk velocity and separate Xoshiro remain explicit.

```julia
elastic = (inventory = 128.0, cross_section = 0.25, mass = 4.0,
           velocity = (0.2, 0.0, 0.0), thermal_energy = 4.0, rng = Xoshiro(18))
st = IonizingElectrostaticPIC(g, species;
    neutral_inventory = 4.0, cross_section = 10.0, E_iz = 0.125,
    rng = Xoshiro(42), elastic_neutral = elastic)
```

The inventory `W` and target mass `m_n` give a fixed total mass
`M = m_n W`. The density and cross section give `nσ = W σ / volume`.
The bath carries total kinetic energy `K` and momentum `P`, with internal
energy `U = K - |P|²/(2M)`. Each elastic batch samples a Maxwellian with
incoming bulk velocity `P/M` and component thermal speed
`sqrt(2U/(3M))`. The distribution stays fixed through that batch.
After scattering, the exact represented particle changes enter the bath
with opposite sign. Its internal energy includes the complete change in
bulk kinetic energy, including the quadratic recoil term.

The solver rejects a batch whose resulting bath internal energy is negative
or whose next bulk velocity or thermal speed exceeds the supported precision.
Bath momentum, energy, both trial random streams and physical PIC state
publish together after the later ionization and field work succeed. Elastic
collisions keep their bath inventory. Ionization depletes its separate stock.
This is a homogeneous moment closure with frozen parameters during each
batch. Detailed balance and strong statistical accuracy with large marker
weights require separate validation.

### Cell-local electron–ion recombination

Set `recombination` to enable a radiative neutral-production channel. The
following example uses an independent Xoshiro and common particle weight.

```julia
st = IonizingElectrostaticPIC(g, species;
    neutral_inventory = 4.0, cross_section = 10.0, E_iz = 0.125, rng = Xoshiro(42),
    recombination = (rate = 0.3, weight = 1.0, rng = Xoshiro(27)))
```

`rate` is a positive rate coefficient in volume per physical particle per
time. Assign the same positive `weight` to every charged marker. Newborns
inherit that weight. After the normal drift and optional elastic scattering,
the channel bins the ions by their periodic CIC cells and visits the electrons
in their stored order. With `N_i` unpaired ions in the electron's cell, its
represented probability is `-expm1(-dt * rate * weight * N_i / cell_volume)`.
An accepted draw selects one of those ions uniformly. The two markers leave
the charged populations together before ionization visits the survivors.
This cell-local first-order reaction treats each entire marker as one packet
of charge. Each ion participates at most once per step. Empty cells consume no
draws. IDs stay reserved after removal.

For variable marker weights, set
`recombination = (rate = 0.3, policy = :unequal_weight, rng = Xoshiro(27))`.
For an electron of weight `w_e` and an available ion of weight `w_i` in
the same cell, the pair hazard is `rate * max(w_e, w_i) / cell_volume`.
The electron's acceptance probability uses the sum of these hazards, and an
accepted event selects one ion in proportion to its pair hazard using a
64-bit uniform quantile. Each sign loses exactly `W = min(w_e, w_i)`, so
the first-order expected physical consumption is proportional to
`rate * w_e * w_i / cell_volume`. As in the common-weight mode, the solver
uses a finite-step matching in stored electron order. A participating
marker can react again in subsequent steps if it retains positive weight.
A zero residual retires the ID. A positive residual keeps the original ID,
position and carried velocity. If either exact residual cannot be stored in
the grid's floating-point precision, the full staged step is rejected.

Using the incoming carried velocities, a pair consuming weight `W` puts
`W*(m_e*v_e + m_i*v_i)` into the neutral product stock. Its kinetic energy is
the matching center-of-mass kinetic energy for mass `W*(m_e+m_i)`. The
relative kinetic energy and `W*E_iz` go to radiation. This nonrelativistic
moment closure assigns zero net radiative momentum and omits directional
photon recoil. Diagnostics retain the decrease in charged kinetic energy,
neutral momentum and energy, atomic binding release and emitted radiation.
The exact product-stock mass, bulk momentum and kinetic energy give a
nonnegative thermal energy when combining products with different motions.
The produced neutrals accumulate in a separate product stock. The prescribed
ionization targets and the optional elastic bath retain their own populations
and parameters.

The paired debit has exactly zero net charge. The two positions can differ
within the same cell, so the solver redeposits charge and refreshes the
electric field after applying the debit. `recombination.last.field_work` measures the signed
represented electric-energy change from that refresh, separately from emitted
radiation, binding energy, elastic work and the later birth-phase work.
`recombination.total` accumulates the removal receipts and
`recombination.products` reports the neutral stock. An invalid later birth
batch rolls back the complete charged step, removals and all source streams.

### Ballistic neutral products

To retain periodic neutral-product trajectories, opt in with

```julia
recombination = (
    rate = 0.3, policy = :unequal_weight, rng = Xoshiro(27),
    neutral_transport = :ballistic,
)
```

At a successful recombination, use the two charged positions after their drift
and before their weights change. The newborn starts at their mass-weighted
center in the image of their common collision cell. Its Cartesian velocity
is `(m_e*v_e + m_i*v_i)/(m_e+m_i)` using the same incoming carried velocities
as the neutral stock receipt. The newborn weight is the accepted debit `W`.
The exact kinetic energy and momentum thus recover the recorded neutral
moments without an additional rounding term.

The newborn appears at the end of the accepted interval. Older products
move freely on the periodic box and wrap at the domain faces. The phase
uses the exact sum of accepted represented intervals, while the public
time uses the solver's rounded clock. Positions are evaluated from the
birth phase and current age. The solver groups consecutive equal
timesteps and retains one origin row per product. Zero steps and rejected
steps leave both the clock and product phase intact.

`electrostatic_diagnostics(st, species).recombination.products.transport`
returns the exact elapsed time and detached particle rows with source IDs,
birth step and elapsed time, weight, wrapped position and velocity. This
transport follows the product stock. The elastic bath keeps its own population.

### Reuse ballistic products for ionization

Set `reuse_products=true` on the ionizing model with the ballistic
recombination configuration above and `neutral_inventory=0`. The neutral
target distribution uses the available exact product weights and
center-of-mass velocities, mixed uniformly over the periodic volume.
The ballistic trajectories remain available for diagnostics. Both
constant and tabulated cross sections use the existing relative-energy
threshold and weighted hazard. A product becomes eligible on the next
accepted step and can supply several charged pairs until its weight is
exhausted. An overdraw rejects the attempted step, including its RNG states.

The selected product supplies the exact mass, momentum and kinetic energy
of the birth stock. The two charged markers use the represented target
velocity and the usual carried-phase priming. The signed birth-phase
receipt includes their materialization. The prescribed target frame
receives primary recoil and its paired work. The remaining weight in
`recombination.products` and in each transport row reflects successful
debits, while `recombination.total` records cumulative production.
`neutral_product_reuse` reports cumulative ionization weight and the
latest and cumulative frame work.

Use `reuse_products=:cell_local` with the same product-only stock and
ballistic recombination configuration to resolve neutral density on the
periodic mesh. The local source opens after the charged drift, elastic
scatter and recombination. Its primaries are the surviving staged electrons.
Older products propagate to that same exact elapsed time and enter the
canonical periodic cell of their represented position. Their center-of-mass
trajectory uses the exact stored parent positions, masses and velocities.
The cell containing a primary also contains each product eligible to
supply its birth pair. Product weight divided by the exact box volume per
cell determines its density. A cell without an available donor contributes
zero hazard and consumes no ionization draw for that primary.

The local mode freezes those cells, weights and relative velocities for
the ionization batch and applies the existing constant- or tabulated-area
hazard over the full source duration. Charged particles and ballistic
products may cross cells and periodic seams before the sample. This
first-order split samples the post-drift density at one time. Same-step
recombination products enter stock after ionization, and every accepted
pair debits its selected donor's exact weight. Local mode reports
`policy=:cell_local` in `neutral_product_reuse`.

### Integrate ballistic donor residence

Set `reuse_products=:ballistic_residence` and a positive integer
`residence_budget` with the same product-only, ballistic recombination
configuration. Donor trajectories cover the exact elapsed interval from
the opening clock to the closing clock, which adds the represented step
duration.
The split holds each surviving primary's post-drift position and
pre-cooling velocity fixed in the ionization operator. This integrates the
time-dependent donor density seen by that source sample. The charged
push, primary cooling and birth publication retain the existing split
phase. A jointly continuous charged-path and reaction integrator would
need to evolve the charged trajectories and births inside the interval.

The source uses exact periodic cell widths `Q(L[d])/n[d]`. Donors on a face
enter the side they move into, and a stationary donor uses the upper
half-open cell. Exact face times retain signed winding and join simultaneous
crossings without zero-length intervals. A donor contributes its opening
weight divided by the physical cell volume for the duration of its
residence. The segment budget bounds all occupied donor intervals visited
by a batch, including intervals in cells without a surviving primary.

An exponential clock sets the first reaction threshold in each primary's
cumulative total hazard. The source sweeps intervals in chronological
order and samples a donor from the instantaneous hazards in the interval
that crosses the threshold. A primary with zero exposure consumes no
ionization draw. For example, disjoint first and second donor exposures
`A₁` and `A₂` give reaction probabilities `1−exp(−A₁)` and
`exp(−A₁)(1−exp(−A₂))`, respectively. Equal integrated exposure therefore
does not erase arrival order. The existing cross-section law and
represented square-root rate determine the speed weighting.

The batch freezes the opening donor weights. Accepted pairs debit their
chosen donors exactly, and an overdraw rolls back the attempted step
and its random draws. Older products can enter or leave cells during
the interval. Products formed in the same attempted step remain
unavailable until the next accepted step. Diagnostics report
`policy=:ballistic_residence` and the configured segment budget.

## Work, momentum and transaction

`last_ionization` and `total_ionization` preserve the event count and exact
represented sums. `binding` is neutral debit times `E_iz`. `kinetic_loss`
measures how much represented primary kinetic energy is lost in the neutral
frame, before newborn priming. Its difference from `binding` is the
represented cooling error. `recoil` is the momentum lost by the primaries
and received by the bath that maintains the fixed neutral drift.

In moving mode `neutral_motion` reports the remaining neutral mass,
lab-frame momentum and kinetic energy, and the corresponding last and
cumulative debits. A neutral carries the summed product mass `m_e+m_i`, so
the stock debit equals the physical newborn momentum and bulk kinetic
energy at `U`. The signed `bath_work = U⋅recoil` is distinct from that debit.
The represented primary lab-frame loss is `kinetic_loss + bath_work`, by the
Galilean kinetic-energy identity. It can be negative in a moving bath.
The finite-mass option allocates recoil to the event's three outgoing
particles. The remaining neutral stock stays at its prescribed drift.

In Maxwellian bath mode `neutral_bath` reports the configuration and the
remaining weight, mass, momentum, lab energy, bulk velocity, thermal speed,
thermal energy and per-particle temperature energy `2Θ/(3W)`. An exhausted
bath reports `nothing` for the velocity, speed and temperature. Its `last`
and `total` entries report the exact mass, energy and momentum debit, the
signed bath work `Σ u⋅recoil_event` at each sampled target, and
`primary_lab_loss = kinetic_loss + bath_work`.

In velocity-quadrature mode the `neutral_stream_stock` diagnostic reports each
remaining weight, the remaining mass, momentum and lab-frame energy, and the
energy about the stock's mean velocity. It also reports the last and cumulative
stock debits and bath work. The bath term sums `U_j⋅recoil_event` at the chosen
target velocity for each event. This keeps the transferred newborn kinetic
energy and the lab-frame primary loss distinct even as selective depletion
changes the velocity distribution.

`neutral_elastic.last` and `neutral_elastic.total` report the signed kinetic
energy and momentum received by the elastic bath from the represented electron
velocities before and after each scattering event. For the prescribed bath, `drift_work` is
`U⋅bath_momentum` and
`bath_frame_energy` is `bath_energy - drift_work`. The bath exchange is
accounted separately from binding, ionization recoil, newborn phase energy,
field energy and the electrostatic advance. The recoiling policy also reports
the bath state and the separate changes in bulk and thermal energy, which
sum to `bath_energy`.

`birth_phase_energy` and `birth_phase_momentum` report the signed difference
between the stored half-step newborns and their physical lab-frame birth state.
`field_rounding` is the represented Poisson energy change from redepositing
those neutral pairs. Physical cooling, phase offsets and field representation
have distinct meanings. Ordinary electrostatic stepping retains its existing
energy error. The wrapper does not subtract that error from reaction work.

Particles, field, source time, id high-water mark, per-step and cumulative
receipts, and the advanced Xoshiro state all stage privately. The wrapper
reserves both destination mappings before publication. Expected arithmetic,
birth, id or depletion errors preserve the old live simulation and stream.
The same owner must drive all steps. A direct bare-inner step bypasses the
source and can retain the same inner phase metadata. Use isolated grids and
populations for concurrent simulations. Direct mutation or concurrent changes
to owned state are outside the API contract.

## Restart

`save_checkpoint` and `archive_run` store the distinct `:ionizing_espic`
schema 1, `:cold_post_drift_backprime` policy for stationary neutrals, canonical live electrostatic
phase, initial and consumed neutral inventory, birth pairs and both id counters,
completed clock, last and cumulative exchanges, and complete same-runtime
Xoshiro state. The archive uses the regular checksum container. Construct a
fresh wrapper with matching grid, particle charges and masses, and fixed source
settings, then load with `load_checkpoint!` or `load_archive!`. Destination
particle counts may differ. Restoration writes the carried fields and phase
verbatim and resumes the saved stream. Before publication it verifies the
last newborn velocities by replaying their cold half-step on private vectors
with the saved electric field and interval. Moving neutrals use schema 2,
`:moving_cold_post_drift_backprime`, with the fixed drift in the payload.
The saved last newborns are back-primed from that velocity and their signed
phase receipts are checked against the same physical stock debit. Each
checkpoint requires a matching source policy and configuration.

The finite velocity quadrature uses schema 3,
`:neutral_quadrature_post_drift_backprime`. It adds the normalized stream
configuration, the selected stream of every birth pair, and the signed last
and cumulative bath work. Restore uses the saved pair ordering and actual
weights to rebuild each stream debit and verify its stock bounds. It replays
the last birth batch from the selected velocities to validate the carried
half-phase and phase receipt before publishing.

Tabulated stationary, moving and finite-stream sources use schemas 6, 7
and 8, with policies `:tabulated_cold_post_drift_backprime`,
`:tabulated_moving_cold_post_drift_backprime` and
`:tabulated_neutral_quadrature_post_drift_backprime`, respectively. The
source configuration contains the represented energy and area tuples and
the above-table rule. Construct the destination with the same represented
table, binding energy and targets.

The elastic composition uses schema 4,
`:cold_elastic_then_ionization_post_drift`. It contains the applicable
ionization state, the fixed elastic reservoir configuration, its advanced
Xoshiro stream and its signed last and cumulative exchange. Restore
requires the same elastic policy and reservoir and validates both streams as
independent storage. Use fresh destination seed values when desired. The
advanced streams both come from the checkpoint.

The recoiling bath uses schema 5,
`:recoiling_elastic_then_ionization_post_drift`. The initial finite bath
configuration and exact cumulative exchange reconstruct its live momentum
and energy. The decoder also validates the preceding bath reconstructed
from the last receipt. Its next Maxwellian uses the same represented state
and the restored Xoshiro stream.

Recombination uses schema 9,
`:cell_recombination_before_ionization_post_drift`. It wraps the applicable
ionization and elastic records and stores the rate, common weight, independent
Xoshiro, removed global ID pairs and their incoming carried velocities, and
last and cumulative receipts. Restore checks that the live and removed IDs
together account for the entire birth namespace, replays the neutral and
radiative receipts, and checks the final field-work phase. The most recent
births remain in the canonical phase and are back-primed for validation in
the same manner as in schemas 1–8.

The unequal-weight policy uses schema 10,
`:cell_partial_recombination_before_ionization_post_drift`. Raw and archive
restore replay the initial IDs and weights, ordered birth steps and original
weights, and per-reaction IDs and weight debits. The replay checks that each
pair was available before the step's births and that the ordered surviving
IDs and weights match the saved state. Original birth weights also recover
each target stream's cumulative debit after a newborn has reacted.

Ballistic products use schema 11,
`:cell_partial_recombination_with_ballistic_products`. It saves the two
incoming positions and the exact birth time for each event, and the
coalesced represented timestep runs. Raw and archive restore require a
target with the same ballistic policy. The loader checks the accepted step
count, replayed public clock and exact elapsed time before checking that
each product belongs to its reaction step, source IDs and common cell.
The existing charged history, moments and RNG checks also apply.

Product reuse uses schema 12, `:ballistic_neutral_product_reuse`.
Each charged birth records its target ordinal and the represented primary
velocities before and after cooling. Restore replays the finite stock from
recombination production and these debits. It checks target availability,
the cooling and recoil receipts, and the latest charged birth phase.
Cell-local product reuse uses schema 13,
`:cell_local_ballistic_neutral_product_reuse`. Each source record also
retains the represented incident position used for cell admission. From
the accepted interval runs and the donor's original operands, restore
recomputes its source-time position and verifies the periodic cell for
each debit. For the latest step, the incident position must also match
the retained co-located charged birth pair. Checkpoints and archives
require a destination with the matching reuse policy. Ballistic transport
without reuse uses schema 11.

Ballistic residence uses schema 14, `:ballistic_residence_neutral_product_reuse`.
The checkpoint binds the segment budget and retains each accepted
primary's source position, clock draw, conditional donor draw, and exact
time within its source interval. Replay rebuilds the interval from the
accepted duration runs and exact donor origins. It reconstructs the
competing hazards from the stock at that interval's opening, checks the
recorded donor and time, and replays the exact debits, cooling and latest
birth phase. The saved Xoshiro state resumes the next batch. The receipt
checks accepted events and does not retain the draws of primaries that
did not ionize. Schemas 12 and 13 keep their original payloads.

Finite-mass recoil uses schema 15 for scalar cross section and schema 16
for a center-of-mass cross-section table.
Both raw and archive restore bind the original mass, partition and target
velocity and retain the latest primary IDs, incoming velocities and
Jacobi direction operands. From the Xoshiro state at the opening of the
latest active source batch, restore replays primary selection in slot
order and then the Jacobi direction draws. This includes active batches
with zero births. It verifies the final Xoshiro state, ordered primary
identities and weights, all three post-reaction velocities and newborn
back-priming, and the accumulated energy identities. Older batches
retain aggregate energy and momentum receipts.

Finite-mass streams use schema 17 for constant area and schema 18 for
tabulated area. Both retain the normalized streams and the target index
of every birth pair. Raw and archive restore recover the latest batch's
opening stock from the older target indices and original birth weights,
then verify the Bernoulli, categorical and Jacobi draws, signed primary
frame conversion, momentum and energy, and endpoint back-priming.
This also replays an active latest batch that produced zero births.
Older stream debits and aggregate receipts remain available with their
stock and energy bounds.

The Maxwellian bath uses schema 19,
`:maxwellian_bath_post_drift_backprime`, or schema 20,
`:tabulated_maxwellian_bath_post_drift_backprime`, for a tabulated area.
It adds the bulk velocity, the initial thermal energy, every birth pair's
represented target velocity, the signed last and cumulative bath work, and
the latest primary IDs with their incoming velocities. It also stores the
Xoshiro state at the opening of the latest active batch. Restore rebuilds
the older and cumulative debits from the targets and original birth
weights, and requires nonnegative thermal energy after both. From the
opening state it replays the target and Bernoulli draws in slot order. It
requires the same selected primaries, the same sampled targets and the
saved final Xoshiro state. It also recomputes the cooled primaries, the
cooling, recoil and bath-work receipts, and the newborn back-priming.
Older batches keep their exact debits and aggregate receipts.

The scalar stationary path keeps the original threshold and draw order.
Eligible primaries consume their Bernoulli draws in population order,
followed by the canonical newborn draws in accepted event order. Moving
mode uses the relative threshold. The table uses its stored velocities
directly for births. Both elastic policies keep their original outer
schema and validate the nested source law and ionization phase on load.
A rejected candidate preserves all live RNG streams.

Recoil returned to the evolving bath, a Maxwellian bath composed with
streams, finite-mass recoil or recombination, calibrated differential
secondary spectra,
local neutral target sampling, electromagnetic
current, multirate integration, accelerators and MPI remain open.
Hosted acceptance of the Maxwellian bath (schemas 19 and 20) is pending.
Independent runtime checks include relative thresholds, table
interpolation and endpoint policies, competing hazards and debit, cold and
warm elastic work, inventory exhaustion rollback, repeat continuation and
raw/archive restart. Finite-mass stream qualification includes one
eligible stream, competing tabulated hazards, depleted-stream exclusion,
unequal incident weights, an overdraw that would pass the global stock
bound, active zero-birth replay and forged target-index rejection.
Recombination still needs independent cell-rate and
depletion statistics, charged-pair and neutral momentum/energy controls,
late birth failure and raw/archive continuation on the supported runtimes.
The unequal-weight path also needs cases for residual reuse, unrepresentable
debit rollback and mixed elastic and target-stream continuation.
Product reuse needs hosted checks for multiple debits from one product,
next-step activation, exact momentum and work, overdraw rollback and
schema-12 continuation and corruption rejection. Qualify schema 13 with
same-cell and disjoint-cell donors, multi-cell periodic transport, varying
accepted intervals, cell-volume scaling, unchanged RNG state for no eligible
local target, late overdraw rollback and raw/archive continuation. Attempt
restore with a forged incident position or a donor from the wrong cell.
For schema 14, qualify single-donor dwell time and sequential disjoint
hazards against independent expressions. Exercise simultaneous and
signed periodic crossings, zero exposure, budget and overdraw rollback,
and forged clock, donor draw or time records across raw/archive restart.
Ballistic checks should compare newborn position and exact moments to an
independent pair calculation, then follow the products over variable
intervals and a periodic crossing. Exercise zero steps, a late rejected
ionization, same-step births, raw and archive continuation, and rejection
of altered duration runs, origins or source IDs on both supported Julia
channels.
