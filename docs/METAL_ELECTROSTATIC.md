# Resident periodic Metal electrostatic PIC

`metal_electrostatic_stepper(n, L, species; dt, background_charge=0, shape=CIC(), velocity_bath=nothing, coulomb=nothing, pair_supply=nothing, photoionization=nothing)`
advances periodic electrostatic particles on one Apple GPU: Float32, one spatial
coordinate, three velocity components, nodal CIC or TSC charge, a matched
electric face gather and synchronized velocity Verlet. `species` is a nonempty
ordered vector of positive, negative or neutral populations (a single
`ParticleSet` also works); a population may be empty. A uniform fixed
`background_charge` is optional. The normalized permittivity is one, the grid
has 2 to 2²³ cells, and `dt` is fixed and positive.

```julia
using HybridPlasmaPIC
import Metal

N, L, np = 64, 8.0f0, 128
p = ParticleSet{1,Float32}(np; q=-1.0f0, m=1.0f0)
load_lattice!(p, (0.0f0,), (L,), (np,))
fill!(p.weight, L / np)
p.v[1] .= 1.0f-3 .* sinpi.(2.0f0 .* p.x[1] ./ L)

private(a::Vector{T}) where {T} = Metal.MtlArray{T,1,Metal.PrivateStorage}(a)
electrons = ParticleSet{1,Float32}(map(private, p.x), map(private, p.v),
    private(p.weight), private(p.id), private(p.tag), p.q, p.m)
st = metal_electrostatic_stepper((N,), (L,), electrons;
    dt=1.0f-3, background_charge=1.0f0, shape=TSC())
init!(st)
step!(st)
budget = metal_electrostatic_host_diagnostics(st)
```

The caller chooses `dt` and the cell size for accuracy and stability.

## Device field solve and particle motion

Node `i` holds `rho[i]`; edge `i` holds `Ex[i]` between nodes `i` and `i+1`.
Each particle deposits `q*w/dx`. `shape=CIC()` uses two nodes and a top-hat face
gather; `shape=TSC()` uses three quadratic nodal weights and linear face
weights. The background charge is stored in the node array.

The field satisfies the projected periodic Gauss law

```text
(Ex[i] - Ex[i-1])/dx = rho[i] - mean(rho)
```

A device reduction computes the mean, and a padded Blelloch scan forms the
prefix sum of `dx*(rho - mean(rho))`. The scan's nonzero rounding tail is
removed linearly across the cells to close the periodic seam, then the mean is
subtracted (zero-mean gauge). There is no FFT and no host field solve. Atomic
deposition can vary in summation order.

`init!` builds the field from the loaded positions. Each step half-kicks `vx`
in the old field, drifts and wraps positions, deposits charge, solves the new
field and completes the half-kick. The electric mover keeps transverse velocities unchanged.
Positions, velocities and fields are synchronized at step boundaries.

## Finite charge-neutral pair supply

Select two resident populations in negative and positive order, with equal
opposite charge and any positive masses. Loaded particle IDs must be positive
and unique across both populations. The initial populations can be empty.

```julia
device_particle(p) = ParticleSet{1,Float32}(map(private, p.x), map(private, p.v),
    private(p.weight), private(p.id), private(p.tag), p.q, p.m)
negative = device_particle(ParticleSet{1,Float32}(0; q=-1, m=1))
positive = device_particle(ParticleSet{1,Float32}(0; q=1, m=25))
st = metal_electrostatic_stepper((64,), (8.0f0,), [negative, positive];
    dt=0.01f0, shape=TSC(),
    pair_supply=(rate=128.0f0, capacity=400, weight=0.01f0, seed=7,
                 velocity=(0.1f0, 0.0f0, 0.0f0), birth_limit=8, tag=1))
init!(st)
step!(st)
source = metal_electrostatic_host_diagnostics(st).pair_supply
```

The rate is a total pair count per unit time. At the accepted boundary
with represented time `t`, the cumulative count is
`min(capacity, floor(rate*t))` using exact arithmetic on the represented
Float32 rate and clock. `birth_limit` caps a closing batch and defaults to
the reservoir capacity. The prescribed seed, velocity and tag default to
zero. Consecutive IDs start above the highest loaded ID. Initialization
validates original IDs using a resident UInt64 sort when there are two or
more, then reads two UInt32 limbs for the namespace high-water mark. The
number and ID capacity checks precede publication.

Philox generates the common position of each pair on the device from its
first ID. The uniform uses the highest 24 bits of the first output word and
Float32 scale. The final birth kernel runs after the elapsed interval's last
electric half-kick and writes the prescribed full-time velocity. The ordinary
next half-kick starts from that velocity. The pair adds zero represented
charge to the carried electric field and no trajectory impulse to the elapsed
interval. Later deposits cancel still-coincident source pairs before atomic
scatter. Identical represented paths also cancel before impulse deposition.
Separated partners use the same native position, charge and impulse laws as
the originally loaded particles.

The diagnostics report latest and total pairs, reservoir remainder, number
per species, and exact prescribed energy and momentum transfers. The reported
kinetic and total energy changes include the latest birth. The particle work
residual retains the elapsed-interval balance after accounting for the supply.
Newborns have a previous-vx witness equal to their birth velocity for that
purpose.

Birth batches create replacement device arrays by resident blits and kernels.
Refetch all live particle leaves after a step with growth. A source instance
has one initialized reservoir. Start a new state to open another reservoir.
The OU bath and Coulomb scattering are separate source policies.

## Finite neutral photoionization

Use `photoionization` as the particle source to ionize a finite, uniform
stock of stationary neutral markers in a prescribed optically thin,
monochromatic exposure. The products use the same ordered, equal-opposite
populations and positive unique seed IDs as pair supply.

```julia
negative = device_particle(ParticleSet{1,Float32}(0; q=-1, m=1))
positive = device_particle(ParticleSet{1,Float32}(0; q=1, m=25))
st = metal_electrostatic_stepper((64,), (8.0f0,), [negative, positive];
    dt=0.01f0, shape=TSC(),
    photoionization=(hazard=0.8f0, capacity=400, weight=0.01f0,
                     photon_energy=1.4f0, binding_energy=1.0f0,
                     seed=7, birth_limit=32, tag=2))
init!(st)
step!(st)
reaction = metal_electrostatic_host_diagnostics(st).photoionization
```

Each neutral ordinal draws an independent Philox midpoint uniform `U`
on the open 23-bit Float32 grid and receives the represented optical
depth `D = -log(U)`. The hazard is a nonnegative reaction rate per
remaining neutral and unit time. A neutral reacts at the first accepted
Verlet boundary where `D <= hazard*t`. The device orders positive depth
bits and neutral ordinals in packed UInt64 keys using its resident
MPSGraph sort. A binary search compares the represented depths against
the exact product of the Float32 hazard and clock using integer
significands and exponents. Equal depths share a boundary and are
ordered by ordinal. Each neutral reacts once, and the original ordinal
determines the two stable product IDs. A batch larger than `birth_limit`
rejects before particle motion.

For reduced product mass `μ` and excess photon energy `ΔE`, the ideal
pair has opposite momenta of magnitude `sqrt(2μΔE)`. An independent
Philox stream selects one of six equally likely Cartesian axis
directions. Float32 recoil speeds round toward zero. Both products
start colocated with zero recoil at the binding threshold. The native
birth kernel runs after the closing electric kick. Its coincident pair
adds zero charge and no trajectory impulse to the elapsed interval.
Later separated partners use the ordinary matched charge and current
rules. This policy models stationary neutrals and omits photon
momentum, spatially varying exposure and transport of the neutral stock.

Diagnostics report remaining stock and exact represented latest and
cumulative neutral mass and number, absorbed photon number and energy,
binding energy, product kinetic energy, and signed recoil rounding.
Kinetic and total energy changes include the latest birth. The
particle-work residual uses the elapsed electric update. Pair supply,
velocity baths and Coulomb scattering are alternative source policies.

## Prescribed velocity bath

Set `velocity_bath=(frequency=0.1f0, temperature=0.02f0, seed=3)` to
apply a homogeneous Ornstein–Uhlenbeck bath after the final electric kick.
Use a scalar frequency or a tuple in population order. Each Cartesian
component is mapped as

```text
v_after = exp(-frequency*dt)*v_before
          + sqrt((1-exp(-2*frequency*dt))*temperature/mass)*Z
```

The device draws independent Gaussian components from a Float32 Box–Muller
map of Philox words. Each draw is keyed by the seed, initialization epoch,
completed step, population and bound row. Populations with zero frequency
and markers with zero weight bypass the bath. At zero temperature the bath
only damps. A zero-duration step leaves the bath clock and history intact.
For sufficiently weak cold drag, the Float32 attenuation rounds to one.
If every species with positive particle weight has unit attenuation and
zero noise, a restart must have zero bath work and momentum history.

The bath acts at fixed positions and keeps the deposited current and Gauss
field from the preceding electric step. Per-population Float32 reductions
report signed bath energy and momentum to a Float64 cumulative ledger.
Explicit diagnostics compute `velocity_bath.last_exact_work` and
`velocity_bath.last_exact_momentum` from the accepted endpoint velocities
and remove exact bath work from the particle work residual. The last
kinetic-energy change covers all three components.

## Same-species Coulomb scattering

Set `coulomb=(gcoeff=0.01f0, u_floor=0.02f0, seed=3)` to scatter velocities
after the final electric kick. `gcoeff` is the prescribed variance coefficient,
with units of speed cubed per time in the model's units. It can be a scalar
or a tuple in population order. A zero coefficient disables scattering for
that population. The default `weight_policy=:equal` requires a uniform
positive Float32 macroweight within each active, nonempty population.
Different populations may have different weights or masses for self scattering.
Choose the bath or Coulomb scattering when constructing the stepper.

The device groups each active population by the closing physical position.
It divides the represented coordinate by the represented cell width and
clamps the upper rounded coordinate to the last cell. A native MPSGraph
UInt64 sort orders the packed cell and bound row, and a device check verifies
the exact permutation before cell-local Philox shuffling. GPU support for this
sort is required. The shuffle and angle use distinct counters keyed by seed,
initialization epoch, completed step, cell and species, with a separate angle
block per event. The particle arrays stay in their bound row order.

Equal-mass pairs rotate the relative velocity around its center of mass. The
angle uses a Gaussian half-angle tangent when
`gcoeff*dt/max(relative_speed, u_floor)^3 ≤ 1` and an isotropic direction
at larger represented variance. Even groups use disjoint pairs. An odd
group of at least three rotates its first shuffled triplet in three sequential
pair events, applying half variance to each, and pairs the remaining rows.
A singleton keeps its velocity. The stage preserves charge and position.
The ideal pair map preserves kinetic energy and momentum. Float32 rounding
can change both, and the owner rejects values outside its supported native
domain, including nonzero intermediate underflow.

The `coulomb_source` diagnostic reports the most recent and cumulative pair
event and triplet counts, a signed energy and momentum ledger, and exact
`last_exact_work` and `last_exact_momentum` from the stored velocities. The
particle work residual removes the exact collision-stage change.

### One cross-species channel

Add `cross=(species=(1,2), gcoeff=0.005f0)` inside the `coulomb` setting to
scatter two designated populations. Use two ascending species indices and
nonzero charges. With `weight_policy=:equal`, both nonempty populations must
share the same uniform positive macroweight. Physical masses and signed charges
can differ. The separate cross coefficient supplies the prescribed cross-pair
rate, including the physical normalization chosen for the run. Set the outer
`gcoeff=0.0f0` to use cross scattering alone.

Self scattering finishes first. The device reuses the original closing-cell
ordering, independently shuffles each cross list, and matches corresponding
slots up to the smaller occupancy in each cell. Each marker belongs to at
most one cross pair. Unmatched markers keep their existing velocities, and
an empty population gives no cross pairs. The effective relaxation depends
on the matched fraction. The two lists use distinct Philox addresses.

With `Δg` the change in relative velocity, the same angle law rotates it
and applies the partnered mass fractions

```text
v_a' = v_a + m_b/(m_a + m_b) * Δg
v_b' = v_b - m_a/(m_a + m_b) * Δg
```

The fractions are rounded once to normal positive Float32. The device
scales by each fraction before materializing the kick. The ideal unequal-mass
rotation preserves total momentum and kinetic energy. The signed transfers are
computed from the represented endpoints and retained separately for each
population in `coulomb_source.cross.transfer`. The `cross` record also includes
the designated species and matched-pair counts. The outer transfer ledger
covers the self stage. Exact `last_exact_work` and `last_exact_momentum`
cover both stages together.

### Cell occupancy reuse

Set `pairing=:reuse` inside `cross` to scatter every larger-list row in a
closing cell with both populations present. Each shuffled smaller-list slot
owns a disjoint chain of larger partners. Events in that chain use the
smaller marker's latest accepted velocity. The cross coefficient in this
mode is the physical variance prefactor per unit macro-weight before
the cell occupancy correction. The numerator of each event's variance is
`gcoeff*dt*n_large*max(w_a,w_b)/actual_reuse_count`. The factors are
materialized in scaled Float32 arithmetic.

The report includes `pairing=:reuse` and counts one event per larger-list
row in each interacting cell. Transfers use the stored opening and final
velocity of each marker, including the final velocity of a repeatedly used
marker. This mode has separate Philox domains for shuffles, angles and
stochastic weight decisions, and follows the same chain and rate law as the
[CUDA reuse channel](CUDA_ELECTROSTATIC.md#cell-occupancy-reuse).

### Unequal macroweights

Add `weight_policy=:stochastic` to the outer `coulomb` setting to allow any
positive normal Float32 macroweights among active rows. Self events, including
the three events of a triplet, and cross events use their existing relative
velocity rotations. In an unequal pair the lighter marker always takes its
velocity update and the heavier marker takes its update with probability
`w_light/w_heavy`. Equal-weight pairs update both markers. The random
decision samples the ratio of the stored weights using a distinct Philox
stream keyed by epoch, step, channel, cell and event. Matched pairs use their
prescribed coefficient. The reuse policy applies the occupancy and weight
factor above.

Both markers receive the same expected weighted exchange factor
`min(w_a, w_b)`. Consequently, the ideal pair conserves weighted kinetic
energy and momentum in expectation. A single unequal-weight event can
change both. The signed transfers measure the velocities that were stored,
including any unchanged heavier rows. Counts refer to scheduled pairs and
triplets. A rejected heavier update leaves the row available for any
subsequent event in its triplet.

## Seam current and work

Each drift must move less than half a cell. CIC splits a path at one crossed
nodal interface; a piece from fraction `a` to `b` adds `q*w*(b-a)` to its face.

For TSC, write the logical position as `s = c + δ` with nearest node `c` and
`-1/2 ≤ δ < 1/2`; an exact tie selects the next chart. The face weights are
`1/2 - δ` at face `c-1` and `1/2 + δ` at face `c`. A piece from `a` to `b` adds
`q*w*(b-a)*(F(a)+F(b))/2` to each face, the exact integral of the linear weight
`F`. A path crosses at most one chart boundary. Because `dS_i/ds = F_(i-1) - F_i`,
the deposited current satisfies, in exact arithmetic,

```text
rho_new[i] - rho_old[i] + (Ix[i] - Ix[i-1])/dx = 0
```

Float32 arithmetic and atomic summation add rounding to this identity.

`metal_electrostatic_host_diagnostics` returns, from exact rational reductions
of the stored state: energies, the charge-continuity, projected Gauss and
projected Ampère residuals, the raw and mean-removed impulse work (using the
average of old and new `Ex`), and the field and particle work residuals. The
scheme makes no exact discrete energy-conservation claim.

## Admission and state

All particle leaves must be offset-zero private Metal vectors on the bound task
device, with independent storage. Physical values and intermediate results must
be normal Float32 or zero; a device status flag reports range, coordinate and
source failures, and a failed step publishes nothing. `step!(st; dt=0)` only
validates the ready state. Restore accepts changed particle counts. The
fixed-inventory configurations also allow explicit reinitialization.

The stepper retains the original ordered population objects. Replacing a
population in `st.species` fails validation even if it shares every device
array with the original. Restoring the original object allows a retry.

A successful step swaps live arrays with scratch, so fetch particle and field
arrays again after stepping. During stepping the bath transfers four reduced
Float32 values per population. Coulomb transfers those plus two UInt32 counts
per population. One cross channel adds eight Float32 values and one UInt32
count. Photoionization reads the two scalar optical-prefix counts. The
device status flag also crosses to the host. Particle, field and optical
table transfers happen on explicit snapshots, diagnostics and checkpoints.

## Checkpoints

```julia
save_checkpoint(path, st)
archive_run(path, st; rng_seed=0)
load_checkpoint!(st, path)
load_archive!(st, path)
```

The integrator tag is `:metal_electrostatic_d1`. Schemas 1 and 2 cover ordinary
CIC and TSC. The payload holds the configuration, clock, particles, current
and previous fields, previous `vx`, and the last current impulse. Bath
configurations use schemas 3 and 4. They additionally retain the counter
epoch and signed ledger, previous transverse velocities, and the longitudinal
velocity before the last bath. The configuration's bath seed drives Philox.
Coulomb schemas 5 and 6 retain the separate source policy, seed, epoch,
pre-scatter velocities and signed transfer and event histories. Schemas 7
and 8 add the cross policy and its two signed histories. Stochastic-weight
configurations use schemas 9 and 10 for self scattering or 11 and 12 with
cross scattering. They bind the weight policy and replay its decisions
from the stored weights and source clock. Reuse uses schemas 15 and 16
with equal weights or 19 and 20 with stochastic weights. Pair supply uses
schemas 21 and 22, binding the fixed reservoir, original ID high-water mark
and latest birth phase. Photoionization uses schemas 23 and 24, binding
the optical and recoil policies, packed lifetime table, neutral-ordinal
namespace and initial, opening and closing inventory counts. The source
seed drives the device draws. The archive seed records provenance.

Restore re-solves Gauss from each stored charge and requires the stored field
to match. A velocity source replays the last update and transfer on the device
before publication. Coulomb replay also recomputes the pair and triplet counts.
Cross restore compares each cross population's last transfer and the event
count separately from the self-stage receipt. Pair restore verifies the
complete issued ID sequence, both Gauss witnesses and the latest device
birth rows, including their previous-vx entries. Photoionization
regenerates and compares the entire sorted lifetime table on Metal,
verifies the optical prefixes and all issued ordinals, and regenerates
the latest colocated positions and recoil rows. Matching Metal optical
arithmetic is required for bitwise replay.
For pair supply and photoionization, save and restore check `birth_limit`
at every represented Float32 step, including the intervals before the
reservoir ran out.

## Scope

One device, fixed-step periodic D1, CIC or TSC, normal-range Float32,
nonrelativistic electrostatics.

`test/device/metal_electrostatic.jl` compares the motion with a second program in
double precision. It also covers the statistics of the bath, exact laws of self
and cross collisions with equal and unequal weights, both particle sources, raw
and archive restart of every source, refused input and refused steps.
The [device workflow](../.github/workflows/devices.yml) runs it on request on a
hosted Mac with a virtual Apple GPU. The speed and memory use on a physical Apple
GPU are not measured yet.
[Package status](OPENCODE_PACKAGE_STATUS.md)
