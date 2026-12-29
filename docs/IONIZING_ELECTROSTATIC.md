# Neutral reactions in periodic electrostatic PIC

`IonizingElectrostaticPIC` adds electron-impact ionization, and optionally
elastic electron–neutral scattering and electron–ion recombination, to the
serial periodic electrostatic collection (`ElectrostaticPIC`).

Use `shape=NGP()`, `CIC()` (default), `TSC()` or `PCS()` for the charged
species. The field update, newborn back-priming and latest-batch replay use
the same shape. Selecting a wider shape leaves reaction cell membership
unchanged. Restart requires a matching inner electrostatic shape.

Construction contract:

- Two ordered populations, electrons first, in ordinary CPU `Vector` storage,
  Float32 or Float64. Charges are exactly opposite and the system starts
  neutral. Charges and masses are fixed.
- Weights are positive and count particles in the same normalized units as
  the neutral inventory.
- Initial ids are positive and globally distinct across both populations.
  Each ionized pair takes two consecutive ids from one monotone namespace,
  electron first. The solver uses a shared `Ref{UInt64}` for the two
  `ionize_mcc!` counters. Direct callers can pass the same reference as
  `e_nextid` and `i_nextid` and retain it through deletions. Two separate
  references reserve IDs independently within each population. Omitting
  both counters lets a direct call reuse IDs of deleted particles.
- The solver owns the populations and their arrays for the whole run.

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

Supply `cross_section`, `E_iz`, `rng` and one of `neutral_inventory`,
`neutral_cells`, or `neutral_cell_baths`. Optional keywords include
`neutral_velocity`, `neutral_streams`, `neutral_thermal_energy`, `neutral_feed`,
`neutral_exhaust`, `neutral_cell_supply`, `neutral_cell_exhaust`,
`neutral_cell_transport`, `neutral_cell_bath_transport`, `impact_recoil`,
`elastic_neutral`, `recombination`, `reuse_products`, and `residence_budget`.

| Option | Cannot be combined with |
|---|---|
| `neutral_cells` | homogeneous stock, streams, nonzero global drift, Maxwellian feed or exhaust, thermal or impact recoil sources, elastic scattering, recombination, product reuse |
| `neutral_cell_baths` | other neutral stocks, nonzero global drift, feed, exhaust, cold-stock transport, impact recoil, elastic scattering, recombination, product reuse |
| `neutral_streams` | a nonzero `neutral_velocity`; `neutral_thermal_energy` |
| `neutral_thermal_energy` | `neutral_streams`, `impact_recoil`, `recombination`, product reuse |
| `impact_recoil` | `elastic_neutral`, `recombination`, product reuse |
| `reuse_products` | any external stock: needs `neutral_inventory = 0`, zero `neutral_velocity`, no streams, and ballistic unequal-weight recombination |

## Source, charge and carried velocity

Each step first advances the ordinary electrostatic particles and field to
the new integer time. The reaction then samples the carried half-time
electron velocities at the new positions. This field-then-reaction split is
first order.

**Hazard.** At the start of each batch the neutral density is the remaining
neutral weight divided by the box volume `prod(L)`. For a target moving at
`U` (default zero), put `w = v - U` and `K* = m_e*|w|²/2`. A primary is
eligible only if `K* > E_iz` (strict). For a single target the event
probability is

```text
P = 1 - exp(-n * σ(K*) * |w| * dt)
```

with one Bernoulli draw. In the massive-target approximation the primary
keeps its relative direction and leaves at `U + w*sqrt((K* - E_iz)/K*)`.

**Births.** Each event creates a co-located, equal-weight electron and ion at
`U` and debits the neutral stock by that weight. If a batch would overdraw
the stock, the whole step is rejected without consuming inventory or RNG
state; macro weights are never split. Shorten the step or refine the
markers. Zero stock, zero area or no electrons skips the sampler entirely.

**Phase.** The newborn pair adds zero net charge, but the solver still
redeposits and re-solves Poisson after a birth batch so the stored field
matches the represented charge. Newborns are then back-primed by
`-dt*q*E/(2*m)` to the carried half-step velocity level, at their birth
positions.

When a cold relative speed is subnormal, rounding its norm first
can change an event at ordinary optical depth. The same loss of
precision can occur when the density times the cross section is
subnormal. For a single cold target, finite-mass impact or a
recoiling elastic bath, the sampler retains that product exactly
in this range. It combines rate, interval and the exact squared
speed before rounding the optical depth. For a subnormal scattering
radius the elastic path scales the impulse before adding it to the
incoming velocity, including when the neutral mass is very small.
[Seeded examples](../benchmark/measurements/dense_reaction_2026_12_28/README.md#subnormal-relative-velocities)
cover both a missed and a false birth and the subsequent random draws.
[Small rates and scattering radii](../benchmark/measurements/subnormal_reaction_2026_12_28/README.md)
include 24 seeded decisions, 2,048 velocity comparisons and replay of
earlier impact and cold records. Readers predating the alternate
policies for schemas 1, 2 and 15 cannot load a batch written with
one of those policies.

### Finite neutral velocity distribution

Replace `neutral_velocity` with a tuple of distinct streams:

```julia
st = IonizingElectrostaticPIC(g, species;
    neutral_inventory = 4.0, cross_section = 10.0, E_iz = 0.125, rng = Xoshiro(42),
    neutral_streams = (
        (fraction = 0.75, velocity = (-0.2, 0.0, 0.0)),
        (fraction = 0.25, velocity = (0.6, 0.0, 0.0)),
    ))
```

Fractions are normalized exactly to partition `neutral_inventory`, and each
stream depletes its own stock `N_j`. For box volume `V`, stream `j`
contributes

```text
λ_j = (N_j/V) * σ(K*_j) * |v - U_j|     if K*_j = m_e*|v - U_j|²/2 > E_iz, else 0
P   = 1 - exp(-dt * Σ_j λ_j)
```

One Bernoulli draw decides the event; a categorical draw over `λ_j/Σλ` picks
the target only when more than one hazard is positive. Newborns take the
selected `U_j`, the primary cools in that frame, and the debit comes from that
stream alone. Overdraw of any stream rejects the step.

For streams the solver first bounds the relative speed, table value and
optical depth. If the bounds leave the decision open, it evaluates the
threshold and table with rational arithmetic, rounds the speed and depth
at grid precision, and computes the probability with `-expm1(-depth)`.
It reuses each random number already drawn. An ambiguous target selection
uses the first cumulative hazard strictly greater than the draw times
the total hazard.

### Prescribed cold cell stock

Give `neutral_cells` one row per periodic cell in D1–3. Supply an array
with shape `g.n`, or a tuple or vector in column-major order with the first
axis changing fastest. Each row holds a macro-weight inventory and donor
velocity. Here the first four cells contain moving stock and the
remaining four cells are empty.

```julia
cells = [
    (inventory = j <= 4 ? 2.0 : 0.0, velocity = (0.2, 0.0, 0.0))
    for j in 1:g.n[1]
]
st = IonizingElectrostaticPIC(g, species;
    neutral_cells = cells, cross_section = 10.0, E_iz = 0.125, rng = Xoshiro(42))
```

Each primary samples only the cell containing its represented position after
the electrostatic drift. Cell boundaries are the exact equally spaced
fractions of each represented axis length. An interior face point uses
the cell on its high-index side for that axis. The opening cell weight
divided by the exact volume `prod(L[d]/n[d])` sets the batch density. Constant and tabulated cross sections use the
same strict relative-energy threshold and target-frame cooling as other cold
targets. Each selected primary produces a pair at its position with the cell
donor's cold velocity, before back-priming. The stock stays in its cell by
default. Its specified velocity determines reaction kinematics, debit momentum
and energy, and signed work against the prescribed target.

Every cell retains its own exact debit balance. Any cell overdraw rejects
the entire step with the previous particles, fields, clocks, stock and RNG
intact. Primary traversal keeps its existing particle order. A positive
represented event probability uses one draw from the source's Xoshiro stream.
In D2 and D3, `neutral_cell_stock.cell_shape` gives the original grid shape
for interpreting its flattened receipt arrays.

Use `neutral_cell_supply` to add cold inventory at each cell's prescribed
velocity. Supply one entry per cell in the same shape and order as
`neutral_cells`. Each entry accepts `nothing`, a nonnegative constant, or
`(times = (...), rates = (...))` with at least two nonnegative knots. The rates
are neutral macro-weight per cell per unit time. The profile is linear
between its represented knots and zero outside. Zero supply retains the existing unforced or exhaust-only policy.

After the charged drift, the source integrates the supply rate over the
accepted interval and adds that weight before sampling ionization at the
closing particle positions. A cell can become available to the batch with
no initial weight or after earlier depletion. An optional exhaust then
withdraws from the stock remaining after reaction. Supply, reaction and
exhaust publish together with the completed step. The supplied species mass
per unit weight is `m_e + m_i`. `neutral_cell_stock.supply` gives the latest
and cumulative added weight by cell and the corresponding lab-frame mass,
momentum and kinetic energy for the prescribed velocities.

Set `neutral_cell_exhaust` to one entry per cell in the same shape and order.
Each entry can be `nothing`, a nonnegative constant frequency, or a schedule
`(times = (...), rates = (...))` with at least two nonnegative knots. The rate
interpolates linearly between knots and is zero outside. An all-zero exhaust
profile keeps the source and checkpoint schema selected by the supply policy.

The drain follows the charged drift and the ionization reaction. For each
cell, integrate the configured frequency over the accepted interval
to obtain the dimensionless exposure `Λ`. The implicit first-order drain
takes `W Λ/(1 + Λ)` from the remaining weight `W` after reaction, rounded
down to 128 significant bits, and leaves the exact difference in the cell.
See [Bounded exact stock](#bounded-exact-stock). A positive
exposure drains the stock even when no primary reacts. A zero-duration call
leaves the source phase intact. The drain changes only the donor stock for
the next charged step.

The schedule clock is the exact sum of represented accepted durations. It
advances with the completed charged step, independently of rounding in the
public simulation clock. `neutral_cell_stock.exhaust` reports the opening
and closing elapsed times and the latest and cumulative removed weights by
cell. Each receipt includes the associated lab-frame mass, momentum and
kinetic energy summed over the fixed cell velocities. The reaction receipts
report ionization debits separately.

Set `neutral_cell_transport = :ballistic_periodic` to translate the prior
accepted cell stock. Every cell, including an initially empty cell, must
share the same represented three-component velocity. Supply and exhaust
use this common velocity. A velocity of zero on every modeled spatial axis
reduces to the previous stationary policy and its checkpoint schema.

The remap treats the weight in each cell as a uniform density. On each
modeled axis the displacement in cell units is `v[d] * dt * n[d] / L[d]`
using the represented velocity, duration and periodic length as exact
operands. Whole-cell shifts permute the stock. A fractional shift distributes
it to the two neighboring cells in proportion to their overlap. Each weight
that crosses a face is [rounded down once](#bounded-exact-stock), so the
donor loses exactly what the receiver gains. The axis
sweeps form the product of those overlaps in D2 and D3. The remap conserves
total weight, mass, momentum and kinetic energy. Repeated fractional
translations average the density back into cells and produce numerical
diffusion.

For cold stock with one common velocity, the restore check also uses
the direction of travel. Reversing two fractional translations can
preserve the histogram, contrast and total mass while changing the next
birth. The [directional bound](../benchmark/measurements/reaction_drift_2026_12_29/README.md)
compares the stored mass at each cell against a weighted average of the
neighboring whole-cell shifts. It allows for the variance of earlier
remaps, uncertainty in the saved clock and rounding of transfers.
Passing a necessary bound does not reconstruct a unique step history.

The source translates the prior accepted stock over the interval before
adding the integrated local supply at the closing positions. Ionization
follows supply, then exhaust acts on the remaining stock. The next interval
is the first to transport newly supplied weight. The
`neutral_cell_stock.transport` receipt reports the signed displacement in
cell units and the before and after transport weights and lab-frame
moments, independently of the supply, ionization and exhaust receipts.

### Evolving Maxwellian ionization reservoir

Set `neutral_thermal_energy = Θ0 ≥ 0` to replace the single cold target with
a spatially mixed Maxwellian bath of weight `W0 = neutral_inventory`,
bulk velocity `U0 = neutral_velocity` and total internal energy `Θ0`.
An unforced bath starts with positive weight.

```julia
st = IonizingElectrostaticPIC(g, species;
    neutral_inventory = 4.0, cross_section = 10.0, E_iz = 0.125, rng = Xoshiro(42),
    neutral_velocity = (0.2, 0.0, 0.0), neutral_thermal_energy = 0.3)
```

A neutral has mass `m_n = m_e + m_i`. The bath keeps exact moments: mass
`M = m_n*W`, momentum `P` and lab kinetic energy `K`. Each birth pair of
weight `w` removes its sampled target `u`:

```text
M -= m_n*w,   P -= m_n*w*u,   K -= m_n*w*|u|²/2,   Θ = K - |P|²/(2M)
```

Removing mass `δ` changes `Θ` by `-δ*M/(2*(M-δ))*|u - U|²`, so `Θ` never
increases. A step that ends with `Θ < 0`, or empties the bath with nonzero
momentum or energy, is rejected in full. Near exhaustion this can happen
with a few large markers. Shorten the step or refine the markers.
For any remaining stock, the next bulk velocity and thermal speed must be
finite at grid precision. A nonzero component or thermal speed that rounds
to zero also invalidates the step. These checks apply even without feed
or exhaust, both when accepting a withdrawal and when restoring a file.

At the source opening the bath fixes `U_b = P/M` and per-component thermal
speed `v_t = sqrt(2Θ/(3M))`. Every electron, in slot order, draws a target
`u = U_b + v_t*randn(3)` whether or not it is eligible; eligibility and the
hazard `(N/V)*σ(K*)*|v - u|` then follow the single-target rule, and both
newborns start at `u`. In both homogeneous and cell baths, a nonfinite
component is recomputed with a fused multiply-add using the same draw.
This recovers a finite target when the drift offsets an overflowing
thermal contribution. A nonfinite final target rejects the whole step,
preserving the previous RNG state.
When drift nearly cancels a thermal component, rounding the product first
can erase a small target velocity and change which primaries ionize.
For a nonzero drift component the sampler repeats the calculation with
a fused multiply-add when the magnitude of the result is at most
`64eps(T)` times that of the drift. The same correction applies to
elastic partners and to the standalone ionization sampler.
If it changes a Maxwellian target, the latest batch records the
`:maxwellian_resolved_thermal_drift_v1` source policy, including a
batch with no births. Earlier policies replay the two roundings.
The next positive interval uses the corrected rule after either
kind of restart. Older readers cannot load the new policy.
When `Θ = 0` no normal draws are taken and the result
equals a single stream at `U0`. Because each primary samples its own target,
the per-step probability is `E[1 - exp(-λ dt)]`, not `1 - exp(-E[λ] dt)`
(first order in the optical depth). Primary recoil goes to the target frame
and is reported as bath work; it is not added to the bath.

### Independent cell Maxwellians

Set `neutral_cell_baths` to a tuple or vector in Cartesian linear cell order,
or to an array shaped like `g.n`. Each D1–3 cell needs a row
`(inventory=..., velocity=(u1,u2,u3), thermal_energy=...)`. Inventory is
neutral weight and thermal energy is the total internal kinetic energy of
that cell. Both can be zero. Each neutral carries the sum of the charged
product masses.

After the field step, each primary samples its own periodic cell with the
same represented Cartesian selector as `neutral_cells`. The opening cell
density is its remaining weight divided by the exact represented cell volume.
An occupied cell uses the bulk velocity and thermal speed
`sqrt(2*thermal_energy/(3*mass))` derived from its current moments. A cold
cell uses its drift directly, and an empty cell consumes no random draws.
Both the constant and tabulated area use the sampled relative speed.
Every primary in a batch sees the same opening state of its cell.

Each accepted target gives its represented velocity to the newborn pair.
The corresponding exact mass, lab momentum and lab kinetic energy leave
that cell. Selective withdrawals change the next batch's drift and thermal
speed. A step rejects any overdraw, negative remaining internal energy,
unbalanced empty cell, or stock whose sampling parameters cannot be
represented. At zero thermal energy the drift must be exact at grid
precision. Each cell retains its neutral stock by default.

`electrostatic_diagnostics(...).neutral_cell_baths` gives the cell shape and
volume, remaining moments and represented sampling parameters by cell, and
latest and cumulative withdrawals in lab coordinates. Primary loss in the
sampled target frame and signed target-frame work use the same convention
as the homogeneous Maxwellian bath.

### Periodic transport of cell Maxwellians

Set `neutral_cell_bath_transport=:ballistic_moments` with `neutral_cell_baths`
to stream neutral moments during the accepted interval before ionization.
Each cell streams a center packet at its represented drift and a symmetric
pair with offsets `±a e_d` along each nonsingleton spatial axis. Each side
packet carries one eighth of the cell mass `M`. Its offset `a` is twice the
thermal speed rounded downward at grid precision. Each pair resolves
`Ma²/8` of the cell's internal energy. The rest stays within the packets
as internal energy, including energy in unresolved directions. A cold cell
streams one packet at its exact represented drift.

The packet moment sums recover the opening mass, momentum and lab kinetic
energy exactly. Each packet's displacement uses the represented cell
drift and exact binary offset. The periodic overlaps set its deposition
weights. The destination sums the incoming moments and closes them as a new
local Maxwellian before sampling reaction targets. Each destination is then
[rounded](#bounded-exact-stock) and one cell takes the exact remainder of
all the others. The cubature uses up to
seven packet velocities in D3 and finite-volume averaging at cell boundaries.
Zero-duration and singleton-lattice translations have identity overlap.
An unrepresentable destination sampling state rejects the step, including
a cold destination whose exact drift cannot represent a target velocity.

The transport diagnostic reports global opening and transported moments,
signed changes per cell, and the thermal-energy change from spatial
redistribution and local moment closure. The global transported lab energy
and momentum are exactly conserved. Per-cell reaction withdrawals remain
separate and refer to the cell that supplied the target.

### Replenish the Maxwellian bath

`neutral_feed` requires `neutral_thermal_energy` and supplies neutral weight
at a constant positive or piecewise-linear rate.
Supply a bulk velocity and nonnegative internal kinetic energy per injected
neutral. The bath can start empty by setting both initial inventory and
initial thermal energy to zero.

```julia
neutral_feed = (rate = 2.0, velocity = (1.0, 0.0, 0.0), thermal_energy_per_neutral = 0.25)
```

For a scheduled pulse, set
`rate = (times = (1.0, 2.0, 3.0), rates = (0.0, 2.0, 0.0))`.
Knot times increase at grid precision. Rates are nonnegative with at least one
positive knot. The rate is zero outside the knot span. An empty bath with
zero inflow takes no target draws.

Between represented solver times `t₀` and `t₁`, the source adds exact
weight `ΔW = ∫ₜ₀ᵗ¹ rate(t) dt`, mass `ΔM = (m_e+m_i)*ΔW`, momentum
`ΔM*velocity`, and lab kinetic energy
`ΔM*|velocity|²/2 + ΔW*thermal_energy_per_neutral`. The post-drift reaction
batch uses the mixed bath at `t₁`, including its added weight in the
density. Target selection still uses the represented particle step
interval. Incoming and resident internal energies mix together with the
relative bulk kinetic energy. An overdraw or a nonphysical remaining
state rejects the whole step, including that interval's feed.

`neutral_bath.feed.last` and `.total` report the supplied weight, mass,
momentum and lab kinetic energy. The existing debit fields report sampled
targets. For neutral mass 5 and clock increment `1/2`, the example adds
weight 1, mass 5, momentum `(5,0,0)` and energy `11/4` before ionization.

### Exhaust from the well-mixed Maxwellian bath

Set `neutral_exhaust=ν` for a constant residence-loss frequency, or pass
`(times=(...), rates=(...))` for a piecewise-linear frequency. Knot times
increase at grid precision. A schedule has zero frequency outside its
knots. A zero scalar or an all-zero valid schedule leaves the existing
source policy in effect.

The model checks the rates, knots and cached integrals for feed and
exhaust before stepping, reporting, saving or restoring. For individual
cells it also checks that each rate still belongs to its original cell.
The schedule arrays must remain separate from both the physical and
trial particle arrays so a drift cannot overwrite the knots.
This keeps the supply inferred from the saved clock consistent with
the amount credited during the run.

The charged drift, neutral feed and ionization batch retain their existing
order. After the accepted reaction candidate, the exhaust stage removes
the same fraction of the remaining weight, mass, lab kinetic energy and
momentum, up to [one rounding near 2⁻¹²⁷](#bounded-exact-stock). Its
backward-Euler fraction is

```text
Λ = ∫_{t₀}^{t₁} ν(t) dt,     removed fraction = Λ/(1 + Λ)
```

The endpoints are represented solver times. The retained fraction
`1/(1+Λ)` is positive for any finite exposure, and a removal from an
empty bath is zero. Because the exhaust scales mass, momentum and energy
by the same factor, this stage changes the retained drift and internal
energy per neutral only by that rounding. An exactly cold bath stays
exactly cold. Later reactions use the reduced weight.
This first-order split stage models a homogeneous loss of neutral
inventory at the completed boundary.

`neutral_bath.exhaust` reports the latest exposure and fraction and the
last and cumulative removed weight, mass, lab momentum and lab kinetic
energy. `neutral_remaining` includes the loss. The exhaust receipts stay
separate from sampled reaction debits and external feed.

On restart the reader can reconstruct the first drain when the second
interval has just ended. For longer histories it bounds the earlier
energy removal using the drained mass, total exposure, feed and reaction
debits. It subtracts the bulk energy of velocity components shared by
the initial stock, any earlier feed and every withdrawn target. This
keeps a small heat loss visible in a fast uniform drift.

Write `xⱼ` for each earlier exposure, `fⱼ = xⱼ/(1 + xⱼ)` and `X = Σ xⱼ`.
The fraction `D = 1 − ∏ (1 − fⱼ)` removed from the initial stock before
rounding lies between `X/(1 + X)` and `min(1, 2X/(2 + X))`. Each later
addition or reaction debit has a removal fraction between zero and
`D`. Before accounting for reaction debits and rounding, the exhausted
energy per mass therefore lies between those of the initial and fed gas.

For the remaining velocity components let `K` be the gas energy and
`u` the rounding frame. Rounding the mean velocity to the nearest
Float64, or using zero if it overflows, leaves frame energy at most
`K` and frame bulk energy `M|u|²/2 ≤ 4K`. Cauchy's inequality bounds
the absolute slip work by `4K`. Rounding the three terms separately
therefore changes the removed energy by at most `9 × 2⁻¹²⁷ fⱼ K`.
The coefficients `fⱼ ∏_{k>j} (1 − fₖ)` sum to `D`, so the reader can
use the total supplied energy to bound all accumulated rounding errors.

### Bounded exact stock

Exhaust and periodic transport multiply the stock by a fraction such as
`Λ/(1 + Λ)` every step. Stored unrounded, each product adds the fraction's
bits to the exact stock, about 220 per step at `dt = 0.01`. These stages
therefore round each transferred amount once and leave the exact difference
with the donor. Totals stay exact, and the rounding depends only on the
transferred value, so restart reproduces it.

`⌊x⌋` rounds `x` toward zero to a dyadic rational with at most 128
significant bits, so `0 ≤ |x| - |⌊x⌋| < 2⁻¹²⁷|x|`. A stock has mass `M`,
momentum `P`, lab kinetic energy `K` and internal energy
`Θ = K - |P|²/(2M)`. `f` is the exhausted or overlapping fraction.

| Stage | Rounded amount |
|---|---|
| Cell exhaust | removed weight `⌊fW⌋`, `f = Λ/(1+Λ)` |
| Cold cell transport, per axis | weight `⌊fW⌋` crossing each face |
| Maxwellian exhaust, `f = Λ/(1+Λ)` | in the frame `u`: mass `⌊fM⌋`, momentum `⌊f(P - Mu)⌋`, energy `⌊f(K - P·u + M|u|²/2)⌋` |
| Cell Maxwellian transport | every cell but one: mass `⌊M⌋`, velocity `w`, internal energy `⌊Θ⌋` |

The exhaust frame `u` is the `Float64` velocity nearest `P/M`. Rounding in
this frame rather than the lab frame keeps a small `Θ` in a fast bath. The
cell velocity `w` is `P/M` to the nearest multiple of `h`, a power of two
between `2⁻¹²⁸` and `2⁻¹²⁶` of the speed `c = √(2K/M)`. An exactly cold
stock uses `P/M` itself in both stages, so every part stays exactly cold.

After cell Maxwellian transport, the warmest cell (lowest index on a tie)
takes the exact remainder of all the others. If every cell is cold, parcels
with different drifts have not mixed, and the heaviest cell of each drift
takes the remainder of that drift. Cold cells among warm ones stay cold.

**Bound.** A value of magnitude at most `X` whose denominator divides
`N·2ˢ` stores at most `log₂X + 2s + 2log₂N + 2` numerator and denominator
bits. Grid values, birth weights and target velocities are dyadic.
Scheduled rates add one fixed odd factor `N` from their knot intervals, and
a cold stock can add the fixed denominator of its constant velocity. A
rounded value `t` is a multiple of `2^(⌊log₂|t|⌋-127)`. Sums and differences
keep the finest multiple among their terms, so

```text
s(weight, mass)   ≤ max(s_input, e(M))                   e(x) = 127 - ⌊log₂ x_min⌋
s(momentum)       ≤ max(s_input, s(mass) + s_u, e(p))
s(kinetic energy) ≤ max(s_input, s(mass) + 2 s_u + 1, e(p) + s_u, e(k))
```

Here `x_min` is the smallest nonzero magnitude rounded so far, `p` and `k`
are the momentum and energy rounded in the exhaust frame (for cells, `k` is
the internal energy and `p` is absent), and every velocity used is a
multiple of `2^(-s_u)`. No term contains the step count. Cell Maxwellian
transport replaces every rounded cell each step, and the remainder cell is
the conserved total minus the others, so only the current cells matter
there and `2^(-s_u)` is `h`.

The bound does follow the decay of the stock. Exhaust without
replenishment divides the stock by `1 + Λ` each step, so `s` grows by
`log₂(1 + Λ)` and the stored value by about twice that. For `Λ = 10⁻³`
this is 29 bits in 10,000 steps. Supply that holds the stock above a
positive level stops this growth. A bath fed with a different temperature
or drift is the exception. Its mass is steady, but what remains of the
original internal energy or drift decays at the same rate. Decaying
velocity components enter the energy squared, so this adds at most about
`4 log₂(1 + Λ)` bits per step. The step rejects once a nonzero drift
component or thermal speed is too small for the grid precision.

**Unrounded fallback.** Rounding can leave one part of a nearly cold bath
outside `K ≥ |P|²/(2M)`. The exhaust then uses the unrounded split for that
interval. This requires `P/M` that is not a `Float64` velocity and
`Θ < 2⁻²³² max(1, Λ) K`. Every such interval permanently adds the bits of its
fraction to the cumulative removal, so a bath that stays in this range
does grow without bound. Cell Maxwellian transport keeps every cell
unrounded for an interval in which the remainder would make its cell
unphysical or change it between cold and warm. The next rounded interval
removes those bits because the conserved total does not contain them.

### Energy-dependent ionization cross section

Pass a table instead of a scalar area:

```julia
cross_section = (
    energy = (0.125, 0.25, 1.0, 4.0),
    cross_section = (0.0, 0.1, 0.5, 0.25),
    above_table = :hold,
)
```

The table needs at least two finite nonnegative energies with strictly
increasing represented values and one finite nonnegative area per energy;
knots that would round to zero are rejected. The area is piecewise linear,
zero below the first knot, and above the last knot `:hold` keeps the last area
while `:zero` gives zero. It is evaluated at each target's exact relative
energy (the center-of-mass energy with `impact_recoil`). The strict threshold
`K* > E_iz` still applies independently. Tables work with every target model
and with either elastic channel.

### Finite-mass impact recoil

`impact_recoil = (neutral_mass = 5.0, electron_fraction = 0.4)` replaces the
massive-target approximation with a three-body event, for a single target
(optionally moving) or for streams. `neutral_mass` must equal `m_e + m_i`
exactly; `0 < electron_fraction < 1`.

The incoming reduced mass is `μ = m_e*m_n/(m_e+m_n)`; a primary is eligible if
`μ*|w|²/2 > E_iz`, and a table is evaluated at that center-of-mass energy.
The outgoing state has two Jacobi modes:

| Mode | Definition | Reduced mass |
|---|---|---|
| 1 | primary minus secondary electron velocity | `m_e/2` |
| 2 | electron-pair mean velocity minus ion velocity | `2*m_e*m_i/(2*m_e + m_i)` |

Mode 1 receives `electron_fraction` of `μ*|w|²/2 - E_iz` and mode 2 the rest.
Two independent Gaussian triples set the directions, drawn for each accepted
event in birth order after all primaries are sampled. Assembly at the incoming
center-of-mass velocity conserves momentum and uses exactly the binding
energy. This is a prescribed energy partition, not a calibrated differential
spectrum.

Worked example: masses 1, 4, 5, binding 1, collinear electron and target
speeds 3 and 1 give available Jacobi energy `2/3`, outgoing kinetic energy 6
and momentum 8; a partition of `1/2` gives each mode `1/3`. With streams at
speeds 1 and 2, the incoming energies are `5//3` and `5//12`, so only the
first stream qualifies.

`impact_recoil.last` and `.total` report kinetic energy and momentum before
and after, the neutral debit, binding, and the relative-mode and lab-frame
rounding terms; the kinetic change plus binding equals the three signed
rounding terms.

## Reaction random streams

Use independently seeded `Xoshiro` generators for ionization, elastic
scattering and recombination. Julia 1.13 uses four state words
(`s0` through `s3`) for the scalar draws. Changing only the fifth word
leaves the same draws and can [suppress all ionization in a competing
reaction](../benchmark/measurements/reaction_order_2026_12_27/README.md).
The solver checks those four words across channels at setup, before
reading or advancing live state, before accepting a trial step and on
each incoming restart. A match
rejects the operation. Checkpoints preserve all five words. The check
cannot establish independence or detect all shifted copies of a stream.

## Elastic electron scattering

`elastic_neutral` adds a cold elastic channel against a separate prescribed
reservoir. Use an RNG with a different starting state from the ionization
RNG.

```julia
st = IonizingElectrostaticPIC(g, species;
    neutral_inventory = 4.0, cross_section = 10.0, E_iz = 0.125, rng = Xoshiro(42),
    elastic_neutral = (nσ = 0.5, mass = 4.0, velocity = (0.2, 0.0, 0.0),
                       rng = Xoshiro(18)))
```

Scattering occurs at rate `nσ*|v - U|` and is isotropic in the finite-mass
center-of-mass frame. It runs on the post-drift electrons before ionization,
which then sees the scattered velocities. Elastic scattering changes
velocities only, continues after the ionization stock is exhausted, and rolls
back if the later ionization or field refresh fails. If a mass fraction
is too small to retain its precision, the scattering step multiplies
by the velocity before restoring the binary exponent. A tiny fraction
can then deliver a representable velocity change.
The elastic impulse changes the particle speed by at most twice the
scattering radius `m_n |v − U| / (m_p + m_n)`. When this radius is at
most `sqrt(eps(T))` times the magnitude of an incoming velocity component,
the solver adds that component of the impulse directly. Rounding the two
contributions to a large common drift separately could otherwise move
the particle by more than the entire impulse and trigger a false ionization.
This matters for nearly comoving beams and for light neutral targets.
Near a pole, a fused multiply-add retains the difference `1 − cos²χ`
before taking its square root. The azimuth uses `sincospi(2turn)` to avoid
rounding the angle in radians. For an axial encounter that barely turns,
the axial impulse uses `cosχ − sign(g_z)` before multiplying by the radius.
Both changes can affect a subsequent threshold decision with the same draws.
At a pole or an eighth turn in the equatorial plane, the solver
rounds the centre and the signed radial component in one operation.
For collinear relative velocities, forward scattering preserves the
incoming velocity. Reversal gives the axial
velocity `((m_p − m_n) v + 2 m_n U) / (m_p + m_n)`. For equal masses
this is exactly the partner velocity. Subtracting a separately rounded
radius from the centre can lose the smaller of two very different
speeds. The azimuthal draw also gives exact zeros at quarter turns.

An ambiguous [subnormal impulse](../benchmark/measurements/subnormal_reaction_2026_12_28/midpoint/README.md)
also uses a joint rounding of the centre and radial component.
A second rounding at half of the least subnormal speed can change
the following ionization decision. A [normal drift](../benchmark/measurements/subnormal_reaction_2026_12_28/moving/translated/README.md)
can have the same spacing. The final addition residual is checked
against both neighbouring midpoints. A [bounded sine and cosine](../benchmark/measurements/subnormal_reaction_2026_12_28/moving/bounded/README.md)
often resolves the joint rounding using the original random draws.
Tiny Float64 velocities can be normalized by an exact power of two
before squaring. If the bound cannot certify the result, the solver
uses exact mass fractions and 192-bit trigonometry for general angles.
The same calculation resolves a nearly stationary outgoing particle
when all three components are at most `sqrt(eps(T))` times the radius.
At a general angle the centre and radial velocities can nearly cancel
in every component. The residual can still exceed the binding threshold.
A moving target can also share two large velocity components with
the scattered particle. If any outgoing component has magnitude at
most `64eps(T)` times the radius, the solver uses the same joint
rounding. A small residual on one axis can then determine whether
the primary ionizes that target.

A small change in a large velocity can have the same effect. If
the two particles share one velocity component and the outgoing
relative motion is perpendicular to that axis, the component must
stay unchanged. Summing two rounded contributions to the centre
can move it by one spacing. The sampler uses joint rounding when
any component of the change in relative velocity is at most
`64eps(T)` times the incident relative speed. It keeps the original
draws. A changed velocity can alter the next ionization decision.
The sampler also retries a nonfinite result with joint rounding.
Near the largest finite speed the rounded centre can overflow
before an inward kick brings the velocity back into range.
[Direct and coupled controls](../benchmark/measurements/reaction_growth_2026_12_28/thermal/cold/elastic/README.md)
check both signs of the rounding effect, range, restart and cost.

### Recoiling elastic reservoir

For a finite elastic bath that absorbs the recoil, give `inventory`,
`cross_section` and initial total `thermal_energy` instead of `nσ`:

```julia
elastic = (inventory = 128.0, cross_section = 0.25, mass = 4.0,
           velocity = (0.2, 0.0, 0.0), thermal_energy = 4.0, rng = Xoshiro(18))
```

With `M = m_n*W` and `nσ = W*σ/volume`, the bath carries momentum `P` and
kinetic energy `K` with internal energy `U = K - |P|²/(2M)`. Each batch
samples a Maxwellian with bulk velocity `P/M` and component thermal speed
`sqrt(2U/(3M))`, frozen for the batch. The exact particle changes then enter
the bath with opposite sign. A batch giving negative internal energy or an
unrepresentable bulk or thermal speed is rejected. The elastic bath keeps its
inventory; ionization depletes its own stock. Detailed balance with large
marker weights is not validated.

## Cell-local electron–ion recombination

```julia
st = IonizingElectrostaticPIC(g, species;
    neutral_inventory = 4.0, cross_section = 10.0, E_iz = 0.125, rng = Xoshiro(42),
    recombination = (rate = 0.3, weight = 1.0, rng = Xoshiro(27)))
```

`rate` is a rate coefficient (volume per particle per time). In the common
weight mode every charged marker must have weight `weight`. After drift and
optional elastic scattering, ions are binned by periodic floor cell and electrons are
visited in stored order. With `N_i` unpaired ions in an electron's cell:

```text
P = -expm1(-dt * rate * weight * N_i / cell_volume)
```

An accepted draw picks one ion uniformly; both markers are removed before
ionization runs on the survivors. Each ion reacts at most once per step;
removed ids stay reserved. The solver retains a private copy of each
population’s accepted ID order. A live marker cannot take a retired
ID, even if that replacement leaves all surviving IDs distinct.
Restore reconstructs both copies after checking the file’s full ID
history.

For variable weights use
`recombination = (rate = 0.3, policy = :unequal_weight, rng = Xoshiro(27))`.
The pair hazard is `rate*max(w_e, w_i)/cell_volume`; the electron's
acceptance uses the summed hazards and the ion is chosen in proportion to its
pair hazard. Each sign loses `W = min(w_e, w_i)`. For a particular pair, the
expected consumption rate tends to `rate*w_e*w_i/cell_volume` as the step
duration tends to zero. A zero residual retires the id; a
positive residual keeps the id, position and velocity. An unrepresentable
residual rejects the step.

A pair consuming `W` puts momentum `W*(m_e*v_e + m_i*v_i)` and the matching
center-of-mass kinetic energy into a neutral product stock; the relative
kinetic energy and `W*E_iz` go to radiation (zero net photon momentum).
Charge is redeposited and the field refreshed after the removal;
`recombination.last.field_work` records that field-energy change.
`recombination.total` accumulates the receipts and `recombination.products`
reports the stock.

### Ballistic neutral products

Add `neutral_transport = :ballistic` to the unequal-weight configuration to
keep product trajectories. Each product starts at the pair's mass-weighted
center (in the image of their common cell) with velocity
`(m_e*v_e + m_i*v_i)/(m_e + m_i)` and weight `W`, appearing at the end of the
accepted step. Products then move freely and wrap periodically; their phase
uses the exact sum of accepted step durations.
`electrostatic_diagnostics(st, species).recombination.products.transport`
returns the elapsed time and each product’s source IDs, birth step, birth
time, weight, position and velocity. The exact age of a product is
`transport.elapsed - product.birth_elapsed`.

### Reuse ballistic products for ionization

With ballistic recombination and `neutral_inventory = 0`, `reuse_products`
makes the products the ionization targets. A product becomes available on
the step after its birth and can supply several pairs until its weight is
spent. The electrons react in stored order, and each takes its weight from its
product at once, so that later electrons of the same step find only the rest.
An electron that is heavier than the rest of the product it draws rejects the
step. Equal weights of all particles avoid this.

For example, three unit-weight electrons can encounter a single product of
weight two. If the first two react, the third sees zero density from that
product.
The same order applies to all three reuse policies, including exposure
along the product's path.

- `reuse_products = true`: products are mixed uniformly over the box.
- `reuse_products = :cell_local`: products are propagated to the source time
  and binned by cell; each primary sees only donors in its own cell, with
  density `weight / cell volume`. A cell with no donor costs no draw.
- `reuse_products = :ballistic_residence` uses the [time spent in each
  cell](#integrate-ballistic-donor-residence).

`neutral_product_reuse` in the diagnostics reports the ionized weight, the
latest and cumulative frame work and, for the non-default modes, the policy.

### Integrate ballistic donor residence

`reuse_products = :ballistic_residence` with a positive integer
`residence_budget` integrates the time-dependent donor density over the step
instead of sampling it at one instant. Each surviving primary's post-drift
position and pre-cooling velocity are held fixed while donor trajectories are
followed through the exact cell crossings of the step (cell width
`Q(L[d])/n[d]`). An exponential clock sets each primary's reaction threshold
in its cumulative hazard, and the donor is drawn from the instantaneous
hazards at the crossing time. For disjoint exposures `A₁` then `A₂`, the
reaction probabilities are `1 - exp(-A₁)` and `exp(-A₁)(1 - exp(-A₂))`.
`residence_budget` bounds the donor intervals visited per batch. Charged
trajectories are not co-evolved with the reaction inside the step.

## Work, momentum and transaction

`electrostatic_diagnostics(st, species)` adds to the electrostatic result:

| Key | Meaning |
|---|---|
| `last_ionization`, `total_ionization` | event count and exact sums, including `binding` (= debit × `E_iz`), `kinetic_loss` (primary loss in the target frame), `recoil` (primary momentum given to the target), `birth_phase_energy`, `birth_phase_momentum`, `field_rounding` |
| `neutral_remaining`, `nextid` | remaining stock and id high-water mark |
| `neutral_motion` | moving single target: stock mass, momentum, energy, debits and `bath_work = U·recoil` |
| `neutral_stream_stock` | streams: per-stream weight, stock moments, velocity-spread energy, debits and `bath_work` |
| `neutral_cell_stock` | D1–3 cells with exact cell volume, per-cell weight and drift, stock moments, per-cell debits and signed `bath_work` |
| `neutral_cell_baths` | D1–3 cells with per-cell Maxwellian moments, sampling parameters and target withdrawals |
| `neutral_bath` | Maxwellian bath: weight, mass, momentum, energy, bulk velocity, thermal speed, thermal energy, temperature `2Θ/(3W)`, debits, `bath_work`, `primary_lab_loss` |
| `impact_recoil` | finite-mass receipts (above) |
| `neutral_elastic` | energy and momentum given to the elastic bath; `drift_work`, `bath_frame_energy`, and for the recoiling bath its state |
| `recombination` | `last`, `total`, `products` (and `products.transport`) |
| `neutral_product_reuse` | reuse receipts |

The primary's lab-frame loss is `kinetic_loss + bath_work` (Galilean
identity); it can be negative for a moving target. `field_rounding` is the
Poisson energy change from redepositing newborn pairs. The ordinary
electrostatic energy error is not subtracted from reaction work.

For a primary of weight `w` changing from `a` to `b` in a target moving
at `U`, the recoil is `m_e w (a - b)` and the frame work is its dot
product with `U`. Subtracting that work from `m_e w (|a|² - |b|²)/2`
gives the kinetic loss in the target frame. For stored velocities the
solver sums the binary products exactly and applies the common electron
mass once per batch. Recombined atoms can have rational velocities between
adjacent floats. Their cooling and the checkpoint replay use rational sums.

All particles, fields, clocks, ids, receipts and RNG states are staged
privately and published together. Any expected arithmetic, birth, id or
depletion error leaves the previous state and RNG unchanged. Drive all steps
through this wrapper; a direct inner step bypasses the source.

This rollback guarantee applies to `step!` on `IonizingElectrostaticPIC`.
The standalone `ionize_mcc!` and `collide_neutral_mcc!` require nonzero
rates, binding energies, temperatures and drift components to remain
nonzero after conversion to particle precision.
The standalone `ionize_mcc!` samples the caller's RNG before it knows the
required ID range. Exhaustion leaves the particles and ID counters unchanged
but may consume draws. For retry with the same draws, pass a copy of an
explicit RNG such as `Xoshiro` and keep the advanced copy only on success.

Every step also checks that the bound seed IDs are unique. With an ID set,
[this check](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/50443738618)
took 4.2% to 6.3% of a birth-free step at 10⁴ to 10⁶ markers per population,
and the 10⁶-marker step allocated 74 MB. Seeds in increasing order in each
population are now merged without a set, which
[takes 0.7% to 1.8%](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/50445112495).
Other orders still use a set, so give populations increasing IDs.

## Restart

`save_checkpoint` / `load_checkpoint!` and `archive_run` / `load_archive!`
use integrator `:ionizing_espic`. Construct the destination with the same
grid, charges, masses and source settings; particle counts may differ. Each
restore checks the saved policy and configuration, rebuilds stock debits from
the birth history, replays the latest birth batch (cooling, recoil, newborn
back-priming and the RNG draws where recorded) and resumes the saved RNG
streams.

The ionization checkpoint requires the same Julia version, machine
word size, architecture and operating-system kernel as the writer.
Both readers check this before replacing the destination. In particular,
a different Julia patch release cannot continue the saved Xoshiro
streams through this interface.

For legacy batches without primary IDs or sampled witnesses, the latest
newborns must match surviving primaries in order, with the same positions
and weights. With exactly one birth the recorded recoil and the candidate's
closing velocity determine its incoming velocity. At least one matching row
must admit that velocity at grid precision, exceed the energy threshold at
a positive cross section and reproduce the cooling and kinetic loss.
For several births, a partial removal can record the incident velocity.
An exactly zero kinetic loss also fixes all incident velocities at their
closing values. Every weight is positive and each component cools toward
its target. This includes zero binding and positive binding that leaves
the stored velocities unchanged. In either case the recorded collision
needs a positive probability at the opening stock and saved interval.
For velocity streams the selected target must also have a reachable
scalar draw among the opening hazards. A scalar batch with several
births has no rate or depth tag, so the reader allows either the
historical or current rounding rule near underflow.
For several cold births with positive kinetic loss, the reader takes
all surviving primaries at a birth position with the corresponding
weight. This includes ambiguous matches at coincident sites. Let
`M, P, K` be their closing mass, momentum and kinetic energy. Adding
back the recorded recoil `R`, target-frame loss `L` and signed frame
work `W` must give `|P + R|² ≤ 2 M (K + L + W)`. Equality fixes a
common incident velocity `(P + R)/M` at grid precision. The reader
then checks the reaction probability and cooling at that velocity.
Each candidate whose velocity changed must account for a birth.
With positive incident variance, the closing velocity `v` still lies
between the incoming velocity `v + δ` and target `U` in each component.
The loss per mass is `|δ|²/2 + (v − U)⋅δ`. Each term of the dot product
is nonnegative. A recoil component must have a possible sign, and if
all candidate velocities lie beyond all the selected targets in that
direction, even the smallest gap times the absolute recoil must come
out of the energy budget. What remains must cover at least `|R|²/(2m)`
for reacting mass `m`. Equality fixes every reacting change at `R/m`
and every loss per mass at `L/m`, so the reader can replay each match.
Reused products record the cooled primary velocities individually.
Identical rows cannot be distinguished further. Earlier batches have moved.
For earlier finite-mass impacts, the momentum of the primaries must
fit their energy after subtracting consumed targets. The total incident
momentum must fit the center-of-mass energy after subtracting binding
and available relative energy. The outgoing momentum must fit the
recorded outgoing kinetic energy. Each test uses the exact inequality
`|P|² ≤ 2 M K` with the corresponding mass and energy.

The relative energy also constrains the joint velocities. Write `a, b`
for the total incident primary and target masses, `K, H` for their
kinetic energies and `P, U` for their momenta. With `E` the available
energy plus binding, expanding the squared relative velocity gives
`J = b K + a H − (a+b) E`. This is `ab` times the weighted mean of the
velocity dot products. Removing the means and applying Cauchy gives
`(J − P⋅U)² ≤ (2aK − |P|²)(2bH − |U|²)`. The outgoing primary must
satisfy the same check with its own moments and `J − b W`, where `W`
is the recorded target work. One impact has zero primary variance
before and after scattering.

The two mode energies and the assembled lab energy have separate
rounding bounds. With `q = eps(T)` and `η = nextfloat(zero(T))`, a
component `x` rounds with absolute error at most `max(q|x|, η)/2`.
Its square changes by at most `2q x² + η²/q`, including subnormal
velocities. For mass `M` and energy `K` this bounds the energy change
by `2q K + 3M η²/(2q)`. Only the last rounding changes lab momentum,
so its squared change cannot exceed `M (2q² K + 3M η²)/4`.

The earlier mean impact energy must lie within the range of energies
with positive cross section. When all pairs have one common relative
velocity, the table must be positive at that exact energy. This occurs
when the variance of their velocity difference vanishes, even if
neither the targets nor the primaries share one velocity.
For a single earlier cooling event without finite-mass recoil, the
loss `L`, momentum change `R` and primary mass `M` also give a lower
bound on the incident target-frame energy. With `D = |R|²/M > 0` it
is `(L + D/2)²/(2D)`, by Cauchy applied to the incoming relative
velocity and its change. A positive loss requires nonzero recoil for
one such primary. A table ending below this bound cannot explain
the recorded birth.

The earlier recoil and work must also fit the kinetic loss in the target
frame. If a primary cools from `v` to `v′` toward the stored target velocity
`U`, then `|v−v′|² ≤ |v−U|² − |v′−U|²`. The reader uses this bound on the
sum of squared changes to check the total recoil and its covariance with
the target velocity. For a single target velocity the work must equal
`U ⋅ recoil`. The finite-mass impact model instead reconstructs the
outgoing primary and the two newborns separately from the aggregate
moments. The carried newborns must satisfy the momentum bound after
priming. Field work must be dyadic and vanish on a grid without nonzero
derivative modes. With no active derivative on an axis, back-priming
leaves the newborn momentum on that axis unchanged. With no active
axes, its kinetic energy is unchanged as well. For reused neutral
products these checks use the represented velocity of the newborns,
including the rounding from the exact product velocity.

For this cooling rule the kinetic loss cannot exceed 16 times the
binding debit. This loose bound detects impossible histories. To see
why, write `r = E_iz / K*` and let `s` denote the velocity scale. For the
exact target-frame rule, `1−s = 1−sqrt(1−r) ≤ r`. For the stationary
shortcut let `a` be its represented squared speed ratio. Rounding
`1−a` and taking its square root gives `1−s ≤ 2a`, since 1 is itself a
rounding candidate and the square root rounds no lower than its input.
When this changes the scale, `a ≥ eps(T)/4` and `a ≤ 2r`. The latter
allows a factor of two for the rounded ratio squared. The three-component
norm uses binary scaling and the shortcut requires a positive lower
bound on squared speed. Even the smallest possible binding speed,
`sqrt(2 * nextfloat(0) / floatmax(T))`, spans over 2,000 subnormal
spacings in either precision. The final component rounding can at most
double each change, since the incoming velocity is a rounding candidate.
Hence each change is bounded by `8r` times the incoming relative component
and the loss by `16r K*`. The solver still checks and records actual
represented losses.

The source clock may use unequal intervals. The saved last interval must
reach the represented time from a possible earlier clock, allowing at least
`2floatmin(T)` for every preceding step. A large final interval can still
round away the preceding time. For a fed or exhausted Maxwellian bath
the saved opening time must meet this bound itself. The cold cell
reservoir also retains exact elapsed times. They must lie on the grid
of representable duration sums. The first interval fixes its exact
elapsed time, and a two-interval total must split into two resolved
durations with the saved rounded sum. Longer histories have a cumulative
rounding bound because the earlier individual steps are absent.

One seed electron permits at most `2^k - 1` births in `k` steps. Without
recombination, the earlier weights must also admit a partition into ordered
batches of distinct primaries. Each new electron becomes eligible in the
next batch. The unequal-weight recombination record supplies the actual
steps. Its replay applies each removal and surviving weight before matching
that step's ordered births. For a partial removal in the latest
interval the surviving ion retains its velocity. A surviving electron
can change velocity only by cooling at a compatible later ionization.
These changes must match distinct births in order. For a single birth
in a cold reservoir the inferred incoming velocity must also agree
with any recorded removal, even if the saved velocity appears unchanged.
If every primary survived a partial removal, or those with changed
velocities account for the whole batch, the reader checks both the
aggregate recoil and the lab-frame kinetic loss directly from the
recorded velocities and surviving weights.
[Cold batch controls](../benchmark/measurements/reaction_growth_2026_12_28/thermal/cold/README.md)
exercise both eligibility and aggregate recoil.
The opening stock, target law and saved interval must give a positive
represented event probability. Replay takes no new random draw.
[The single-birth controls](../benchmark/measurements/recombination_replay_2026_12_28/README.md#checking-a-single-primary)
cover both a vanishing probability and equal energy losses with
different recoils. With ballistic
products the stored collision positions must also agree with the
survivors. Within each step the removal events must
follow the electron storage order, which compaction preserves. The
order matters because it determines the order of atoms available to
future ionization. With common weights the solver also checks each
population's survivors on entry and on restart. Seeds can start with
unsorted IDs. Every surviving seed must precede the surviving births,
whose IDs increase in append order. [Reversing two rows](../benchmark/measurements/reaction_order_2026_12_27/README.md)
changed which electron recombined on the next step.
The common-weight file gives only the last removal count and the full
ordered list. The reader works backward through the longest permissible
suffixes of that list. It checks that each ID already existed when
removed and enough electrons survived to produce the remaining births.
[Exhaustive forward enumeration](../benchmark/measurements/ionization_history_2026_12_27/ordering.jl)
agreed on 68,384 small histories. These checks constrain counts and weight order.
They cannot reconstruct missing past positions or draws.

In the last step each recorded removal must have had positive
probability after rounding. The reader walks the reactions backwards.
It restores the full ion weight on each turn, even if a smaller residual
survived. The hazard sums `max(w_e, w_i)` over eligible partners in
one cell. When a collision position is missing, the reader allows the
most favorable cell for that removal. Ions with known positions in
different cells cannot all contribute to the same draw.

The unequal-weight record preserves electron order. A ballistic origin
or a partially surviving parent also fixes the collision cell. An
untouched electron that preceded such a collision had the corresponding
ion available. It must have had a chance to escape. The check excludes
newborns and ions already paired on that turn. For earlier ballistic
removals the exact intervals and the other collision cells of that
batch still constrain the hazard. Untouched ions have no earlier
position record. These checks bound probabilities without reconstructing
missing random draws.

Unequal-weight recombination chooses an ion with a uniform 64-bit
integer. When all opening ion cells can be recovered, the reader checks
that each chosen interval of cumulative hazard contains a multiple of
`2^-64` after normalization. It follows the original ion order and
moves the last available ion into the selected slot after each hit.
A surviving parent or a ballistic origin fixes the reaction cell.
Earlier positions of untouched ions and some fully removed pairs without
ballistic transport are unknown. The reader skips this partition check
when that information is absent.

An unreacted primary keeps its incident velocity. For a cold gas or
velocity quadrature the reader uses the stock at the start of the
latest batch to check the probability at each closing primary velocity.
When that probability rounds to one, the primary must account for a
birth at its position and weight. Each such primary needs a separate
pair in storage order. A cooled primary can fall below threshold, so
this check gives a lower bound on the required births. When a file
admits both a rounded and an exact subnormal rate, the reader requires
a birth only if both rates force it.

The [ordered assignment](../benchmark/measurements/reaction_growth_2026_12_28/probability/survivors/forced/ordered/README.md)
must account for every birth, every certain hit and every known
velocity change after partial recombination at once. If coincident
primaries leave the assignment ambiguous, the reader keeps the
possible lengths of the matched birth sequence. It still cannot
reconstruct unrecorded incident velocities or draws.

For each homogeneous or cell-local product birth the reader checks
the combined probability at the recorded step duration. If the chosen
donor alone does not establish a positive probability, the reader sums
the hazards of the eligible donors before rounding. A positive hazard
can still describe a donor too unlikely to be selected by a scalar
Xoshiro draw. The reader checks that the donor's share of the cumulative
hazard contains a multiple of `2^(-precision(T))`, including the lower
edge and excluding the upper edge. This is a test of whether a draw
exists. The file does not retain the draw itself. Ballistic residence
retains both the clock draw and any competing donor draw. Each must
be an unsigned multiple of the same spacing in `[0,1)`.
At each possible assignment of births to primaries, the reader subtracts
only the product weights already used by earlier primaries. A surviving
electron may skip its turn only if it could escape with that stock. An
atom spent later still contributes to its hazard. For ballistic residence
the reader tests the largest possible clock draw. Repeated positions and
weights can admit several assignments, so the reader keeps every reachable
birth count when the earliest assignment fails. Products formed during
the step become available on the following step.

For [ballistic residence](../benchmark/measurements/reaction_growth_2026_12_28/residence/README.md)
the interval budget applies whenever older
stock, a surviving primary and an active cross section are present.
This includes steps with no births. For a run of equal steps with
unchanged donors, the reader counts exact face crossings strictly
inside each step. A corner or edge hit counts once per donor.
Separate donors contribute separately even when they cross together.

The reader groups repeated crossings by their fractional displacement
per step. It checks whether enough of them can fall in the same step
to exceed the budget, including late in a compressed run. It bounds
the possible step numbers and face counts with integer arithmetic.
For short runs or many unrelated crossing patterns it can instead
advance to each possible change of count. This can take time linear
in the run length, without storing a row per step.

For elastic scattering, the reader adds removed electron moments,
cooling loss, recoil and target work back to the surviving primaries.
The resulting electron momentum and energy must obey `|P|² ≤ 2 M K`
on both sides of the latest exchange. Equality holds for one electron.
At equality all electrons must share a single representable velocity.
In a cold gas, a nonzero exchange then requires a positive collision
probability at the incident velocity. A comoving beam has none.
For a recoiling bath with a subnormal density times area, the file
omits the sampler version. The reader accepts a positive probability
under the current law or the earlier laws that rounded the relative
velocity and, initially, the density times area. For an alternate
elastic depth policy, even the smallest normal speed must have given
zero probability under the old law. This check also covers mixed beams.
For a single incident velocity `v` and cold partners with velocity `U`,
the reader checks the outgoing root mean square distance from the
centre of mass against `m_n |v − U| / (m_p + m_n)`. Unscattered
electrons also lie on this sphere. The absolute tolerance
`128eps(T) * max(maximum(abs, v), maximum(abs, U), floatmin(T))`
allows for rounding in the lab frame, including earlier files.
Both checks apply when a recoiling bath opened the step cold.
Elastic exchanges are sums of products of binary marker values.
These checks cannot recover the individual elastic draws.

The latest field work must leave a nonnegative field energy before the
birth deposit. If every recorded recombination occurred on the last step,
the cumulative removal work must equal that step's work.

Both file writers and readers redeposit the closing populations and solve
Poisson in private work arrays. The saved density must match exactly. An
electric component with no nonzero derivative modes must vanish. For other
components the allowed maximum difference between FFT plans is
`256eps(T) * max(maximum(abs, E_replay[d]), (maximum(ne) - minimum(ne)) / k_min[d])`,
where `k_min[d] = 2π / L[d]`. This scale accounts for cancellation in the
transform and the largest component of the Poisson multiplier. Restore
copies the original field values verbatim.

Each file operation performs one deposition and field solve for the
closing state. If the latest step has births, a second solve omits the
newborn pairs and checks the recorded field work. If ballistic products
formed on that step, an additional solve restores both parents at their
recorded positions with their pre-removal weights. It inserts deleted
particles in the original seed and birth order. This also verifies
the removal work when a surviving electron later ionized a neutral.
Without stored parent positions the pre-removal solve is unavailable.

For each source operation, identical charge densities before and after
the operation imply zero work. Otherwise let `K` be the closing energy
minus the recorded work for that operation, `J` the energy of its
replayed opening field and `δ_d` the component tolerance above.
The reverse triangle inequality gives the required bound
`(√K − √J)² ≤ prod(g.dx) * prod(g.n) * sum(δ_d²) / 2`.

| Schema | `source_policy` | Source |
|---:|---|---|
| 1 | `:cold_post_drift_backprime` | stationary target |
| 1 | `:cold_exact_subnormal_depth_post_drift_backprime` | one stationary-target birth with zero probability under the earlier rounded norm and product |
| 2 | `:moving_cold_post_drift_backprime` | moving target |
| 1, 2 | `:cold_exact_subnormal_rate_post_drift_backprime` | cold target, one birth using an unrounded subnormal density times area |
| 3 | `:neutral_quadrature_post_drift_backprime` | streams |
| 4 | `:cold_elastic_then_ionization_post_drift` | prescribed elastic + nested ionization record |
| 5 | `:recoiling_elastic_then_ionization_post_drift` | recoiling elastic + nested ionization record |
| 4, 5 | `:elastic_exact_subnormal_depth_then_ionization_post_drift` | historical cold elastic exchange using a rounded velocity difference before squaring |
| 4, 5 | `:elastic_exact_relative_depth_then_ionization_post_drift` | cold elastic exchange using the exact difference of the represented velocities for a collision impossible with the rounded norm and product |
| 6 | `:tabulated_cold_post_drift_backprime` | table, stationary |
| 7 | `:tabulated_moving_cold_post_drift_backprime` | table, moving |
| 8 | `:tabulated_neutral_quadrature_post_drift_backprime` | table, streams |
| 9 | `:cell_recombination_before_ionization_post_drift` | common-weight recombination |
| 10 | `:cell_partial_recombination_before_ionization_post_drift` | unequal-weight recombination |
| 11 | `:cell_partial_recombination_with_ballistic_products` | ballistic products |
| 12 | `:ballistic_neutral_product_reuse_v2` | `reuse_products = true` |
| 13 | `:cell_local_ballistic_neutral_product_reuse_v2` | `:cell_local` |
| 14 | `:ballistic_residence_neutral_product_reuse_v2` | `:ballistic_residence` |
| 15 | `:finite_mass_jacobi_impact_post_drift` | impact recoil, scalar area |
| 15 | `:finite_mass_jacobi_exact_subnormal_rate_post_drift` | impact recoil, latest batch used an unrounded subnormal density times area |
| 16 | `:finite_mass_jacobi_tabulated_impact_post_drift` | impact recoil, table |
| 17 | `:finite_mass_jacobi_stream_impact_post_drift` | impact recoil, streams |
| 18 | `:finite_mass_jacobi_tabulated_stream_impact_post_drift` | impact recoil, streams, table |
| 19 | `:maxwellian_bath_post_drift_backprime` | Maxwellian bath |
| 20 | `:tabulated_maxwellian_bath_post_drift_backprime` | Maxwellian bath, table |
| 21 | `:fed_maxwellian_bath_post_drift_backprime` | fed Maxwellian bath |
| 22 | `:tabulated_fed_maxwellian_bath_post_drift_backprime` | fed Maxwellian bath, table |
| 23 | `:profiled_maxwellian_feed_post_drift_backprime` | Maxwellian bath with scheduled feed |
| 24 | `:tabulated_profiled_maxwellian_feed_post_drift_backprime` | Maxwellian bath with scheduled feed, table |
| 25 | `:cold_cell_stock_post_drift` | prescribed cold D1 cell stock |
| 26 | `:tabulated_cold_cell_stock_post_drift` | prescribed cold D1 cell stock, table |
| 27 | `:cold_cartesian_stock_post_drift` | prescribed cold D2/D3 cell stock |
| 28 | `:tabulated_cold_cartesian_stock_post_drift` | prescribed cold D2/D3 cell stock, table |
| 35–40 | `:maxwellian_bath_post_reaction_residence_exhaust_v2` | corresponding Maxwellian schemas 19–24 with exhaust |
| 41–44 | `:cold_cell_stock_post_reaction_residence_exhaust_v2` | corresponding cell-stock schemas 25–28 with exhaust |
| 45–48 | `:cold_cell_stock_supplied_before_post_drift_ionization_v1` | corresponding cell-stock schemas 25–28 with supply only |
| 45–48 | `:cold_cell_stock_supplied_before_post_drift_ionization_v2` | corresponding cell-stock schemas 25–28 with supply and exhaust |
| 49–52 | `:cold_cell_stock_periodic_overlap_before_sources_v2` | corresponding cell-stock schemas 25–28 with periodic transport and optional supply and exhaust |
| 53–56 | `:cell_maxwellian_bath_post_drift_backprime_v1` | independent cell Maxwellians, D1 scalar/table then D2/D3 scalar/table |
| 57–60 | `:ballistic_moment_cell_maxwellian_transport_before_reaction_v2` | the same cell Maxwellians with periodic moment transport |
| 19–24, 35–40, 53–60 | `:maxwellian_resolved_thermal_drift_v1` | at least one Maxwellian sample changed under fused evaluation of a nearly cancelling drift |

For a normal relative speed, rounding the norm or a partial product can
move the optical depth across half the smallest positive subnormal.
A zero uniform draw distinguishes these outcomes. For stationary scalar
ionization and elastic scattering the sampler resolves the comparison
using the squared velocity components and the full product for ambiguous
small draws. Elastic scattering takes the difference of the represented
particle and partner velocities before squaring, without rounding the
difference first. When a birth or elastic exchange required this change, the
corresponding policy identifies the law on replay. Earlier files keep
their previous positive-probability check. Earlier readers will reject
files with a new depth policy. A positive step uses the current
velocity difference. A restore or zero interval preserves the saved
convention, including the earlier rounded-difference policy.

Schema 15 records which rate the latest batch used. Schemas 1 and 2
also record it when the latest batch has exactly one birth, so the
reader can reconstruct the primary's incident velocity and check that
its collision probability was positive. Earlier files use the rounded
rate for this check. For example, in units of the smallest positive
subnormal, a rate of `3/4` rounded to one before multiplication by
`speed * dt = 5/8` gives a positive depth. Retaining the rate through
that multiplication gives `15/32`, which rounds to zero. After restart
new batches retain the exact density times area whenever rounding it
to a subnormal number would lose digits.

The `_v2` policies of schemas 12–14 let the electrons of a step
[use up a product one after another](#reuse-ballistic-products-for-ionization).
Files of the earlier policies, where they all saw its opening weight, are
rejected. The other `_v2` policies use [rounded transfers](#bounded-exact-stock).
A file saved with the matching `_v1` policy holds unrounded stock and is rejected
before the destination changes. Supply without exhaust or transport never
rounds and keeps its `_v1` policy.

Elastic (4, 5) and recombination (9–14) records wrap the applicable
ionization record. Schemas 15–24 and 35–40 store the RNG state at the opening of the
latest active batch and replay its primary selection and direction or target
draws, including batches with zero births; older batches keep aggregate
receipts. Maxwellian restore requires nonnegative thermal energy before and
after the latest batch. The fed schemas verify the preceding source time
against the carried interval, check the latest feed receipt and reconstruct
the accepted neutral moments before restoring the phase. Exhaust schemas
also bind the frequency and residence rule, replay target draws against
the earlier cumulative removal, and recompute the latest removal from the
post-reaction bath and saved clock. At step two, the opening time
also permits a complete replay of the first exhaust. For longer
histories the earlier debit must fit the integrated exposure, supplied
mass and reaction debit. The individual earlier intervals are absent.
For total earlier exposure `X` the cumulative drain from supply `S`
cannot exceed `S (1 − exp(−X))`. The reader uses the conservative
rational bound `(2 + X) R ≤ 2 X S` for drain `R` in the bath and
each cold cell. For a transported cell, `S` includes the cells it can
exchange stock with. A zero velocity component keeps the cell index
fixed along that axis.
When initial gas, feed and all earlier sampled targets share one
velocity component, the exhaust must carry that component times its
removed mass exactly.
[Earlier restart controls](../benchmark/measurements/ionization_history_2026_12_27/README.md)
cover both formats. The accepted bath requires positive
mass with nonnegative internal energy, or a balanced empty stock.
The cell-stock restart binds the same ordered cell profile and reconstructs
opening balances from birth target and weight history. It replays the latest
active batch's Xoshiro selection, primary cooling and signed work, including
batches with zero births. Newborn position, donor velocity, and carried phase
are checked against that replay. Cell exhaust also checks the configured
frequency in each cell, the latest accepted clock interval, the cumulative
stock balance, and the drain following the replayed reaction. The saved
opening stock and cumulative withdrawals support variable-step continuation.
The record retains the latest drain interval and aggregate withdrawals from
earlier intervals. At step two, restore checks the first translation, supply,
reactions and drain from the known opening clock. For longer histories it
bounds earlier drains by the integrated exposure and supply. Without
transport it also checks the minimum drain from unconsumed initial stock. The supplied schemas also bind the cell rates and
recompute the latest and cumulative additions from the exact source clock.
They reconstruct the stock after the latest addition and use it to replay
the reaction followed by any drain. Transport saves the stock before the
latest translation, checks its total against the earlier source receipts
and replays the exact overlaps before rebuilding the reaction batch.
When only some velocity components are nonzero, each line or plane
parallel to those moving axes balances independently. Moving stock
between two such regions would change which primaries can react.
Earlier spatial remaps enter the restart through that saved inventory.
For prescribed stock, the [regional source check](../benchmark/measurements/reaction_drift_2026_12_29/modes/sources/README.md)
counts additions, reactions and exhaust through the opening of the
last interval. A later feed or a withdrawal on a disconnected row
cannot affect this opening. With one common drift, only earlier
additions in the same region can raise its maximum inventory above
the initial maximum, apart from rounding. Earlier reactions and
exhaust can lower its minimum by at most the total removed there.
For cold moment transport, each region must balance after accounting
for its own earlier reactions. The bound allows for a rounding
remainder that can accumulate in a carrier in another region. [The two-line comparison](../benchmark/measurements/reaction_growth_2026_12_28/residence/histories/planes/mixing/README.md)
shows why using the extrema of the whole box would be insufficient.
Independent Maxwellian cells instead retain the sampled cell and target
velocity for each birth. Restore retallies each cell's latest and cumulative
withdrawals from the retained birth weights and checks the remaining moments
before and after the latest reaction against the saved closing inventory.
When the latest step had an active batch, restore replays the cell choices,
target draws, selection, cooling and final Xoshiro state, even with zero births.
The transport schemas also retain the opening moments of the last accepted
interval. Restore checks their global balance against all preceding birth
withdrawals, replays the exact periodic overlaps with the accepted step
duration, and independently checks the closing cell state after ionization.
For stationary cold cells, a second step also checks the first transport
and debit. With no earlier reactions, the same check applies later.
The checkpoint stores independent copies of empty-cell moments so
a shared zero in the live bath survives both serialization formats.
For a cold gas with one common drift and no earlier sources or sinks,
both transport models also check the range of the stock and the sum of
absolute jumps along each moving axis. Overlap averages are convex
combinations of cyclic shifts, so neither the range nor these sums can
grow beyond the rounding allowance. A rounding remainder can change two
cell masses, each of which enters two adjacent jumps. The bound allows
four times the total rounding error.

For each even period, subtract the total mass on even cells from that
on odd cells. A whole-cell shift preserves this sum or reverses its sign,
so a weighted average of shifts cannot increase its magnitude. The same
argument applies when the signs alternate along several even axes at once.
The reader checks every such sum in each independent region. It allows
twice the total rounding error because each rounding remainder can move
mass between cells of opposite signs.

[After earlier local reactions](../benchmark/measurements/reaction_drift_2026_12_29/modes/sources/reactive/README.md)
these bounds still apply with a source allowance. Each periodic
translation preserves the total of an addition or withdrawal.
An earlier change of size w can add at most w to any alternating
sum in magnitude and 2w to the total variation on each axis.
Drift and contrast use the larger of the total additions and
withdrawals plus the rounding bound. A supply integral may have
an odd denominator. For the integer comparisons only, the reader
rounds a copy down and charges the difference to withdrawals.
The exact supply balance uses the original values.

The [clock check](../benchmark/measurements/reaction_growth_2026_12_28/residence/histories/planes/mixing/variation/clock/README.md) also compares
the lost sum of squared masses with the squared distance to the nearest
whole-cell translation. A mixture of translations cannot keep all the
contrast while moving a plateau to the wrong cell. For moment baths,
the rounded clock may leave the cell index ambiguous. In that case the
squared mass bound still applies. Earlier individual translations are
absent from the file.

## Scope

Open source work includes recoil returned to the evolving bath, composition
of the Maxwellian bath with streams, finite-mass recoil or recombination,
and continuous Maxwellian targets for the other source types. Prescribed
cell stock still needs multispeed neutral transport and thermal closure.
Calibrated differential secondary spectra, electromagnetic current,
multirate integration, accelerators and MPI remain open for this solver.
[Paired EMPIC](PAIRED_EMPIC.md) covers electromagnetic injection from a
prescribed external supply.

## Tests

The tests replay individual reactions from the same random numbers and
compare the receipts with independent sums over particles.
[Validation case 49](../validation/49_reaction_statistics/README.md)
checks reaction frequencies, recoil and bulk evolution against statistical
and kinetic references. The [charged CIC study](../benchmark/measurements/charged_ionization_2026_12_28/README.md)
uses the field of both species to test cooling, newborn response and
acceleration across the reaction threshold. The time and mesh estimates
were 1.052 ± 0.058 and 1.958 ± 0.002 on the specified grids. A separate
finite-stock calculation predicted the six first-reaction branches for
8,192 seeds.

- `test/particles/ionization_bounds.jl` compares Float32 and Float64
  sampling with a version forced through exact comparisons. It checks
  selected targets and final RNG states on both sides of a decision,
  the sign of a cooled velocity below the smallest subnormal, and exact
  recoil, work and energy after large terms cancel.
- `test/integrators/ionizing_electrostatic.jl`: gas at rest, moving, in streams
  and with a cross-section table, prescribed and recoiling elastic scattering,
  impact recoil, restarts of schemas 1–8 and 15–18, damaged records and invalid
  arguments.
- `test/integrators/ionizing_es_cell_stock.jl`: a neutral stock in each cell, in
  one to three dimensions, with supply, exhaust and transport.
- `test/integrators/ionizing_es_maxwellian_target.jl`: warm gas in the box or in
  each cell, with feed, exhaust and transport, and the bounded size of the
  stored fractions.
- `test/integrators/ionizing_es_recombination.jl`: recombination with common and
  unequal weights, the path of the atoms that it leaves, their ionization under
  each reuse policy, and restarts of schemas 9–14.

At `c5173975` the focused tests passed for [particle decisions and gas
reactions](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/51874550125/job/160379331033),
[cell stock and Maxwellian baths](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/51874550125/job/160379331005)
and [recombination](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/51874550125/job/160379330882).
The last group includes a damaged donor index that preserves the aggregate
inventory. Both file writers must reject it and leave an existing file
intact.

## Measured step and restart costs

After adding field reconstruction and the single-primary checks, all
[18 ES workloads](../benchmark/measurements/recombination_replay_2026_12_28/README.md#integrated-costs-and-continuation)
still matched the original saved values, diagnostics and following
states. For `atoms`, reading the original checkpoint now allocates
88.65 MB versus 191.27 MB at `1291924a`. The original timing outliers
and paired repeats are in the same study.

[Recombination measurements](../benchmark/measurements/recombination_moments_2026_12_28/README.md) cover six
workloads. For batches of at least 16 events the code accumulates
weighted velocity components and their three dot products exactly,
then combines masses and divides by the neutral mass once per batch.
This preserved every saved value, diagnostic and next state on these
inputs. With ballistic products the whole step allocated 5.35 MB,
down from 15.09 MB. Saving the same historical state allocated
63.68 MB, down from 185.60 MB.

[Three builds](../benchmark/measurements/ionization_history_2026_12_27/README.md#ionization-history-exact-replay-and-migration)
agreed on all 64 case 49 results, the 18 saved states and their
continuations. After serial growth, restart and recombination, each
population was exported over 2, 4 and 8 MPI ranks. Each owner received
the expected IDs and physical marker data. The same test covers both
namespaces of paired EMPIC.

[The December 27 replay](../benchmark/measurements/reaction_history_2026_12_27/README.md)
checks the additional history and field validation, including old files
written with a different FFT plan, and reports the paired costs.
[The follow-up](../benchmark/measurements/reaction_sampling_2026_12_27/README.md)
checks the range of the Maxwellian draw and measures the cost of saving
and restoring 6 and 48 consecutive mixed-weight birth batches.

[The benchmark](../benchmark/ionizing_electrostatic.jl) starts 65,536
Float64 electrons and as many ions in 1,024 periodic cells with `dt = 1/256`.
It uses Xoshiro seeds 1 for particles, 2 for ionization, 3 for elastic
scattering and 4 for recombination. Each revision runs in a separate
process on the same runner with one Julia thread and one FFTW thread.
After one warm step the table reports the median time and smallest
allocation of five full steps. The logs include all samples, setup,
diagnostics, raw save and restore times, file sizes and peak resident
bytes. The peak includes compilation and earlier models in the process.

The earlier `removed` column counts retired electron markers. With
unequal weights a recombination can leave either partner in the
population. The [separate counts](../benchmark/measurements/reaction_models_2026_12_29/counts/README.md)
use the reaction history and both particle inventories. The sixth step
of the unequal-pair example has 722 events, 285 electron retirements
and 440 ion retirements.

The first comparison used Julia 1.13.5, FFTW.jl 1.10.0 and
SpectralOperators.jl 0.1.10. For all 15 compatible models the saved state
and the next step agreed across revisions. Each revision also repeated the
next step from both a raw checkpoint and an archive in a fresh process.
Selected measurements follow. The gas and recombination jobs used an
AMD EPYC 7763 and the cell job an AMD EPYC 9V45.

| Model and job | `b0fee2d3` ms | `fabbc2dd` ms | `b0fee2d3` MB | `fabbc2dd` MB |
|---|---:|---:|---:|---:|
| [No reactions](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/51873581050/job/160376244496) | 15.5 | 15.8 | 0.01 | 0.01 |
| Moving gas | 1,252.6 | 41.6 | 863.13 | 15.38 |
| Streams | 2,287.6 | 47.2 | 1,223.44 | 20.11 |
| Maxwellian bath | 1,595.2 | 55.7 | 910.98 | 31.17 |
| Finite-mass recoil | 572.2 | 211.8 | 538.09 | 134.68 |
| [Transported cell Maxwellians](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/51873581050/job/160376244513) | 1,242.2 | 103.4 | 1,063.63 | 120.77 |
| [Equal-weight recombination](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/51873581050/job/160376244280) | 31.4 | 31.6 | 12.47 | 12.46 |
| Unequal-weight recombination | 2,927.3 | 35.8 | 1,813.51 | 16.79 |

The [three product reuse models](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/51873584054/job/160376252979)
also passed both restart checks at `fabbc2dd`. They require the new
sequential depletion policy, so a comparison with `b0fee2d3` would
change the physical problem.

The [second comparison](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/51874553680)
repeated the baseline on each new runner and included all 18 models.
It added equality checks for every diagnostic after both kinds of
restart and across revisions. All saved values, diagnostics and next
steps agreed. The goals were lower step time and allocation for gas
ionization and cheaper checkpoint writes with product reuse.

| Model and job | `fabbc2dd` ms | `c5173975` ms | `fabbc2dd` MB | `c5173975` MB |
|---|---:|---:|---:|---:|
| [Moving gas](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/51874553680/job/160379341895) | 40.2 | 28.0 | 15.38 | 0.89 |
| Streams | 45.1 | 32.5 | 20.11 | 1.71 |
| Maxwellian bath | 53.4 | 31.5 | 31.15 | 3.68 |
| Finite-mass recoil | 222.3 | 125.8 | 134.84 | 120.41 |
| [Transported cell Maxwellians](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/51874553680/job/160379341589) | 113.6 | 103.8 | 120.81 | 100.87 |
| [Unequal-weight recombination](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/51874553680/job/160379341894) | 21.9 | 24.1 | 16.79 | 16.79 |
| [Cell-local product reuse](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/51874553680/job/160379341943) | 49.9 | 55.9 | 25.64 | 25.78 |
| Ballistic residence | 75.8 | 68.7 | 31.95 | 31.96 |

On the Intel Xeon 6975P-C product reuse runner, one warm raw save with
ballistic residence went from 998.8 ms and 882.49 MB allocated to
558.5 ms and 446.23 MB. The writer now validates the donor history
once per file. The file size stayed at 9,248,442 bytes. Costs vary with
history length. Over the five measured steps at `c5173975`, allocation
for this model rose from 31.96 to 98.38 MB. Several recombination and
reuse step medians rose in this run. These short samples do not establish
long-run performance or an improvement for every model.

### Common-weight identifier validation

A dense bitmap checks uniqueness when the highest possible identifier
fits in 32 bits of storage per entry of the longest checked population.
Sparse identifiers use a set. Both paths check the full identifier range
and the applicable surviving and retired populations. In the
[65,536-marker comparison](../benchmark/measurements/reaction_identifiers_2026_12_28/README.md)
against `93308e46`, minimum step allocation fell from 6.17 to 3.04 MB.
The median of 31 diagnostic calls fell from 4.89 to 2.05 ms. The raw
files, diagnostics and continuation still matched exactly.
