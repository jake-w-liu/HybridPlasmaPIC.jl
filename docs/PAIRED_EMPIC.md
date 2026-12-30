# Periodic electromagnetic pair source

`PairedEMPICStepper` grows two mobile, Vector-backed full electromagnetic PIC
populations in a serial periodic Fourier grid of dimension 1–3. The first
population has negative charge and the second has the equal opposite charge.
Their masses may differ. This source prescribes a finite external reservoir
with uniform positions over the domain and a common Cartesian injection velocity.
Every nonzero velocity component must remain nonzero at grid precision.
It models particle supply without impact-ionization chemistry, binding-energy
loss or neutral transport.

```julia
g = FourierGrid((8,), (1.0,))
electrons = ParticleSet{1,Float64}(0; q=-1, m=1)
ions = ParticleSet{1,Float64}(0; q=1, m=25)
species = [electrons, ions]
st = PairedEMPICStepper(g, species; pair_rate=40, pair_capacity=500,
    pair_weight=0.01, velocity=(0.1, 0, 0), seed=7, n_sub=2,
    birth_limit=16, c=1)
init!(st)
step!(st, 0.05)
report = electromagnetic_diagnostics(st).source
```

The default `id_namespace=:shared` requires positive globally unique initial
IDs. Each new pair receives consecutive IDs above the initial maximum. With
`id_namespace=:per_species`, positive IDs must be unique within a population.
Each population counts from its own maximum and a particle is identified by
its species and ID together. The constructor checks that the entire supply
fits in each namespace. Both members receive the same positive macroweight
and `birth_tag`. Philox uses the negative species ID and each Cartesian
direction to draw the pair's common position. A rejected
step leaves the same IDs and coordinates available on retry. The wrapper
owns the inner collection and its particle phase. Supply optional starting
electric and magnetic fields through `st.inner` before initialization.
After `init!` treat the physical fields as read-only. The wrapper checks
them before reporting diagnostics, stepping (even by zero) or writing
a file. An intact restart can still replace damaged live fields.

## Accepted time and charge

`pair_rate` is a total pair count per unit time over the domain. At a completed
macro boundary with represented time `t`, the cumulative born count is
`min(pair_capacity, floor(pair_rate*t))`. The calculation uses the exact
rational values of the represented rate and public clock. That clock follows
the native represented fast-step sequence. A macro step crossing several
deadlines places the whole batch at its closing endpoint, subject to
`birth_limit`. A zero duration preserves the source phase. Variable macro
durations use the fixed declared `n_sub` and the synchronous native kick policy.

Birth supplies equal opposite charge and current at its prescribed full-time
phase. Signed nodal stencil contributions are summed before rounding throughout
this model, so adding a colocated pair changes neither the represented accepted
charge density nor its DC correction. The completed trajectory current belongs
to the elapsed interval. Newborns begin trajectories and contribute interval
current on the next accepted step.

On that first drift, two large opposite species currents can cancel and
erase a smaller current from the existing plasma. For each component at
each node, the stepper compares the deposited current with the sum of
absolute midpoint contributions over both populations. If its magnitude
is at most `sqrt(eps(T))` times this nonzero sum, the stepper recomputes
that component from both populations together. It accumulates the exact
products of represented charges, weights, velocities and stencil weights,
then divides by the cell volume and rounds once. This check precedes the
Fourier continuity correction and also covers cancellations within a
population. Dense stencils also use a [visit count](../benchmark/measurements/dense_reaction_2026_12_28/README.md)
to detect an accumulation of rounding errors that exceeds the relative
screen. Ordinary components retain the native accumulation order.
The [shared midpoint deposit](../benchmark/measurements/midpoint_current_2026_12_27/README.md)
checks both populations during the same pass as the ordinary current.
The screen does not guarantee correct rounding of every current.

The wrapper reconstructs closing integer-time magnetic field from the carried
magnetic half phase and closing electric field. It then backward-primes each
newborn's prescribed full-time velocity by half of the last fast interval. This
puts new and existing particles on the same stored velocity phase, including
when the next macro duration changes. Diagnostics report the exact cumulative
supplied macroweight per species, lab-frame kinetic energy and momentum, plus
the latest signed kinetic and momentum differences caused by converting the
newborns to the carried phase. Those phase differences are separate from
physical reservoir transfers.

Before returning diagnostics or accepting another step, the solver reconstructs
the latest batch in scratch storage from the accepted fields and source clock.
It checks the count, positions, carried velocities and signed transfer. A
changed receipt or newborn row cannot be reported or replaced by another step.
Earlier batches have already moved and are outside this reconstruction.
Their count must still fit the number of earlier macro steps times the
per-step limit. The opening time must allow all earlier fast additions
from zero, each at least `2floatmin(T)` and strictly advancing the clock.
This [lower bound](../benchmark/measurements/reaction_order_2026_12_27/README.md)
applies even when a large final step rounds away the opening time.
At the second step the stored opening must also be reachable from zero
by dividing a single represented request into the fixed number of fast
steps and adding each fast duration in grid precision. Rounding can skip
a clock value even between adjacent requests. Earlier individual durations
are absent in longer histories.

## Restart and qualification

Raw checkpoints and checksummed archives write paired EMPIC schema 2. Restore
requires matching source configuration, initial marker metadata and native
collection axes, shape and subcycles. It checks the accepted clock and ID
sequence, re-deposits signed endpoint charge, and replays the latest
batch's positions, carried velocities and phase receipt from the saved fields.
At initialization and each accepted endpoint the solver records a
SHA-256 digest of the three components each of `E`, `B` and `J`, followed by
`rho_n` and `rho_np1`. The digest covers the stored bits of these eleven
arrays in Julia's native order, including signed zeros. It also covers
steps with no births, when replaying the latest batch cannot detect a
field change. [Measurements and restart checks](../benchmark/measurements/paired_field_history_2026_12_27/README.md)
cover both file formats.

Schema 1 has no field digest. Its reader applies the clock, particle,
density and birth checks above and starts tracking field values at import.
It cannot recover missing evidence of an earlier edit. The digest detects
changes relative to a saved value. It cannot establish Gauss's law or
detect edits that also replace the digest.

The [midpoint current comparison](../benchmark/measurements/paired_current_2026_12_27/README.md)
checks files written before the cancellation repair. Both schemas keep
their accepted physical fields and particle phases on import. The next
interval uses the corrected current calculation, so trajectories that
encounter severe cancellation can differ from the earlier solver.

For a fresh restart destination, construct with the initial inventory and use
`load_checkpoint!(st, path)` or `load_archive!(st, path)`. Archive metadata's
`rng_seed` is provenance. The source uses its saved `seed` for continuation.

The source uses finite energy and momentum transfers with an external
reservoir and the native explicit nonrelativistic mover. Runtime qualification
requires independent represented charge/current cancellation checks with
preexisting charge, endpoint priming in nonzero electric and magnetic fields,
variable-step and capacity-boundary cases, and raw/archive continuation and
rollback checks. Multirate particle schedules, collisions, moving or reacting
donors, nonperiodic boundaries and device/distributed operation are outside
this intersection.

The [serial tests](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/51877426649/job/160388581408)
at `0a756ff0` and the [paired benchmark](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/51877429284/job/160388590543)
cover the earlier replay implementation. The benchmark compared both
restart formats in fresh processes on a line, plane and box. See the
[December audit](DECEMBER_26_AUDIT.md#paired-step-and-restart-costs)
for step costs and the limits of this evidence.
