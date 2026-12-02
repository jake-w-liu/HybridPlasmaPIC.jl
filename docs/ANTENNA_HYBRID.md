# Accounted magnetic antenna in a periodic hybrid simulation

`AntennaHybridStepper` advances kinetic ions and evolving scalar electron
pressure on a CPU Float32 or Float64 `FourierGrid`. It owns a detached copy of a fixed spatial
profile `E_ant`, supplied in the simulation's electric field units. This is the
prescribed Faraday drive from `apply_antenna!`, with an external work account.

```julia
using HybridPlasmaPIC

g = FourierGrid((16,), (2π,))
ions = ParticleSet{1,Float64}(32)
load_lattice!(ions, (0.0,), g.L, (32,))
set_density_weight!(ions, 1.0, g)
Ey = [0.01 * sin((j - 1) * g.dx[1]) for j in 1:g.n[1]]
profile = (zeros(length(Ey)), Ey, zeros(length(Ey)))
st = AntennaHybridStepper(g, HybridModel(EvolvingElectrons(5 / 3)), profile)
fill!(st.inner.fields.pe, 0.1)
init!(st, ions)
step!(st, ions, 0.001; NB = 2)
work = antenna_work(st)
```

The constructor accepts the usual NGP, CIC and TSC hybrid shapes.
Choose `HybridModel(TransportElectrons(5 / 3); η=0.02, ηH=0.001)` to use
Ohmic and hyperresistive transport. The canonical `ConductingElectrons`,
`FieldAlignedConductingElectrons`, `FluxLimitedConductingElectrons`,
`FieldAlignedFluxLimitedConductingElectrons`,
`FieldAlignedSpitzerConductingElectrons` and
`FaceFluxLimitedConductingElectrons` policies are also supported under their
own grid, density, pressure, magnetic direction and timestep requirements.
The face-flux policy requires a one-dimensional grid.

Set
`envelope = (times = [0.0, 0.1, 0.2, 0.3], gains = [0.0, 1.0, -1.0, 0.0])`
for a signed piecewise-linear drive. The knots use absolute simulation time
from initialization. The stepper copies the inputs and requires finite gains
and strictly increasing nonnegative times after grid conversion. Gain is zero
outside the knot interval. `recommended_dt(st; NB)` uses the ordinary hybrid
magnetic, resistive and conductive subcycle guidance. The imposed source
can still make a field state inadmissible at that timestep.
A zero duration leaves fields, ion phase and ledgers as they were. A nonzero
duration that vanishes in grid precision is rejected. The profile and grid
configuration stay fixed for the life of the state. Use the inner fields to
seed the initial state, then advance through the outer integrator. The outer
integrator checks its source clock against the completed hybrid phase. If an
inner step breaks this match, reinitialize or restore the outer state.

## Source order and work

The canonical hybrid step advances particles, then advances the field and
pressure from the frozen midpoint ion moments. Resistive heating and
conductive heat transport occur in those existing pressure stages.
At this boundary the position,
magnetic field and pressure are at integer time and the stored ion velocities
are at the carried half level. The antenna changes only the magnetic field at
this boundary,

```text
B_after = B_before - integral * curl(E_ant).
```

For a constant drive, `integral = h`. With an envelope, it is the exact signed
area under the represented gain between the stored start and end times. A
prefix integral and binary knot search handle intervals crossing any number of
knots. The timed field update rounds only the final affine expression from the
represented B and curl. A zero net area leaves the field unchanged by the
source, including when gains cancel over the interval. A positive timed step
must advance the represented clock. The signed area is available as
`antenna_work(st).last_envelope_integral`.

The complete electric field and the separate carried ion force for transport
closures are rebuilt from the driven field by the canonical endpoint moment
and ion predictor recomputation. The antenna supplies magnetic work only.
`NB` partitions the ordinary
magnetic and pressure evolution. It does not repeat the antenna impulse.
This post-field source split is first order for noncommuting dynamics. The
standard spectral curl preserves discrete magnetic divergence up to rounding.

The recorded source work is the exact represented change of magnetic energy
across that one operation,

```text
W = (product(dx) / 2) * sum(|B_after|² - |B_before|²).
```

Both field reductions and their difference retain the stored operands exactly.
The direct magnetic work can be positive or negative even with a fixed profile.
`antenna_work(st).last` and `.total` report the latest and accumulated work.
`.reservoir_change = -total` is the change of the prescribed external drive's
energy account from initialization. It can become negative when the drive
supplies energy. This is an accounting reservoir; there is no finite stored
energy cap or time-dependent circuit model. The ledger measures this source
operation independently of the ordinary hybrid evolution's energy error.

The canonical evolving-pressure transaction restores all public fields, ion
phase, clock, carried force and any thermal receipt if the drive or subsequent
endpoint build fails. For an unequal field-aligned conductivity, a driven
field that loses its magnetic direction rejects inside this transaction. The work
receipt stays provisional until that full step completes. A failed step can
change private scratch. A zero profile selects the canonical source-free step
and maintains a zero work ledger.

## Persistence

`save_checkpoint(path, st, ions)` and `archive_run(path, st, ions; rng_seed=...)`
store the canonical hybrid phase, exposed fields, floor history, spatial
profile, source clock and completed work receipt. Ideal evolving electrons use
schema 1 with `:post_field_magnetic_work`, or schema 2 with
`:post_field_envelope_work`. Transport closures use schema 3 with
`:post_transport_field_magnetic_work`, or schema 4 with
`:post_transport_field_envelope_work`. The transport payload includes the
canonical inner carried ion force, closure policy, and any retained conduction
receipt. Timed schemas also store the represented knots and the start of the
last source interval. Restore into another
`AntennaHybridStepper` with the same grid, profile and envelope policy
using `load_checkpoint!` or `load_archive!`. Ion input can be a single population
or an ordered collection. Ordinary vector storage can change size. No forcing,
priming, or field recomputation is performed during restore. The archive uses
the existing checksummed container and `rng_seed` is provenance. This source
does not draw random numbers.

Direct RF particle forcing, Raycon power transfer, coupled radiation,
non-scalar closures and device backends remain separate capabilities.
