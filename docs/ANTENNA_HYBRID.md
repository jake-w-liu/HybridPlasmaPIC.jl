# Accounted magnetic antenna in a periodic hybrid simulation

`AntennaHybridStepper` wraps a periodic `HybridStepper` (kinetic ions,
evolving scalar electron pressure) on a CPU `Float32` or `Float64`
`FourierGrid`. It holds a copy of a fixed spatial electric profile `E_ant`.
The profile acts either as a prescribed Faraday drive or as the coupling
mode of a finite energy reservoir. `antenna_work(st)` reports the exact
magnetic work of the source.

Source: `src/integrators/antenna_hybrid.jl`,
`src/io/antenna_hybrid_checkpoint.jl`. For native MPI pencils, see
[DISTRIBUTED_HYBRID_ANTENNA.md](DISTRIBUTED_HYBRID_ANTENNA.md).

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

Constructor keywords: `shape` (`NGP`, `CIC` (default), `TSC` or `PCS`),
`envelope`, `reservoir` and `reservoir_power`.

**Closures.** Ideal `EvolvingElectrons` and the scalar transport closures
`TransportElectrons` (for example
`HybridModel(TransportElectrons(5/3); η=0.02, ηH=0.001)`),
`ConductingElectrons`, `FieldAlignedConductingElectrons`,
`FluxLimitedConductingElectrons`,
`FieldAlignedFluxLimitedConductingElectrons`,
`FieldAlignedSpitzerConductingElectrons`,
`FaceFluxLimitedConductingElectrons` and
`JointFaceFluxLimitedConductingElectrons`. Each closure keeps its own grid,
density, field and timestep requirements.

**Envelope.** `envelope = (times = [0.0, 0.1, 0.2, 0.3], gains = [0.0, 1.0, -1.0, 0.0])`
gives a signed piecewise-linear gain in absolute simulation time. Gains are
finite, times are nonnegative and strictly increasing after grid
conversion, and the gain is zero outside the knots.

**Stepping.** Seed `st.inner.fields`, call `init!(st, ions)`, then advance
with `step!(st, ions, dt; NB)`. Ions may be one population or an ordered
collection. `recommended_dt(st; NB)` forwards to the ordinary hybrid
guidance, but the imposed source can still make a state inadmissible. A
zero `dt` does nothing. A nonzero `dt` that rounds to zero is rejected. The
stepper checks its source clock against the inner hybrid phase, so stepping
the inner stepper directly breaks the match until you reinitialize or
restore.

## Source order and work

The ordinary hybrid step pushes particles and then advances field and
pressure from the frozen midpoint moments, including resistive and
conductive heating. At that integer-time boundary the antenna changes only
the magnetic field:

```text
B_after = B_before - integral * curl(E_ant)
```

With a constant drive, `integral = h`. With an envelope, it is the exact
signed area under the gain over the step, including any number of knot
crossings, and it is reported as `last_envelope_integral`. The endpoint
electric field and carried ion force are then rebuilt from the driven
field. `NB` subdivides only the ordinary magnetic and pressure evolution;
it does not repeat the antenna impulse. The split is first order. The
spectral curl preserves discrete `∇·B` to rounding.

The work of that one operation is the exact represented magnetic energy
change:

```text
W = (prod(dx)/2) * Σ (|B_after|² - |B_before|²)
```

`antenna_work(st)` returns `last`, `total`, `reservoir_change = -total`,
`time` and `steps`. `W` can have either sign. The ledger is separate from
the hybrid evolution's own energy error. If the drive or the endpoint
rebuild fails, the step restores fields, ion phase, clock, carried force
and thermal receipt. A zero profile gives the source-free step and a zero
ledger.

## Finite reciprocal reservoir

`reservoir = (energy = 1//8, polarity = 1)` sets the initial stored energy
and the sign of the amplitude. Energy is a finite nonnegative integer,
rational or IEEE value. Polarity is `1` or `-1`. In this mode `E_ant` is
the electric profile per unit amplitude `a`, with `a²/2` the reservoir
energy. Let `C = curl(E_ant)`, let `<·,·>` be the cell-volume-weighted
magnetic inner product, and let `s` be the step's signed coupling interval
(duration, or envelope integral). The implicit-midpoint update is

```text
beta     = <C, B_before>,   S = <C, C>
delta    = s (a_before + s beta/2) / (1 + s² S/4)
B_target = B_before - delta C
a_target = a_before + s (beta - delta S/2)
```

It conserves magnetic energy plus `a²/2` before field rounding. The
starting `|a|` is `sqrt(2E)` rounded down at grid precision. The sign
follows `a_target` and is kept when `a_target = 0`. If the nearest-rounded
field would spend more energy than is available, the same affine field is
staged with rounding toward zero. That bounds the work by the energy
available at the start of the step. The actual field work is debited or
credited, and nothing is published unless the whole step succeeds. An
initially empty reservoir can absorb energy from a field that projects onto
`C`. A zero curl makes the source inactive.

The reservoir adds `reservoir_energy`, `reservoir_polarity`,
`last_magnetic_impulse`, `last_rounding_work` (the represented change minus
the exact midpoint work) and `bounded_rounding` (whether rounding toward
zero was used) to `antenna_work`.

### Supply power to the finite reservoir

`reservoir_power = P` (finite, nonnegative) credits exactly
`P (t_after - t_before)` on the source clock before the midpoint exchange.
It needs a finite reservoir. A piecewise-linear schedule credits the exact
integral of power between the two clock values:

```julia
reservoir_power = (times = (0, 1//3, 2//3, 1), powers = (0, 3, 1, 0))  # total 4//3 by t = 1
```

The schedule needs at least two matching knots, strictly increasing
nonnegative times and nonnegative powers. Power is zero outside the knots.
It is independent of the RF envelope. Supply accrues on every accepted step,
even when the RF integral or the curl is zero. `antenna_work` then also
reports `last_reservoir_supply` and `cumulative_reservoir_supply`, and
`reservoir_change` becomes supply minus magnetic work. A failed step adds no
supply. Omitted or scalar zero power keeps the unpowered reservoir
behaviour and schema. An explicit all-zero schedule still selects the
scheduled policy.

## Persistence

`save_checkpoint(path, st, ions)` / `load_checkpoint!(st, ions, path)` and
`archive_run(path, st, ions; rng_seed)` / `load_archive!(st, ions, path)`
store the hybrid phase, fields, floor history, profile, source clock and
work receipt. The archive adds a checksum and records `rng_seed` as
provenance. Restore into a stepper with the same grid, profile, closure
family, envelope and reservoir policy. Ion vectors may change size.

The drive and the supply each have their own integral at every knot. The
stepper checks both schedules against their construction values before
use, including a zero step, a work diagnostic and either checkpoint
operation. A changed integral would otherwise change the magnetic impulse
or the available energy without changing the knots in the saved record.

| Schema | Closure | Source policy |
|---|---|---|
| 1 / 3 | ideal / transport | constant prescribed drive without an opening field |
| 2 / 4 | ideal / transport | enveloped prescribed drive without an opening field |
| 5 / 6 | ideal / transport | finite reservoir (no or scalar zero power) |
| 7 / 8 | ideal / transport | reservoir with constant power |
| 9 / 10 | ideal / transport | reservoir with power schedule |
| 11 / 13 | ideal / transport | constant prescribed drive with the latest opening field |
| 12 / 14 | ideal / transport | enveloped prescribed drive with the latest opening field |

Transport payloads also store the carried ion force, closure policy and any
conduction receipt. Timed schemas store the knots and the start of the
last source interval. Reservoir schemas store initial energy, polarity, the
represented curl and the last pre-source field and midpoint receipt.
Restore replays the last reservoir operation in scratch storage and checks
it against the saved field. It also rebuilds the supply from the validated
clock. Timed drives and finite reservoirs start at zero time. The
opening time must admit every prior resolved interval, even when
adding a long final interval rounds away that earlier time. This
prevents a saved opening from counting a prior pulse twice. If all
earlier coupling intervals had zero gain integral, they must have left the
polarity and magnetic work unchanged. At step two the previous integral
is known exactly. For longer histories the check applies while the gain
has stayed zero. Opposing pulses in separate steps may exchange energy
even if their signed areas cancel.

After each successful step with an active prescribed drive, the checkpoint
stores `prescribed_before`, the three magnetic components just before the
source acted. This includes steps with a zero gain integral. The stepper
retains one additional magnetic field and alternates it with its scratch
buffer. A rejected endpoint rebuild leaves the previous record intact.
Saving and restoring replay the same curl and signed update, checking the
opening energy, each closing component and the signed work. Replay requires
the same represented Fourier result.

Schemas 1–4 remain readable and writable at initialization, with an
inactive source, and after loading an older file until the next accepted
active step. Without the opening field, the reader checks whether the
saved opening energy is consistent with rounding the prescribed update.
It uses the [same bound as the distributed reader](DISTRIBUTED_HYBRID_ANTENNA.md#opening-energy-bound).
Earlier active steps cannot be reconstructed from their cumulative work.
Every represented magnetic energy is a multiple of half the cell volume
times the square of the smallest positive field value. Restore checks this
condition for the signed work as well, including on a silent interval.
The reservoir capacity and supplied energy can still be rational.

## Tests and open items

`test/models/hybrid_pic.jl` compares a driven wave of large amplitude with its exact
reduced equations. In `test/models/antenna_hybrid.jl` the ions are so heavy that only the
source changes the field. The field and the exact work must then follow the time
integral of the drive, with and without an envelope. An isolated, a constantly powered
and a scheduled reservoir must follow the closed form of their exchange with the field.
The file also covers the directed rounding of a nearly empty reservoir, a drive that
removes the direction of field-aligned conduction, rejected steps, restarts, damaged
checkpoints and shared storage.

[`benchmark/antenna_hybrid.jl`](../benchmark/antenna_hybrid.jl) uses 256 cells
and four ions per cell. The drive must remove magnetic energy on the first
step and add it after the pulse reverses. The final signed work must equal
the exact difference computed from the two stored fields. Both reservoir
cases must balance to the last bit, including the area of the triangular
supply in the scheduled case. A fresh process compares the saved state,
diagnostics and next step in both formats. The script reports setup,
evolution and restart costs. Peak memory includes compilation. For a
baseline written before schema 14, select `reciprocal scheduled` to compare
unchanged formats. The prescribed case retains one more magnetic triple,
6,144 bytes of field values at this resolution.

At `e40c18af` the [three pulse runs](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/51891868208/job/160434941209)
passed the work and restart comparisons. The table gives the median
elapsed time and allocated bytes over five steps after the first.

| Drive | Schema | Step (ms) | Allocated (MB) |
| --- | ---: | ---: | ---: |
| Prescribed | 14 | 0.675 | 0.393 |
| Reciprocal | 6 | 0.812 | 0.485 |
| Scheduled | 10 | 0.836 | 0.489 |

Direct RF particle forcing, Raycon coupling, non-scalar closures and device backends
are not supported.
