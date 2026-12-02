# Distributed periodic hybrid antenna

The actual-pencil hybrid solver accepts an optional prescribed antenna through
`distributed_hybrid(grid, species, physics; antenna)`. Supply the same source
and the same particle shape on each rank. For example, with a Float64 grid and
at least three x nodes:

```julia
antenna = (
    mode = (1, 0, 0),
    cosine = (0.0, 0.01, 0.0),
    sine = (0.0, 0.0, 0.0),
    envelope = (times = (0.0, 0.1, 0.4), gains = (0.0, 1.0, 0.0)),
)
model = distributed_hybrid(grid, species, physics; antenna)
```

At logical index `i`, the electric profile is
`cosine * cos(2π φ) + sine * sin(2π φ)`, with
`φ = sum(mode[d] * (i[d] - 1) / n[d])` taken modulo one. The amplitude
triples must be finite and use grid precision. Each signed integer mode must
satisfy `abs(mode[d]) <= (n[d] - 1) ÷ 2`; the even Nyquist plane is excluded
from this band. A uniform mode or two zero amplitude vectors produce zero
curl. The constructor materializes each rank's owned samples, then uses the
native periodic pencil curl once and retains its represented result.

Omit `envelope` for a constant drive. A timed drive uses the same signed,
piecewise-linear gain as the [serial antenna](ANTENNA_HYBRID.md), with zero
gain outside the supplied knots. Its exact gain integral spans the represented
step endpoints and includes every crossed knot. The constant drive uses the
stored step duration. A zero integral leaves the candidate magnetic field
unchanged by the drive.

## Step phase and work

The source applies `B ← B - integral * curl(E_antenna)` after the canonical
magnetic and pressure subcycles. The endpoint Ohm fields and the integer
velocity predictor are rebuilt from that driven magnetic field. For an
Ohmic closure this includes the separate carried ideal ion force. An evolving
gyrotropic closure evaluates its pressure tensor and magnetic floor on the
driven field at that endpoint. The source supplies direct magnetic work. Ion exchange, electron heating,
radiation, feedback, and total-energy conservation are outside this
prescribed source model.

`antenna_work(model)` is collective. Its exact `last` and `total` values
measure changes in the represented magnetic energy across the source update,
using stored cell widths. Positive work raises magnetic energy and gives the
opposite change in the external reservoir. The receipt also gives the most
recent represented source interval and its signed integral. Initialization
resets this history. Step rejection leaves the live magnetic field, particles,
clock, and source work unchanged.

## Restart

The [actual-pencil checkpoint](DISTRIBUTED_HYBRID_CHECKPOINT.md) uses schema 5
for CIC with an antenna and schema 6 for TSC. The manifest records the base
closure, source configuration, phase, and exact work. Matching-layout restart copies the
owned stored curl and all carried state. With `repartition=true`, the
existing intersection reader also transfers the saved curl onto the new
physical pencils. The archive carries three local curl fields per rank. The
input electric profile is rebuilt only when constructing a destination,
and loading restores the actual bits from the saved source. The loader
checks the source interval and magnetic endpoint energy before publishing.

Julia and actual-rank acceptance remain to be run. Exercise fixed and timed
drives through a signed knot crossing, closure variants with carried force
and both gyrotropic pressures, live rollback after a local source range error,
matching and changed-layout
continuation, and the literal old checkpoint schemas.
