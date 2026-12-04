# Distributed periodic hybrid antenna

The actual-pencil hybrid solver accepts an optional magnetic antenna through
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

In prescribed mode, the source applies `B ← B - integral * curl(E_antenna)`
after the canonical magnetic and pressure subcycles. The endpoint Ohm fields and the integer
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

## Finite reciprocal reservoir

Add `reservoir = (energy = 0.25, polarity = -1)` to the antenna configuration
to enable a finite magnetic reservoir. Initial energy is a finite nonnegative
integer, rational or binary Float16, Float32 or Float64. Polarity is the integer
`1` or `-1`. The same profile, timing, source placement, and admissible closures
apply. A signed envelope integral sets the signed coupling interval `s`.
Initialization restores the configured energy and polarity.

Let `C` be the stored curl, `B₀` the magnetic field immediately before the
source, and `R₀` the reservoir energy. The starting amplitude `a₀` is the
signed represented square root of `2R₀`, with its magnitude bounded by the
exact root. The implicit midpoint pair solves
`B₁ = B₀ - s (a₀ + a₁) C / 2` and
`a₁ = a₀ + s ∫((B₀ + B₁)/2) · C dV`.
Each rank contributes its exact magnetic energy, overlap and mode norm from
the original owned operands and represented cell widths. The global solve
reduces those scalars while the fields stay on their physical pencils.

The signed change `W = ∫(|B₁|² - |B₀|²) dV / 2` uses the stored field
endpoints and sets `R₁ = R₀ - W`. First the solver materializes the field
with nearest rounding. If the resulting global work would overdraw the
reservoir, every rank retries the same midpoint field with each changed
component rounded toward zero. The represented work then passes the same
exact energy bound before the step can publish. A zero gain integral
preserves the pre-source field bits and reservoir polarity. The
receipt gives the exact stored work, remaining `reservoir_energy`, signed
`reservoir_polarity`, `last_magnetic_impulse`, `last_rounding_work`
relative to the ideal midpoint work, and the `bounded_rounding` decision.
The paired energy balance applies to the antenna substep. The hybrid
magnetic, pressure, and particle integrators have their respective energy
budgets.

<a id="constant-power-supply"></a>
### Reservoir power supply

Add `reservoir_power = 0.125` alongside `reservoir` in the antenna
configuration to replenish the finite reservoir. The power can be a
finite nonnegative integer, rational or binary Float16, Float32 or
Float64. Zero uses the original finite-reservoir configuration.

For accepted represented source times `t₀` and `t₁`, the step credits
exactly `P*(Q(t₁)-Q(t₀))`, where `Q` denotes the exact value of each
stored endpoint. This convention matches the serial antenna clock.
With cumulative magnetic work `Wtotal` from previous operations,
the midpoint uses available energy `Rinitial + P*Q(t₁) - Wtotal`.
The supply is independent of the envelope integral and still accrues
when that integral is zero. Step rejection leaves the supply clock and
reservoir work at their previous completed phase.

`antenna_work(model)` reports `last_reservoir_supply` and
`cumulative_reservoir_supply` when power is active. `last` and `total`
still measure the signed magnetic exchange. `reservoir_change` includes
the supply minus that cumulative exchange.

For a scheduled supply, set
`reservoir_power = (times=(0, 1//3, 2//3, 1), powers=(0, 3, 1, 0))`.
Use at least two finite, strictly increasing nonnegative times and the
same number of finite nonnegative powers. The exact original knots
are bound by collective agreement. Power interpolates linearly between
knots and is zero outside them. The credit is the difference of the
exact cumulative integrals at `Q(t₁)` and `Q(t₀)`, even across multiple
knots. Each rank uses the same global supply for the midpoint. Supply
accrues when the RF integral or represented curl is zero, with zero
magnetic work in either case. A zero-duration call leaves the history
unchanged. An explicit all-zero schedule still requires a reservoir.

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
The finite reservoir uses schema 8 for either shape. The manifest retains the
initial energy, polarity and globally agreed last midpoint receipt. Each rank
also stores the original pre-source magnetic triple. Both layouts replay the
last update from that triple and the saved curl, checking the global work,
polarity, impulse, rounding branch and every carried magnetic value before any
live storage changes.
Positive constant power uses schema 9. A power schedule uses schema 11
and stores the original exact knots independently of the RF envelope.
Matching and changed-layout restore bind the power policy and source
endpoints, verify the opening and closing reservoir balance, and replay
the midpoint with the energy available at the saved closing time.
Scalar zero power retains schema 8.

Julia and actual-rank acceptance remain to be run. Exercise fixed and timed
drives through a signed knot crossing, closure variants with carried force
and both gyrotropic pressures, live rollback after a local source range error,
matching and changed-layout continuation, and the literal old checkpoint
schemas. Finite-reservoir acceptance also needs a represented energy-guard
control, zero-integral and zero-curl controls, pre-source operand or receipt
corruption rejection, and rank-partition-invariant source replay.
Powered acceptance should also cover variable represented intervals,
multi-knot crossings, zero exterior, zero-envelope credit, rollback
after attempted credit and changed-layout continuation with the same
exact last and cumulative supply.
