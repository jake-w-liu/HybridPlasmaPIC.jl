# Distributed periodic hybrid antenna

The actual-pencil hybrid solver accepts an optional magnetic antenna through
`distributed_hybrid(grid, species, physics; antenna)`. Pass the same source and
the same particle shape on every rank. Code: `ext/pencil_hybrid_antenna.jl`.
For a Float64 grid with at least three x nodes:

```julia
antenna = (
    mode = (1, 0, 0),
    cosine = (0.0, 0.01, 0.0),
    sine = (0.0, 0.0, 0.0),
    envelope = (times = (0.0, 0.1, 0.4), gains = (0.0, 1.0, 0.0)),
)
model = distributed_hybrid(grid, species, physics; antenna)
```

Allowed keys are `mode`, `cosine`, `sine` (required) and `envelope`,
`reservoir`, `reservoir_power` (optional).

## Profile and timing

At logical index `i` the electric profile is
`cosine * cos(2π φ) + sine * sin(2π φ)` with
`φ = sum(mode[d] * (i[d] - 1) / n[d]) mod 1`. Amplitudes are finite triples in
grid precision. Each integer mode must satisfy `abs(mode[d]) <= (n[d] - 1) ÷ 2`,
which excludes the even Nyquist plane. The constructor samples the profile on
each rank, takes the native periodic curl once and caches it; a uniform mode or
zero amplitudes give zero curl.

Without `envelope` the drive is constant and uses the stored step length. A
timed drive uses the same signed piecewise-linear gain as the
[serial antenna](ANTENNA_HYBRID.md), zero outside its knots; the step uses the
exact gain integral between the represented step endpoints, including every
crossed knot.

## Prescribed drive and work

After the magnetic and pressure subcycles the source applies
`B ← B - integral * curl(E_antenna)`. The endpoint Ohm fields and ion velocity
predictor are then rebuilt from the driven B (including the carried ideal ion
force of an Ohmic closure, and the gyrotropic pressure tensor and magnetic
floor of an evolving CGL closure). The source only supplies magnetic work; ion
exchange, electron heating, radiation and feedback are not modelled.

`antenna_work(model)` is collective and returns exact values: `last` and
`total` (change in represented magnetic energy across the source update, using
stored cell widths), `reservoir_change`, `time`, `steps`, `time_before` and
`last_envelope_integral`. Positive work raises magnetic energy. Initialization
resets the history; a rejected step leaves B, particles, clock and work
unchanged.

## Finite reciprocal reservoir

Add `reservoir = (energy = 0.25, polarity = -1)` for a finite magnetic
reservoir. `energy` is a finite nonnegative integer, rational or binary
Float16/32/64; `polarity` is `1` or `-1`. Profile, timing and placement are as
above, and the signed envelope integral gives the coupling interval `s`.

With stored curl `C`, pre-source field `B₀` and reservoir energy `R₀`, the
starting amplitude `a₀` is the signed represented square root of `2R₀`. The
implicit midpoint pair is

```text
B₁ = B₀ - s (a₀ + a₁) C / 2
a₁ = a₀ + s ∫((B₀ + B₁)/2) · C dV
W  = ∫(|B₁|² - |B₀|²) dV / 2,     R₁ = R₀ - W
```

Each rank contributes exact energy, overlap and mode-norm partial sums; only
scalars are reduced. B₁ is first rounded to nearest. If the global work would
overdraw the reservoir, every rank retries with each changed component rounded
toward zero, and the result must pass the exact energy bound before the step
publishes. A zero gain integral keeps the pre-source field bits.

`antenna_work` then also reports `reservoir_energy`, `reservoir_polarity`,
`last_magnetic_impulse`, `last_rounding_work` (relative to the ideal midpoint
work) and `bounded_rounding`. The energy balance covers only the antenna
substep; the field, pressure and particle integrators have their own budgets.

<a id="constant-power-supply"></a>
### Reservoir power supply

`reservoir_power` (requires `reservoir`) replenishes the reservoir:

- Constant: `reservoir_power = 0.125`, a finite nonnegative integer, rational
  or binary float. Zero is the plain finite reservoir.
- Scheduled: `reservoir_power = (times = (0, 1//3, 2//3, 1), powers = (0, 3, 1, 0))`,
  at least two strictly increasing nonnegative times with matching nonnegative
  powers, linear between knots and zero outside. An all-zero schedule still
  needs a reservoir.

Over accepted source times `t₀ → t₁` the step credits the exact integral of the
power between `Q(t₀)` and `Q(t₁)` (the exact stored endpoints), matching the
serial antenna clock. The midpoint uses available energy
`R_initial + supplied(t₁) - W_total`. Supply accrues even when the envelope
integral or curl is zero. A zero-duration call or rejected step leaves the
supply history unchanged. With power active, `antenna_work` adds
`last_reservoir_supply` and `cumulative_reservoir_supply`, and
`reservoir_change` becomes the supply minus the cumulative magnetic exchange.

## Restart

The antenna checkpoint schemas are owned by the
[hybrid checkpoint](DISTRIBUTED_HYBRID_CHECKPOINT.md): 5 (prescribed, CIC),
6 (TSC), 8 (finite reservoir or zero power), 9 (constant power) and 11
(scheduled power), with +11 when diagonal conduction is active. Each rank file
holds the three cached curl components; the reservoir schemas also store the
pre-source magnetic triple. Matching-layout and `repartition = true` restores
copy the saved curl rather than rebuilding it, check the source interval and
magnetic endpoint energy, and for a reservoir replay the last midpoint update
(work, polarity, impulse, rounding branch, power supply and every carried B
value) before publishing.

At step `n` the opening time must allow all `n − 1` earlier resolved
intervals, even when the last addition rounds away the opening.
The ranks compare the complete source receipt before a new exchange,
diagnostics or checkpoint publication. In particular, the opening work
and polarity determine whether the reservoir has enough energy to accept
the nearest-rounded field. Every rank must take the same rounding branch.
On restore the reader checks the saved curl on the receiving pencils.
Every recorded magnetic energy and accumulated work must be an
integer multiple of half the cell volume times the square of the
smallest positive field value. This holds for both drive laws even
after a step of zero work. It does not constrain the supplied energy
to this grid or reconstruct the entire earlier field history.

Each rank also checks the drive and supply knots and their cached
integrals during collective configuration agreement. A change on one
rank rejects the call on all ranks before the antenna can select a
different update or reservoir branch there.

### Opening energy bound

A prescribed drive retains the curl `C` and the final magnetic field `B`.
Let `s` be the signed integral, `V` the volume of the box, `u = eps(T)`
and `q` the smallest positive subnormal. The reader uses the magnetic
energy norm `E(X) = ∫ |X|² dV / 2`. Three scalar reductions give `E(B)`,
`∫ B ⋅ C dV` and `∫ |C|² dV`. These determine `P = E(B + s C)` exactly.

For the native product followed by subtraction, each component of the
opening field differs from `B + s C` by at most
`u (|s C| + |B|) + 2q`. The single-rounding envelope and overflow repair
also satisfy this bound. Squaring and summing the three terms gives the
following bound on the error energy. The factor six accounts for three
components, each with an absolute error contribution of `2q`.

```text
D = 3 [u² (E(B) + E(s C)) + 6 V q²]
|E_opening − P| ≤ D + 2 sqrt(P D)
```

The second inequality follows from Cauchy–Schwarz. Failing it rules out
the reported opening energy. Passing it does not determine each opening
component. A zero impulse requires exactly equal energies.

`test/mpi/pencil_hybrid.jl` compares driven runs on 4 ranks with the serial
antenna: a prescribed envelope, a finite reservoir, and constant and scheduled
power. `test/mpi/pencil_hybrid_state.jl` tests the restart and an antenna that
stays silent. `test/mpi/pencil_hybrid_antenna.jl` changes a single rank's
saved curl and compares conflicting histories that each balance locally.
