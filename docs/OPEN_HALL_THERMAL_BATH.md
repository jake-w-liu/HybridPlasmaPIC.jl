# Electron heat exchange at open Hall boundaries

An evolving-pressure `OpenHallHybrid` can exchange heat with a fixed-temperature
electron bath on either normal x face or apply a signed prescribed heat flux.
The model evaluates the source at each coupled Hall/pressure stage. It shares the
existing mixed SBP/Fourier geometry and the normal electron inflow pressure
keeps its separate role in upwind enthalpy.

Pass a left/right pair through `electron_thermal_bath`. Each side is either
`nothing` for an insulated face, a named tuple with heat transfer coefficient
and positive bath temperature, or `(outward_flux = value,)`. The values are
uniform over each face. The prescribed flux may be constant or affine in
physical source time. A Robin temperature may be fixed or follow a bounded
transition. A zero Robin coefficient or constant zero flux disables that side.
Both sides disabled retain the insulated checkpoint policy.

```julia
electron_thermal_bath = (
    (coefficient = 0.04, temperature = 1.25),
    nothing,
)
```

Provide the usual positive seed `pe` and pair of positive
`electron_inflow_pressure` values. Interior scalar, diagonal or field-aligned
`electron_conductivity` may be supplied independently. The bath is an external
thermostat with prescribed temperature. The ledger tracks its heat exchange
with the electron fluid. Ion reservoirs are configured separately.

## Stage source and pressure admission

At a face node, `Θ = pe/n` uses the represented stage pressure and the actual
frozen density. Each transverse node owns an area
`A = prod(dx[2:end])`. Its SBP control volume is `V = A H[x]`, with the stored
endpoint weight `H[x]`. For bath temperature `Θb` and heat transfer coefficient
`g`, the inward heat power at that node is

```text
W = A g (Θb − Θ)
dp/dt from bath = (γ−1) W / V .
```

Positive `W` warms the pressure stage and negative `W` cools it. The pressure
rate is added to the exact local advective and interior conductive rates before
rounding to grid precision. Summing its ideal energy rate with the same SBP
volumes recovers the physical face integral `sum(W)`. A zero temperature jump
leaves the represented rate unchanged.

The controller bounds the pure thermal row sum using the existing interior
diffusion contribution and a face term `(γ−1)g/(H[x] n)`. With an active Robin
bath, the coarse trial width times the maximum combined rate must be strictly
less than one. Field-aligned conduction uses its relative heat-loss bound in
the same controller. This protects positive pressure for a pure thermal
Euler row. The actual coupled RK4 pressure stages and endpoint must each
remain finite and strictly positive. The field/pressure error and projection
checks can also reject a trial. Only the accepted fine RK4 stages contribute
to the bath ledger and a failed step publishes no new source history.

### Relaxing Robin temperature

```julia
electron_thermal_bath = (
    (coefficient = 0.04, temperature = (initial = 1.25, asymptote = 2.0, timescale = 0.5)),
    nothing,
)
```

The stage bath temperature is `(τ*initial + t*asymptote)/(τ+t)`, where
`τ` is `timescale` and `t` is exact elapsed source time. Both temperatures
and `τ` must be finite and positive in grid precision. The transition reaches
its halfway temperature at `t = τ` and approaches `asymptote` monotonically.
Equal endpoints select the fixed bath. Each RK4 stage uses its own temperature
in both the Robin power and the reciprocal-temperature entropy term. The
existing conductance bound and pressure checks apply. The same policy is
available in the native-pencil solver.

### Prescribed heat flux

Configure `(outward_flux = q,)` on either face, independently of the other
face's insulated, Robin, or prescribed policy. The flux is energy per unit
area and time. A positive value removes heat from the plasma and a negative
value adds it. At each stage the source adds inward power `W = −A q` and
pressure rate `(γ−1)W/V` to that face cell, using the same `A` and `V` as
the Robin law.

The imposed flux contributes zero to the linear diffusion row sum. It still
passes the actual finite, strictly positive pressure checks at each RK
stage and endpoint. A cooling flux can exhaust local thermal energy and
reject the trial. The same controller can retry exact dyadic substeps.
The ideal face heat over accepted duration `h` is `q * total_face_area * h`.
The represented heat records the difference across the actual pressure-rate
rounding, using the same signed convention as the Robin receipt.

### Affine prescribed heat flux

For serial `OpenHallHybrid`, specify the value as
`(outward_flux=(intercept=q0, slope=q1),)`. For example

```julia
electron_thermal_bath = (
    (outward_flux=(intercept=0.25, slope=-0.5),),
    nothing,
)
```

The stored coefficients give `q(t) = q0 + q1*t` in exact accumulated source
time from initialization. Time adds the accepted represented durations,
including when the public clock rounds. Each coarse RK4 trial uses its
original interval, and each fine half uses its own opening, midpoint and
closing source times. Only the accepted fine halves add wall heat to the
ledger. A zero slope selects the constant or insulated configuration.
The [native-pencil solver](DISTRIBUTED_MIXED_HALL_PIC.md#affine-electron-heat-flux)
accepts the same affine profile and samples it at its four projected RK4 stages.

For face area `A` over the accepted interval `[a,b]`, the net ideal outward
heat is exactly `A*(b-a)*(q(a)+q(b))/2`. With a sign change the separate
nonnegative inward and outward entries integrate the stage samples with
their accepted RK4 weights. They are stage quadratures across the sign
change. The represented heat and signed storage defect still measure the
actual pressure-rate rounding.

For the example above, a normalized interval from 0 to 1 with one dyadic
segment has zero net ideal heat. Its accepted pair of RK4 halves contributes
exactly `A/16` to each unsigned ledger. A zero crossing between stage nodes
requires a separate comparison against the weighted stage samples.

## Heat, entropy and restart

`open_hall_diagnostics(model).electron_pressure.bath` gives last-step and
cumulative receipts. `inward` and `outward` record separate positive
quadratures by face, preserving simultaneous heating and cooling on the same
face at different transverse nodes. `represented_inward` records the signed
change between rounded pressure rates with and without the bath at the same
actual stage, converted using `V/(γ−1)`. The signed storage defect is this
represented inward heat minus the ideal inward net heat.

The ideal instantaneous gas-plus-bath entropy rate for a face patch is
`W (1/Θ − 1/Θb) ≥ 0`. The represented bracket uses the isolated rounded heat
rate in the same expression. This joint entropy covers the Robin faces in a
mixed boundary setup. Prescribed flux carries a heat receipt without an
exterior-temperature entropy term. The Robin quadratures describe local exchange
with the fixed bath. They do not certify an entropy inequality for the full
Hall, particle, and advection step or for the represented endpoint entropy.

The electron thermal ledger counts ideal outward bath heat separately from
upwind enthalpy and pressure work. Its spatial defect absorbs the separately
reported bath and interior conductive storage effects. The ordinary total
`energy_residual` adds ideal net outward bath heat along with outward Poynting
work and electron enthalpy. Ion birth and exit energy remains part of the
existing particle receipt.

Schema 4 stores the fixed face parameters, boundary policy, and accepted
boundary heat history in raw checkpoints and checksummed archives. It also
stores the interior conductive receipt when that model is active. Restore
requires the same fixed geometry, bath and interior diffusion configuration,
and validates the signed and cumulative energy balances before publication.
Insulated schemas 1–3 keep their existing payloads.

A constant prescribed face selects schema 5 for scalar or disabled interior
conduction. A fixed-axis conductivity tuple uses schema 6, and the
field-aligned named tuple uses schema 7 with either boundary policy.
Restore requires the fixed fluxes and verifies signed last
and cumulative ideal heat against the saved interval and exact cumulative
source time. The full boundary and pressure energy receipts still close
after adding ideal net outward heat. Runtime qualification includes
independent insulated, mixed and prescribed modes, flux exhaustion and
retry, continuation and whole-step cost.

An affine face selects schema 15 with CIC or 16 with TSC, including with
fixed-axis or field-aligned interior conduction. Restore binds the
coefficients, reproduces the separate latest stage quadratures from the
saved dyadic level and exact source interval, and checks cumulative net
work against the analytic integral from initialization. Cumulative
inward and outward totals retain the accepted stage quadratures from
earlier steps. Hosted qualification should include sign changes between
stage nodes, nonzero pressure-rate rounding, a rejected coarse trial,
opposite face laws and raw/archive replay after variable durations.

A relaxing bath uses schema 17 with CIC or 18 with TSC. The checkpoint binds
both positive temperatures and the timescale and restores the exact source
clock. The Robin heat and entropy ledgers reflect the accepted plasma stage
pressures. An affine face on the other side retains its analytic net-work check.

[Flux-limited field-aligned conduction](OPEN_HALL_EVOLVING_PRESSURE.md#saturated-field-aligned-heat-flux)
selects schema 19 with CIC or 20 with TSC under every face policy above. The
face ledgers and their restore checks are unchanged.
