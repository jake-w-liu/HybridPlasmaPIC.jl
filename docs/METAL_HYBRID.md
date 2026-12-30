# Resident Metal hybrid

`metal_hybrid_stepper(n, L, model, species; dt, NB=1, shape=CIC(), B=nothing, variable_dt=false)`
advances periodic Float32 D1/3V ions with a massless isothermal or quadratic
polytropic electron closure on one Apple Metal device. Resistivity η and
hyper-resistivity ηH are optional.
Density, ion moments, particles, the magnetic field and the carried electric
field all stay in private device storage.

## Construct and advance

```julia
using HybridPlasmaPIC
import Metal

N, L = 64, Float32(2π)
host = ParticleSet{1,Float32}(4N; q=1.0f0, m=1.0f0)
load_lattice!(host, (0.0f0,), (L,), (4N,))
fill!(host.weight, L / length(host.weight))
device(a::Vector{T}) where {T} = Metal.MtlArray{T,1,Metal.PrivateStorage}(a)
ions = ParticleSet{1,Float32}(
    map(device, host.x), map(device, host.v), device(host.weight),
    device(host.id), device(host.tag), host.q, host.m,
)
model = HybridModel(IsothermalElectrons(0.1f0); η=1e-2, ηH=1e-4, nfloor=1f-8)
B = (ones(Float32, N), zeros(Float32, N), zeros(Float32, N))
state = metal_hybrid_stepper((N,), (L,), model, ions; dt=1f-4, NB=2, B=B)
step!(state)
s = metal_hybrid_host_snapshot(state)
d = metal_hybrid_host_diagnostics(state)
```

Admission rules:

- `species` is one `ParticleSet` or a nonempty ordered vector. Each population
  has positive finite `q` and `m`, Float32 positions, velocities and weights,
  UInt64 ids and UInt32 tags. Leaves are offset-zero private Metal vectors on
  the active task device with no overlap. Empty populations are allowed if the
  total density stays above `nfloor`. With several species and positive
  resistivity, every charge divided by the largest charge must remain
  positive and normal in Float32, including for empty populations.
- The grid is a power of two with 2 ≤ `n` ≤ 2²³.
- `B` is three host or private-device Float32 vectors, copied into the solver.
  The axial component must be constant. `nothing` gives zero fields.
- `NB` is the positive number of magnetic RK4 subcycles per ion step.

The stepper retains the original ordered population objects. Replacing a
population in `st.species` fails validation even if it shares every device
array with the original. Restoring the original object allows a retry.

The constructor returns a ready state. `init!(state)` resets the clock and
treats the current particle velocities as integer-time values. A successful
step swaps position, velocity and field storage with scratch, so fetch those
arrays again after stepping; weight, id and tag storage persist. A zero-length
step validates the ready state and preserves the last interval. Snapshots
return detached host arrays.

Pass `variable_dt=true` at construction to use `step!(state; dt=h)` with
different positive intervals. A call without `dt` uses the constructor
interval. Each interval must advance the Float32 clock. Its half interval,
particle kick factors, and magnetic RK4 coefficients must fit the native
range before device staging.

## Equations and phase

The normalized closure is

```text
n   = Σ_s q_s n_s
u_i = (Σ_s q_s n_s u_s) / n
J   = curl(B)
E   = -u_i × B + (J × B)/n + η J - ηH ∇²J - grad(p_e)/n
∂t B = -curl(E)
```

- `IsothermalElectrons(Te)` uses `p_e = Te*n`. `Te` is zero or positive
  normal Float32.
- `PolytropicElectrons(pe0, n0, 2.0f0)` uses `p_e = pe0*(n/n0)^2` with the
  charge-equivalent density above. `pe0` is zero or positive normal Float32,
  `n0` is positive normal Float32, and the represented exponent is exactly two.
- η and ηH are converted to Float32 and must each be zero or a normal Float32
  that stays nonzero if the model value is nonzero. With η = ηH = 0 the Ohm
  kernel does exactly the arithmetic of the ideal kernel.
- With ηH ≠ 0, `(π/dx)²` must be a normal Float32.
- Electron inertia is not implemented: `de2` must be zero.

The Metal quadratic pressure evaluates the normalized ratio on bounded
binary mantissas. It uses a Float32 fused multiply-add to retain the
division residual, corrects the squared ratio, and then sets the physical
binary scale. This keeps an otherwise unrepresentable squared ratio from
rejecting a representable final pressure. A positive coefficient must
produce positive normal pressure, including the tie that rounds up to the
smallest normal Float32. An exact zero coefficient produces zero pressure.
Metal's native rounding can differ from the CPU complete-input evaluation.
The existing spectral gradient always differentiates the actual device
pressure before applying `-grad(p_e)/n`.

`shape=CIC()` (default) or `shape=TSC()` sets the nodal weights used both to
gather E and B and to deposit each population's density and momentum. TSC uses
the same quadratic weights and chart rule (ties go to the next chart) as
[Metal electrostatics](METAL_ELECTROSTATIC.md).

Each step applies a Boris rotation and periodic drift, freezes the midpoint
moments for all `NB` RK4 magnetic subcycles, and computes an endpoint Euler
predictor for the carried electric field. The first step back-primes by
`h/2` and kicks for `h`. Later Boris kicks span
`last_dt/2 + h/2` between the old and new velocity centers. The drift uses
`h`, the magnetic subcycles use `h/NB`, and the predictor uses `h/2`.
The stored ion velocity is nominally at `t - last_dt/2` after acceptance.

Derivatives use in-place radix-2 FFTs on the device with the SpectralOperators
first-derivative table (zero DC and Nyquist symbols). One complex transform
packs both transverse components. The curl changes both transverse
polarizations and leaves the axial field unchanged. The hyper-resistive
Laplacian uses the full wavenumber table, Nyquist included, on one packed
transform of `J_y + i J_z`, and runs only when ηH ≠ 0.

As in the serial model, the ions are pushed without the resistive field
`ηJ − ηH∇²J`, because the friction on the electrons acts on them with the
opposite sign. Files of resistive models record this as `resistive_policy`.
Several species with `η > 0` have the [friction of each species](EVOLVING_ELECTRONS.md#friction-with-several-ion-species),
and their files also store its field and its part for each species.

Write `d_s = q_s n_s` for the deposited charge density, `P = Σ q_s d_s`
and `a_s = n q_s/P`. The Ohmic field is then
`η (J + Σ d_s a_s (u_s − u_i))`. Each species removes
`η (a_s J + slip_s) − ηH ∇²J` from the electric field before its push,
where `slip_s = n a_s (u_s − u_i)` on occupied nodes and zero elsewhere.
The two expressions agree after averaging over charge. One occupied
species, or several streams with identical deposited flux-to-density
ratios, have exactly zero slip.

The kernel resolves nearly equal velocities from a difference of
products on scaled Float32 mantissas. It tracks the bulk shift relative
to the largest occupied charge density in each cell. This preserves
small drifts even if the sum of fluxes rounds to the flux of a common
velocity. The calculation reuses the field and moment scratch before
the pressure and Ohm updates. It adds no particle or field transfer to
a step. The atomic scatter itself still rounds in Float32.

For a transverse mode of wavenumber `k`, the resistive decay rate is
`λ = ηk² + ηHk⁴`. Explicit RK4 is stable on the negative real axis only for
`(h/NB)·λ ≲ 2.78` at the largest represented mode. The bound applies to
each requested interval.

## Range and failure

Device arithmetic admits normal Float32 values and zero and rejects intermediate
overflow or underflow, including a spectral coefficient whose product with `k`
or `k²` underflows. One drift must move less than the domain length. The
density is checked against `nfloor` before any division and is never clipped.
A failed step leaves the accepted fields, particles and clock unchanged. Atomic
deposition can differ from sequential summation at rounding level.

## Checkpoints

```julia
save_checkpoint("metal-hybrid.chk", state)
archive_run("metal-hybrid.run", state; rng_seed=0)
load_checkpoint!(state, "metal-hybrid.chk")
load_archive!(state, "metal-hybrid.run")
```

The integrator tag is `:metal_hybrid_d1`. Files bind the grid, stepping,
closure, Float32 `eta` and `etaH`, shape and population charge and mass.
They store the sixteen field and moment arrays (`n`, `ui`×3, `B`×3, `E`×3,
`J`×3, `pe`, `gradp`, `ninv`), the ordered particles and the clock. At least
one ion must have positive weight across all populations. Restore
recomputes the pressure, pressure gradient, reciprocal density, current and
electric field on the device from the stored moments. Those rows must match
bitwise before publication. The same checks run before a snapshot or save.

Snapshots and readers also check the charge density of each population
from its recorded weights and positions. They bound the possible orders
of the atomic scatter and check the shares, the slips of unoccupied
species and the agreement between all slips and their combined field.
At step zero the stored velocities also determine the velocity moments
and individual slips. A complete initial record from the earlier writer
can still use direct division for the species and multiplication by a
rounded reciprocal for the bulk. One rule must explain the whole grid.
Once stepping has begun, the integer-time predictor velocities are
absent from the file. The aggregate checks cannot recover individual
predictor velocities or distinguish every compensating change.

This check uses the host copies already needed by a snapshot or restore.
Its main temporary arrays require `K n (24 + 8 S)` bytes for `S`
populations on a 64-bit host, with `K = 4` before the first step and
`K = 1` after it. Neither array persists in the stepper. The
[serial CPU replay](../benchmark/measurements/metal_friction_2026_12_27/README.md)
compares the two friction policies and measures the host checks.

| Closure and timestep policy | CIC | TSC |
|---|---:|---:|
| Isothermal, fixed | 3 | 4 |
| Isothermal, variable | 5 | 6 |
| Quadratic polytropic, fixed | 7 | 8 |
| Quadratic polytropic, variable | 9 | 10 |

Variable-interval files also store the previous step's opening clock and
interval as `time_before` and `last_dt`.
Restore checks the rounded clock addition, velocity offset and admitted
last-interval coefficients. The opening clock must also allow the prior
accepted steps. Each one needs normal Float32 values for both the magnetic
substep divided by six and every species' original-factor half kick.
The solver derives the minimum such interval once at construction.
For up to 2²² prior steps it replays that interval with Float32 addition
to bound the opening from below. Each later step must have advanced at
least one representable clock value. The next step uses the restored half interval
for its Boris kick. Host diagnostics include both history values for variable
states.
The quadratic host diagnostics compute the host energy budget with the
configured closure and also report `represented_electron_internal`, the
integral of the stored device pressure for `γ = 2`.

Pre-resistivity schemas 1 (CIC) and 2 (TSC) restore into matching isothermal ideal
destinations with zero η and ηH. The legacy configuration must match
exactly after omitting those two coefficients. A variable destination
can also resume a matching fixed checkpoint by replaying its saved fixed
clock. Loading a variable checkpoint requires a variable destination.
The [migration check](CHECKPOINT_MIGRATIONS.md#device-records-and-rank-changes)
uses reconstructed fixed records in both formats and halves the next interval.

## Tests and status

`test/device/metal_hybrid.jl` compares three steps with the serial model in
double precision. Its cases contain both closures, both shapes, the resistive
terms, and fixed and variable intervals. It checks common velocities,
opposite signs and a one-spacing velocity difference in both population
orders. It also covers raw and archive restart,
files of schemas 1 and 2, refused input, and refused steps that must leave the
model unchanged. The [device workflow](../.github/workflows/devices.yml) runs it
on request on a hosted Mac with a virtual Apple GPU. At `bc945d8f` the
[hybrid suite](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/51884899111/job/160412683099)
passed 1,409 assertions with Julia 1.13.5 and Metal.jl 1.13.0 on the
Apple Paravirtual device, including the restart and representability guards.

The earlier [December 27 run](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/52045899060/job/160925295488)
found a malformed interval that failed the half-kick check before
the expected RK4 check. The replay now checks the tableau first.
The [corrected clock and friction run](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/52048364058/job/160933241022)
passed 1,569 hybrid checks. The [primitive follow-up](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/52049600577/job/160937258010)
at `be09fb41` passed all 3,651 assertions in seven test groups, including
the same 1,569 hybrid checks and 284 standalone particle checks.
Both runs used Julia 1.13.5 and Metal.jl 1.13.0 on Apple Paravirtual.

The hosted runner does not establish physical Apple GPU qualification.
The pressure limits at both ends of the normal Float32 range and the
speed, memory use and transfers on physical hardware remain open.
