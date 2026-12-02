# Radiation drag in periodic electromagnetic PIC

`RadiatingEMPICStepper` adds reduced radiation reaction to the actual
relativistic spectral EMPIC particle and field update. It supports periodic
1D3V, 2D3V and 3D3V CPU Float32 or Float64, nearest rounding, gradual
underflow and NGP, CIC or TSC. It uses an unscheduled generic `EMPIC`
collection with all populations mobile, one fast interval, zero background
charge, `neutrality=:require` and ordinary particle vectors. The wrapper owns
the inner state and particles exclusively while advancing them.

```julia
inner = EMPIC(grid, species; background_charge=0, neutrality=:require,
    relativistic=true, n_sub=1, c)
state = RadiatingEMPICStepper(inner, species;
    dt, radiation_coefficients=(K_e, K_i))
init!(state, species)
step!(state, species)
losses = radiation_ledger(state)
```

Supply one finite nonnegative coefficient per population in the units of
[`apply_radiation_reaction!`](RADIATION_REACTION_PLAN.md). Each `K` multiplies
the invariant formed from the actual gathered `E + v × B` and `v ⋅ E`.
Any species-dependent charge and mass factors for the chosen normalization
belong in `K`. Neutral populations require `K = 0`. The source uses the
canonical reduced frozen-rate drag with exponential momentum decay.

## Time levels and current

Initialize with physical velocities, positions and seed fields at `t = 0`.
At an established step, gather `Eⁿ` and centered `Bⁿ` at `xⁿ`. The Lorentz
kick advances from the preceding to the outgoing half-level. At that same
position, use its outgoing velocity and gathered fields to evaluate the drag
invariant and apply the drag over `h = dt`. This is a Lorentz-then-drag split
with a frozen rate. No higher-order source accuracy is claimed.

The first field step backs up the Lorentz velocity and magnetic field before
the kick. Since the supplied physical particle state starts at time zero,
the first outgoing particle sample accounts radiation over `h/2`. Established
outgoing velocity samples are a full interval apart. The source clock records
completed field boundaries `tⁿ`. After the first step the mechanical ledger
accounts for drag through the carried velocity time `tⁿ - h/2`.

The cooled velocity drives the actual wrapped displacement during the
interval, the recorded midpoint current and endpoint charge. The canonical
continuity correction and Maxwell update then use those particle sources.
The drag does not change charge, marker weight or provenance. With every
`K = 0`, the wrapper delegates to the bare canonical EMPIC candidate and the
ledger stays zero. A zero timestep validates the ready state without moving
or accounting anything.

## Mechanical accounting

For each marker let `v₀` and `v₁` be the represented velocities immediately
before and after the drag operation, with `sᵢ = |vᵢ|²` and
`rᵢ = sqrt(1 - sᵢ/c²)`. Using the original marker weight and physical mass,
the signed sink receipt is

```text
ΔK = (m*w) * (s₀ - s₁) / (r₀*r₁*(r₀ + r₁))
ΔP = (m*w) * (v₀ - v₁)/r₀ + v₁*ΔK/c²
```

These are the local kinetic energy and momentum losses from the drag.
The formulas eliminate subtraction of separately rounded Lorentz energies.
The ledger resolves exact velocity differences and relativistic gaps from
the stored IEEE operands, rounds the roots and per-marker receipt at a
private 256-bit precision, and sums the resulting dyadic receipts exactly.
Its `last` and `total` records each contain `energy` and signed 3V `momentum`.
The electromagnetic diagnostics also report the ledger and source clock.
The mechanical sink measures the represented drag map separately from the
Lorentz kick and field update. It supplies no radiation spectrum, photon
transport, electromagnetic recoil field or conservation certificate for an
entire field–particle step.

## Failure and restart

The stage holds the predicted positions, velocities, charge/current and
Maxwell fields in the canonical private EMPIC candidate. The source receipt,
clock and physical state publish together after the complete interval has
passed. A rejected source or field operation preserves the prior public
state and ledger. Reuse restarts from the public boundary. The source uses
no random draws or callbacks.

`save_checkpoint` and `archive_run` write a distinct `:radiating_empic`
schema 1 payload with the canonical relativistic collection checkpoint,
fixed source coefficients and interval, completed source clock and ledger.
Restore requires the same configuration and ordered population counts and
q/m. The field clock must match the fixed sequence of represented timesteps.
Restore preserves the saved staggered fields and current along with the ledger and prepares future candidates from that state. The serialized ledger
is completed history. The prior source inputs cannot be reconstructed from
the saved endpoint alone. Pass `rng_seed` to the archive API for provenance.

The implementation has been source-reviewed. Numerical and restart behavior
still require independent acceptance, including zero-source equivalence,
field-coupled cooling and current, rollback, and interval refinement.
