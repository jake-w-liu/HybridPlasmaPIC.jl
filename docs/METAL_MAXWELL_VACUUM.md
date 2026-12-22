# Resident Metal Maxwell vacuum

`metal_maxwell_vacuum` advances both transverse electromagnetic polarizations
on a one-dimensional periodic or stationary PEC Float32 Yee grid on an Apple
GPU (Metal extension). The electric pair `(Ey, Ez)` lives at the integer nodes and the
magnetic pair `(By, Bz)` at the half-cell faces to their right. Units use
`ε₀ = 1` and `μ₀ = 1/c²`. The field-only model supports an optional prescribed
transverse current in conductive PEC runs. [Metal Yee EM PIC](METAL_YEE_ELECTROMAGNETIC.md)
adds longitudinal fields and particle coupling.

```julia
using HybridPlasmaPIC
import Metal

n = 128
grid = YeeGrid((n,), (1.0f0,); boundaries = (:periodic,))
ey = [sinpi(2.0f0 * Float32(i) / n) for i in 0:n-1]
st = metal_maxwell_vacuum(grid; dt = 0.004f0, E = (ey, zeros(Float32, n)))
step!(st)
diagnostics = metal_maxwell_vacuum_host_diagnostics(st)
save_checkpoint("metal-vacuum.jls", st)
```

The constructor also accepts `c`, `E`, `B`, `conductive_layer` and
`prescribed_current` keywords.
Seed pairs may be CPU vectors or private Float32 Metal vectors on the bound
device; the constructor copies them and zero-fills omitted pairs. Advance with
`step!(st)` or `step_maxwell!(st, dt)`; `dt` must equal the construction step.
Each step swaps device buffers, so refetch `st.fields.E` and `st.fields.B`
after a step or restore. Concurrent direct field edits are unsupported.

Use `YeeGrid((n,), (L,); boundaries=(:pec,))` for a stationary conducting
interval. The two electric arrays then have `n+1` entries, with homogeneous
tangential traces at both ends. Both magnetic arrays have `n` half-cell
entries.

## Staggering and timestep

With periodic differences `D+ a[i] = a[i+1] - a[i]` and `D- a[i] = a[i] - a[i-1]`,
one step is a magnetic half-kick, an electric drift and a second magnetic
half-kick:

```text
(By, Bz) += α (D+ Ez, -D+ Ey)        α = h/(2dx)
(Ey, Ez) += β (-D- Bz, D- By)        β = h c²/dx
```

`α` and `β` are rounded once to Float32. The step `h` must be strictly below
`maxwell_cfl(st)`, and the rounded coefficients must satisfy `2αβ < 1`. The
discrete dispersion relation for either polarization is
`sin²(ωh/2) = 2αβ sin²(k dx/2)`. For PEC the forward difference pairs actual
adjacent electric nodes, and the electric update acts at interior nodes.
The endpoint zeros remain fixed, and the coefficients obey the same bound.

Kernels run in normal-or-zero Float32: a nonfinite value, a nonzero subnormal
or an unresolved underflow rejects the step. Fields and clock are published
together only after the device finishes, so a rejected step leaves the
accepted state unchanged.

## Conductive layer on the PEC vacuum

On a stationary PEC grid, `conductive_layer` can prescribe a quadratic or
cubic conductivity profile on either end of the interval.

```julia
grid = YeeGrid((128,), (1.0f0,); boundaries = (:pec,))
st = metal_maxwell_vacuum(grid; dt = 0.004f0,
    conductive_layer = (cells = ((8, 12),), peak_rate = ((20.0f0, 30.0f0),)))
```

The optional `profile=:cubic` selects the cubic profile. The widths must
leave at least one interior cell. A disabled face uses zero width and zero
rate. Two disabled faces use the undamped PEC policy. The constructor
requires `dt*maximum(peak_rate[1])/4 < 1` in addition
to the vacuum stability bounds. Each step applies a Cayley half step, the
ordinary PEC magnetic/electric/magnetic update, and a second Cayley half step.
The node and face factors `(1-r)/(1+r)`, with `r = dt*conductivity/4`, are
rounded once to Float32. A product that falls outside the native range
rejects the whole candidate, including the conductive ledger.

The `conductive_layer` diagnostics record the two nonnegative
`last_losses`, the signed `last_vacuum_defect` from the intervening Yee step,
and their cumulative values. These use the physical quadratic
`dx*(Σ E² + c² Σ B²)/2`, with the zero PEC node traces. In a source-free run
`current_energy + total_loss - initial_energy = total_vacuum_defect` exactly.
The physical PEC wall flux is zero. The vacuum modified energy remains a
separate diagnostic.

Each represented Float32 square is reduced in exact base-`2^8` digits on
the device. At most `2*(n+1)` digits contribute to a lane, within the checked
UInt32 headroom at the supported grid size. Only the fixed 560-counter
energy receipt and scalar status are read on the host during a step. The
diagnostics include the maximum coefficient errors on the nodes and faces
and separate energy bounds for coefficient rounding and multiplication
rounding at the two damping stages. The bounds use their actual input
energies and the native normal-or-zero product policy.

### Prescribed transverse current

```julia
st = metal_maxwell_vacuum(grid; dt = 0.004f0, prescribed_current = true,
    conductive_layer = (cells = ((8, 12),), peak_rate = ((20.0f0, 30.0f0),)))
iy = Metal.MtlArray{Float32,1,Metal.PrivateStorage}(iy_host)
iz = Metal.MtlArray{Float32,1,Metal.PrivateStorage}(iz_host)
step!(st; current_impulse = (iy, iz))
```

The grid must be stationary PEC with an active layer. Both components have
`n+1` nodes, finite normal-or-zero Float32 values, and zero at both walls.
Use time-integrated currents `I = ∫J dt` in the model's normalization.
Omitting the impulse gives zero drive for that step. The state stages a copy
on its bound device. The caller's vectors must be separate from the state's
device storage and remain unchanged until the operation finishes.

The electric drift subtracts `I` at interior nodes before the closing
magnetic half-kick. The net PEC wall flux and charge source are zero. The
signed work delivered to the prescribed current is
`W_J = dx/2*Σ I⋅(E_before + E_after)`, with both electric time levels taken
inside the damping halves. The step reports `last_source_work`, and the
cumulative balance is

```text
current_energy + total_loss + total_source_work - initial_energy = total_vacuum_defect
```

Positive `W_J` is work delivered to the current. Negative `W_J` supplies
energy to the fields. The vacuum defect includes the signed residual of the
represented update after accounting for current work. Exact product sums
use 280 fixed UInt32 counters, with separate signs and electric time levels
to fit the existing per-lane bound. Ordinary stepping copies only those
counters, the layer receipt and status to the host.

## Diagnostics and restart

`metal_maxwell_vacuum_host_diagnostics(st)` reports, with exact host sums,
`electric_energy`, `magnetic_energy`, `total_energy`, `modified_energy` and
the component means `electric_mean` and `magnetic_mean`. PEC runs also report the exact zero
`outward_poynting_flux` pair. The PEC electric mean is the volume mean with
zero boundary values. The modified energy

```text
dx/2 [Σ E² + β/(2α) Σ B² - αβ/2 Σ (D+ E)²]
```

is positive definite below the stability bound and is conserved by the exact
fixed-step map, using periodic differences or actual PEC edges. Float32
rounding in the stages can change it.
`metal_maxwell_vacuum_host_snapshot(st)` copies the fields to the host.

`save_checkpoint`/`load_checkpoint!` and `archive_run(path, st; rng_seed)`/
`load_archive!` store the fields and clock as integrator
`:metal_maxwell_vacuum_d1`, schema 1 for periodic, schema 2 for undamped PEC,
schema 3 for PEC with a conductive layer, or schema 4 for a driven layer.
The seed is provenance only.
A restore needs the same grid, boundary and layer settings, `c` and `dt`.
Schemas 3 and 4 save the latest opening fields and the signed ledger.
Schema 4 also saves the latest accepted impulse. Restore replays the damping,
Yee and prescribed current stages on the device and checks the last signed
receipt and closing field bits before publishing. All schemas replay the clock.

`test/device/metal_maxwell_vacuum.jl` compares three steps with a second program
in rational numbers: periodic, between walls, with a graded layer, and with a
prescribed current and active damping. It also covers the ledger of the layer, raw
and archive restart, refused currents and a step beyond the native range.
The [device workflow](../.github/workflows/devices.yml) runs it on request
on a hosted Mac with a virtual Apple GPU. The speed and memory use on a physical
Apple GPU are not measured yet.
