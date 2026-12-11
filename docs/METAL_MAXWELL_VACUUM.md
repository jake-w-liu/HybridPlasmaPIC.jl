# Resident Metal Maxwell vacuum

`metal_maxwell_vacuum` advances both transverse electromagnetic polarizations
on a one-dimensional periodic or stationary PEC Float32 Yee grid on an Apple
GPU (Metal extension). The electric pair `(Ey, Ez)` lives at the integer nodes and the
magnetic pair `(By, Bz)` at the half-cell faces to their right. Units use
`ε₀ = 1` and `μ₀ = 1/c²`. There are no longitudinal fields, currents or
particles; [Metal Yee EM PIC](METAL_YEE_ELECTROMAGNETIC.md) adds them.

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

Signature: `metal_maxwell_vacuum(g::YeeGrid{1,Float32}; dt, c=1, E=nothing, B=nothing)`.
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
`:metal_maxwell_vacuum_d1`, schema 1 for periodic or schema 2 for PEC. The
seed is provenance only. A restore needs the same grid and boundary policy,
`c` and `dt`; it validates the fields and replays the
clock before publishing.

The `test/` suite has no runtime test of this model; it needs a Metal device.
