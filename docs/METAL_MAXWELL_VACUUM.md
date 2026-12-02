# Resident Metal Maxwell vacuum

`metal_maxwell_vacuum` advances both transverse electromagnetic polarizations
on a periodic one-dimensional Float32 Yee grid. The electric pair `(Ey, Ez)`
lives at the integer nodes and the magnetic pair `(By, Bz)` at the half-cell
faces to their right. Units use `ε₀ = 1` and `μ₀ = 1/c²`. Longitudinal fields,
currents and particles are outside this field-only model.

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

The optional seed pairs may be ordinary CPU vectors or private Float32
Metal vectors on the bound device. The constructor owns independent copies
and initializes omitted pairs to zero. The returned state is ready to step.
Use `step!(st)` or `step_maxwell!(st, dt)` with the construction timestep.
Refetch `st.fields.E` and `st.fields.B` after an accepted step or restore
because publication swaps device buffers. Operations use the task's bound
Metal device. Concurrent direct field edits are unsupported.

## Staggering and timestep

Write `D+ a[i] = a[i+1] - a[i]` and `D- a[i] = a[i] - a[i-1]`
with periodic indexing. The two magnetic kicks add
`α*(D+ Ez, -D+ Ey)` to `(By, Bz)`; the electric drift between them adds
`β*(-D- Bz, D- By)` to `(Ey, Ez)` using the half-step magnetic field.
The timestep `h` must lie strictly below the shared Yee bound
`maxwell_cfl(st)`. The host rounds the coefficients
`α = h/(2dx)` and `β = h*c²/dx` once to Float32 from the original stored
parameters and also requires `2αβ < 1` after rounding. For either
polarization the ideal represented-coefficient dispersion satisfies
`sin²(ωh/2) = 2αβ*sin²(k dx/2)`.

Metal kernels evaluate the staged differences, products and updates in the
native normal-or-zero Float32 domain. Nonfinite values, nonzero subnormal
results and unresolved underflow reject the step, including when the final
expression could have been represented after wider intermediate arithmetic.
The fixed timestep, shape, device and clock are checked. Only the scalar
status reaches the host during a normal step. The fields and clock publish
together after device completion, so a numerical rejection leaves the
accepted state intact.

## Diagnostics and restart

The explicit host diagnostic reports the synchronized physical electric and
magnetic energies and transverse component means. It also reports the
modified energy of the exact staggered map with its stored coefficients,

```text
dx/2 * [Σ E² + β/(2α) Σ B² - αβ/2 Σ (D+ E)²] .
```

The physical magnetic energy uses the configured `c²`; the modified energy
uses the effective squared speed `β/(2α)`. The modified form is positive
definite at the admitted stability bound, and ideal fixed-step vacuum
evolution conserves it. Rounding in the actual stages can change it.
Diagnostics evaluate the stored fields with exact host accumulation.

`save_checkpoint` and `load_checkpoint!` store or restore the synchronized
fields and fixed clock. `archive_run(path, st; rng_seed=...)` and
`load_archive!` use the checksummed run container. The seed is archive
provenance. A destination must have matching grid, speed and step
configuration. A restore validates the incoming field inventory,
independent vectors, numeric domain and exact replay of the represented
clock, then prepares and checks all device arrays before publishing.
Snapshots and persistence explicitly move the four owned arrays.

Apple GPU qualification still needs both traveling-wave polarizations,
the periodic seam and shortest modes, long-time modified energy, fault
rollback, raw/archive continuation, and resource measurements on device.
