# Distributed mixed Hall field operators

These are the MPI pencil versions of the [serial mixed Hall
operators](MIXED_HALL_OPERATORS.md): a D2 or D3 grid with SBP finite
differences along a bounded x axis and Fourier derivatives along periodic
transverse axes. They advance the magnetic field, and optionally scalar
electron pressure, for prescribed ion moments. The
[live-ion model](DISTRIBUTED_MIXED_HALL_PIC.md) uses the same field advance.

`test/mpi/pencil_mixed_hall.jl` compares the derivatives with known fields, and the
Hall rate, the boundary penalty and the projection with the serial versions.
`test/mpi/pencil_mixed_hall_step.jl` compares single advances of the field.

## Grid and operators

Load MPI, PencilArrays and PencilFFTs with HybridPlasmaPIC and call
`distributed_mixed_shock_operators(n, L; comm)` on every rank with the same
2- or 3-tuple shape and Float32 or Float64 lengths. x needs at least three
nodes. Each rank owns complete x lines for one transverse tile, so both x
faces are split transversely and the x stencil needs no halo. Process grids
that leave a pencil empty are rejected.

`distributed_field(op)` allocates a zeroed scalar field on the local pencil;
use `PencilArrays.global_view(field)` for global logical indices. Vector
operands always have three components, even in 2D.

The collective operators are `mixed_gradient!` (one component per spatial
dimension), `mixed_curl!`, `mixed_divergence!` and
`mixed_derivative_transpose!` (Euclidean transpose, as in serial). Outputs
need independent storage on the same pencil and are written only after every
rank succeeds. The operator object and each workspace serve one caller at a
time.

Discretization:

- x: serial SBP-(2,1) stencil with endpoints at `0` and `Lx`; norm `H = dx`
  in the interior and `dx/2` at each face.
- transverse: odd Fourier symbol with the even Nyquist mode zeroed, applied
  through PencilFFTs transposes (identity along x). No field is gathered.

## Hall stage and boundary work

Allocate `distributed_mixed_hall_workspace(op)` and call

```julia
mixed_hall_rhs!(rate, B, n, ui, physics, op, work; pressure)
```

collectively. It computes

```text
J    = curl B
E    = -ui × B + (J × B)/n - grad(pe)/n
rate = -curl E
```

Use grid-precision `IsothermalElectrons` (omit `pressure`) or
`EvolvingElectrons` with a strictly positive stage `pressure`. The model
requires `η = ηH = de2 = 0` and `n ≥ nfloor`. Ohm products
outside the normal range are recomputed exactly and rounded once. A field that
underflows as a whole rejects on every rank, for any layout.

Every rank supplies three output fields to `mixed_hall_rhs!`. The ranks check
the output storage and agree on the same magnetic targets and penalty speeds
before computing the rate. A rejected call leaves all three outputs unchanged.

The report borrows derived fields from `work` until its next use and holds
the global magnetic budget, computed from exact sums with the SBP x norm and
outward face signs (low face `-x`, high face `+x`):

```text
magnetic_power    = ∫ B · rate
current_work      = ∫ J · E
outward_poynting  = outward_poynting_low + outward_poynting_high
identity_residual = magnetic_power + current_work + outward_poynting
```

The residual measures single-stage discretization and rounding only.
`mixed_magnetic_rate_budget(B, E, J, rate, op)` evaluates the same budget for
arbitrary fields.

## Tangential magnetic boundary penalty

`distributed_mixed_hall_sat_workspace(op; targets, sat_speeds)` makes
`mixed_hall_rhs!` add a tangential simultaneous-approximation-term (SAT)
penalty. `targets` is a pair of `(By, Bz)` targets and `sat_speeds` a pair of
nonnegative speeds, low x first; values are finite, grid precision and equal
on every rank. On each face with nonzero speed the tangential rows gain

```text
-speed * (B_t - target) / H_x,   H_x = dx/2
```

The normal component and interior rows get no penalty. As in serial, the
penalty is rounded first and then added to the Hall rate.

The report holds the raw Hall report in `hall`, the combined `rate`, and a
`budget` with per-face `ideal_sat_work`, `sat_work` (after rounding),
`sat_rounding_work` (their difference) and `assembly_work` (rounding of the
combined rate):

```text
budget.magnetic_power = hall.budget.magnetic_power
                      + Σ budget.sat_work + Σ budget.assembly_work
```

A zero target only removes magnetic energy; a nonzero target can add or
remove it.

## Perpendicular field and rate projection

Allocate `distributed_mixed_hall_projection_workspace(op)` and call
`project_mixed_field!(out, B, op, work)` for a field or
`project_mixed_rate!(out, rate, B, op, work)` for a rate. Tolerance controls
match serial.

The projection sets normal `B` to zero at both x faces and removes divergence
and face currents, targeting the same perpendicular space as the serial
solver. Dependent rows (DC and even-Nyquist null modes) are excluded by global
transverse parity. The [direct mode solver](MIXED_HALL_OPERATORS.md#perpendicular-projection)
runs on full x lines after one more transpose of the transverse Fourier modes, with
fresh checks of divergence and both face currents on the stored result. Field reports include orthogonality and energy; rate
reports include the change in magnetic power. A failed check leaves the
output untouched.

[`benchmark/mixed_hall_projection.jl`](../benchmark/mixed_hall_projection.jl) compares the
direct solver with the iterative one it replaced. On
[4 ranks at `5b151662`](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/50477885145/job/155753284445) the median field projection took:

| Cells | Precision | Iterative | Direct |
|---|---|---|---|
| 9×8 | Float32 | 11.7 ms | 1.33 ms |
| 9×8 | Float64 | 35.0 ms | 1.12 ms |
| 33×16 | Float32 | 43.9 ms | 4.16 ms |
| 17×8×8 | Float32 | 143 ms | 12.0 ms |
| 65×16×16 | Float64 | rejected by its gates | 603 ms |

The iterative solver also failed its gates on every other tested combination. The direct
solver passed all of them. With
[8 ranks](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/50477885145/job/155753284021)
on the same kind of hosted runner, the 9×8 projection fell from 16.5 s to 0.33 s in Float32
and from 48.6 s to 0.40 s in Float64.

On 65×16×16 cells in Float64, one RK4 advance took
[56 ms and 13 MB per rank on 4 ranks](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/50485321786)
at `682e983b`, and 120 ms and 28 MB on one rank.

The same benchmark compares each advance with `682e983b`. On
[4 ranks at `05385355`](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/50675031906/job/156367512098),
with identical results, the medians in Float64 were:

| Advance | 65×16 at `682e983b` | 65×16 now | 65×16×16 at `682e983b` | 65×16×16 now |
|---|---|---|---|---|
| Projection | 0.67 ms | 0.52 ms | 4.21 ms | 2.38 ms |
| RK4 | 8.14 ms | 4.82 ms | 54.2 ms | 25.3 ms |
| Evolving pressure | 23.4 ms | 5.48 ms | 127 ms | 29.9 ms |
| Conduction | 153 ms | 6.29 ms | 2,010 ms | 40.2 ms |
| Aligned conduction | 313 ms | 7.22 ms | | |
| Thermostat | 114 ms | 6.16 ms | | |
| Finite bath | 10.7 ms | 6.74 ms | | |
| Complete PIC step | 21.7 ms | 18.2 ms | | |

On grids of about 1,000 cells or more, conduction was 18 to 62 times faster in both
precisions, and 2 times faster on 9×8 cells. The complete PIC step gained 1.2 to 1.6 times.

Small grids gain nothing from more ranks. The table gives the fastest of five samples in
Float64 on hosted runners at `ccc9e097`, with [one rank](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/51212614452) and with
[4 ranks](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/51212619601). The controlled step has conducting electrons and
passes its error test without a refinement.

| Operation | Cells | 1 rank | 4 ranks |
|---|---|---|---|
| RK4 | 9×8 | 1.05 ms | 4.30 ms |
| RK4 | 65×16×16 | 46.4 ms | 31.4 ms |
| Conduction | 65×16×16 | 85.8 ms | 53.2 ms |
| Complete PIC step | 65×16 | 8.75 ms | 9.83 ms |
| Controlled PIC step | 9×8 | 5.19 ms | 17.3 ms |
| Controlled PIC step | 65×16 | 20.5 ms | 27.3 ms |
| Controlled PIC step | 17×8×8 | 27.9 ms | 34.9 ms |

## Magnetic RK4 advance with prescribed moments

```julia
work = distributed_mixed_hall_step_workspace(op; targets, sat_speeds)
advance_mixed_hall_field!(out, B, n, ui, physics, op, work, dt)
```

`physics` is a grid-precision isothermal `HybridModel` with
`η = ηH = de2 = 0`; SAT controls default to zero. `n` and `ui` are held fixed
for the step, the input `B` must pass the projection's state check, and `dt`
must be positive. Each of the four RK stages forms the Hall rate, adds SAT and
projects the rate; stage fields and the endpoint use exact RK4 affine
combinations and are projected. `out` may be the input `B` itself. Nothing is
published until the endpoint projection and ledger succeed.

The report gives the duration, magnetic energy before and after, and signed
`field` and `faces` ledgers weighted by `dt * (1, 2, 2, 1) / 6`: Hall power,
current work, outward Poynting power, SAT work, rate-projection work,
assembly rounding, the RK defect and endpoint projection work, split by low
and high face. The explicit timestep limits of the serial solver apply; the
algebraic checks say nothing about stability.

## Coupled scalar electron pressure

For grid-precision `EvolvingElectrons`, add
`electron_inflow_pressure = (low, high)` to the step workspace and call

```julia
advance_mixed_hall_field!(out_B, out_pe, B, pe, n, ui, physics, op, work, dt)
```

Face pressures and every stage pressure must be finite and positive. With
`ue = ui - J * ninv` each stage uses

```text
∂pe/∂t = -γ div(pe ue) + (γ - 1) ue · grad(pe)
```

At the x faces the outward normal flux uses the upwind pressure (configured
inflow pressure or local pressure), giving enthalpy flux
`γ pe_upwind n·ue / (γ - 1)` per face area. The step workspace takes
`specular_faces = (low, high)` for faces that reflect every ion. Supply the
same pair of Boolean values on all ranks at construction and use workspaces
with that same policy throughout an advance. At a specular face the
electrons cross only with the current, so `ue` is `-J * ninv` and the
pressure is the local one. B and `pe` share the RK4 stages,
publish together, and either may update in place.

### Boundary heat

Workspace keywords (all values finite, grid precision, equal on every rank;
a nonzero input that rounds to zero is rejected):

- `electron_outward_heat_flux = (low, high)`: constant flux per unit area.
  Positive removes energy. The pressure rate gains `-(γ - 1) q_out / H` on
  face nodes.
- `electron_thermal_bath = (low, high)`, each face one of
  - `(coefficient = g, temperature = Θb)`: Robin exchange with inward power
    `A g (Θb - pe/n)` per node (`A` the transverse cell area); the
    temperature may also relax (see the
    [serial guide](OPEN_HALL_EVOLVING_PRESSURE.md));
  - `(outward_flux = q,)` or `(outward_flux = (intercept = q0, slope = q1),)`;
  - `nothing` for insulation.

  The two keywords may be combined if they set different faces.

For an affine or relaxing law pass the opening `source_time` (integer,
rational or binary float, e.g. `source_time = 0`) to
`advance_mixed_hall_field!`. Stages sample the law at `t`, `t + h/2` (twice)
and `t + h`. The caller owns the source clock between calls.

### Interior conduction

`electron_conductivity` accepts:

- `κ`: constant isotropic conduction;
- `(κx, κy)` or `(κx, κy, κz)`: fixed-axis conduction;
- `(parallel = κ∥, perpendicular = κ⊥, reference_temperature = Θref,
  magnetic_scale = B0)`: field-aligned conduction with
  `0 ≤ κ⊥ ≤ κ∥`, `Θref > 0`, `B0 > 0`, capped by
  `min(1, (Te/Θref)^(5/2))` and using the stage magnetic field (smooth
  isotropic limit at zero field). See the
  [field-aligned law](OPEN_HALL_EVOLVING_PRESSURE.md#field-aligned-conductive-heat-flux).
  Add finite positive `electron_mass` and `alpha` together to saturate the
  flux. [Free-streaming cap](OPEN_HALL_EVOLVING_PRESSURE.md#saturated-field-aligned-heat-flux)

Constant conduction moves power across each node pair toward the colder node
using `Te = pe/n`, with the serial edge weights. Normal edges stop at the x
faces; transverse edges wrap. Decomposed axes exchange only the neighbouring
pressure and density planes, and the field-aligned stencil returns signed
transpose contributions so corner cross terms are kept. Every edge stores one
heat transfer as a pair of Float64 numbers with a relative error of a few units of
2⁻¹⁰⁶. Both of its nodes read that pair with opposite signs, so conductive powers
sum exactly to zero. The stored pressure rate is the exact sum of its terms, rounded
once. Entropy terms are nonnegative pairs, and Robin powers are rounded to 128 bits, so
receipts do not grow with the grid. The serial model uses the same kernel and gets
the same bits for equal inputs.
Saturation uses the owned node's stage pressure and temperature to compute
`c = alpha * pe * sqrt(Te / electron_mass)`. Each forward or backward flux
vector `q` is multiplied by `c / (c + sum(abs, q))` before sending its edge
transfers. The transpose exchange and uncapped timestep bound apply.
Robin and prescribed heating each use their own x-face law.

Stability is checked at every node; the inequality is strict for
field-aligned conduction or when any Robin thermostat is active:

```text
dt (γ - 1) C / n ≤ 1
constant:      C = m_x κx / (dx H) + 2 Σ_d κ_d / dx_d²
field-aligned: C = S (m_x / H + 2 Σ_d 1/dx_d),  S = 4 κ∥ Σ 1/dx_d
```

`m_x` is 1 at an x face and 2 inside; transverse sums skip singleton axes. A
thermostat adds `g/H` to `C` on its face.

### Thermal report

`report.thermal` gives the SBP energies of `pe/(γ - 1)` at both ends,
RK-integrated pressure work, signed low/high enthalpy, and spatial and
time-integration defects.

- `report.thermal.conduction`: `energy_defect`, `ideal_entropy`,
  `represented_entropy`.
- `report.thermal.boundary_heat`: low/high pairs of `ideal_outward`,
  `represented_inward` and `storage_defect` (their signed sum); Robin and
  affine faces also give positive `ideal_inward` and `ideal_removed` stage
  sums. Robin faces add the gas-plus-bath entropy `W (1/Θ - 1/Θb)`.

The workspace is scratch. After restoring your own B and `pe`, rebuild a
workspace with the same configuration.
