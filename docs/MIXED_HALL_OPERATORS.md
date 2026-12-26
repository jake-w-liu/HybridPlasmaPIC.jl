# Mixed Hall operators and constrained field projection

These CPU Float32/Float64 operators work on a domain with an SBP
(summation-by-parts) x interval and periodic transverse axes. They supply
derivatives, the raw Hall induction rate, a magnetic energy ledger and a
divergence-free projection. They hold no time step, particles or boundary
sources: [`OpenHallHybrid`](OPEN_HALL_HYBRID.md) builds its serial model on
them, and [distributed mixed Hall operators](DISTRIBUTED_MIXED_HALL_OPERATORS.md)
are the MPI pencil counterpart.

## Operators

`MixedShockOperators(n, L)` supports D = 2 or 3; vector fields always have
three components. x uses the SpectralOperators `SBP1D` operator with
`dx = Lx/(nx-1)` and `nx ≥ 3`; transverse axes use cached
`FourierDerivYWorkspace`s with spacing `Ld/nd`. The derivative is zero for
the Nyquist mode of an even-length axis and on a single-node axis.

`mixed_gradient!`, `mixed_curl!`, `mixed_divergence!` and
`mixed_derivative_transpose!` write complete outputs. The SBP norm is
`Hx = dx·Qx` with `Qx = diag(1/2, 1, …, 1, 1/2)`, and the Euclidean transpose
is formed from the forward derivative:

```text
Dxᵀ a = −Qx Dx(Qx⁻¹ a) + (E/dx) Qx⁻¹ a,   E = diag(−1, 0, …, 0, 1)
Dyᵀ = −Dy,   Dzᵀ = −Dz
```

## Hall induction rate and energy ledger

`mixed_hall_rhs!(out, B, n, ui, physics, op, work; pressure=nothing)` with
`work = MixedHallWorkspace(op)` computes

```text
J = curl B,   E = −ui×B + (J×B)/n − ∇pe/n,   out = −curl E
```

`n` and `ui` are the ion density and velocity. With grid-precision
`IsothermalElectrons` or `PolytropicElectrons` the method forms `pe` from `n`.
With `EvolvingElectrons` pass the stage `pressure` (strictly positive). `physics` must have
`η = ηH = de2 = 0`, and `n ≥ nfloor` everywhere; density is never clipped.
Ohm products outside the normal range are recomputed exactly and rounded once.
Any nonfinite intermediate, or an Ohm field that underflows as a whole, rejects
the call. The returned E, J, pe, ∇pe, 1/n
and rate arrays are borrowed workspace buffers, valid until the next call.

`mixed_magnetic_rate_budget(B, E, J, rate, op)` (also part of the RHS report)
evaluates, in exact rational arithmetic over the stored values and SBP
quadrature, the magnetic power, `J·E`, the outward Poynting flux at each x face
and their signed residual. The residual is reported, not assumed zero. The
ledger is not a full coupled energy or stability theorem.

## Perpendicular projection

`project_mixed_field!(out, B, op, work)` and
`project_mixed_rate!(out, rate, B, op, work)` with
`work = MixedHallProjectionWorkspace(op)` project onto

```text
V = {v : div v = 0,  vx = 0 and (curl v)x = 0 at both x faces}
```

which includes all transverse modes, including DC and Nyquist. With
`MixedHallProjectionWorkspace(op; free_current)`, a current may cross the marked faces. Normal face
values are removed structurally. With `G = (dx·div, dx·face normal curl)` and
`Q = I₃ ⊗ Qx`, the removed part `c` is the smallest field in the Q norm with

```text
K G c = K G Rn v
```

where `K` drops one row per exact dependency: the first odd and first even x
row of each joint transverse null class in the divergence block, and the first
row of each class on each face. The choice is deterministic; there is no
numerical rank cutoff.

The norm and the removed faces depend on x only, so each transverse Fourier
mode is independent. Within a mode the normal and the tangential part of `c`
each solve a positive tridiagonal system on the odd and on the even x nodes
(`src/fields/mixed_mode_projection.jl`). The solve is direct, costs
`O(N log N)`, and eliminates without subtraction, so long waves keep
their accuracy. Before it, the dropped rows take the values that make the
rounded right-hand side consistent.

A projection succeeds only if every gate passes; otherwise it throws
`MixedHallProjectionError` before writing `out`. The gates are:

- `solve.equation`: the residual of the retained rows within tolerance,
  observed on the stored `c`.
  `solve.full_equation` (all original rows) is reported as a diagnostic only.
- Direct divergence and normal-current checks on the whole candidate, scaled
  by `gdiv = dx(2/dx + Σ|ky| + Σ|kz|)` and `gj = dx(Σ|ky| + Σ|kz|)`. Stored
  normal face values must be zero.
- Field projection: Q-orthogonality and no energy increase.
  Rate projection: `B` itself must satisfy the constraints (`state_rtol`,
  `state_atol`), and the change in `dot_Q(B, rate)` is gated.

Keywords and defaults: `rtol = 100eps(T)`, `atol = 0`, `work_rtol = 100eps(T)`,
`work_atol = 0`; the rate projection adds
`state_rtol = 100eps(T)`, `state_atol = 0` and `normal_field = 0`, a uniform normal field that
was subtracted from `B` and still counts in the magnitude of the state. Reports give residuals
and thresholds in normalized Q units.

`solve.equation` is relative to the constraint defects of the input. An input that is
already feasible has only rounding defects, and on grids of several thousand x
cells the rounding of the stored `c` can exceed `100eps(T)` of them. Set `atol` there.

### Rounding an almost admissible rate

The serial solver first subtracts `c` component by component. When the correction is tiny,
some components can round away while others survive. The change in the stored rate may
then do work even though `c` is orthogonal to B. The power check uses the exact difference
of the two stored rates in the SBP product.

If this power check fails after the equation and direct constraints passed, the solver
also considers the original rate `r` as a rounded representation of `r − c`. It requires
all of the following.

- With unit roundoff `u = eps(T)/2`, the error must satisfy
  `‖c‖²_Q ≤ u² (‖r‖²_Q − 2 ⟨r,c⟩_Q + ‖c‖²_Q)`. The right side is the squared
  normwise rounding allowance for `r − c`. All three products are exact.
- The solved correction must pass the same work gate with B.
- The original rate must itself pass the direct divergence, normal-current and
  stored-zero normal-face checks.

The solver keeps `c` and the original equation residual. It recomputes the direct
constraint report, subtraction defect, actual change and power on the rate it will
publish. A failed gate still leaves the output untouched.
`test/fields/mixed_hall_projection.jl` derives the correction for one sine mode and
checks each side of the rounding bound.

## Usage rules

- Inputs are ordinary one-based `Array`s at grid precision, with nearest
  rounding and gradual underflow.
- Inputs, outputs and workspaces must not alias (checked with
  `Base.mightalias`).
- One caller per operator and workspace at a time.
- Workspaces hold no physical state; rebuild them from geometry after a
  restart.

`test/fields/mixed_shock_operators.jl` and `test/fields/mixed_hall_projection.jl`
cover the operators and the projection, and the complete steps in
`test/models/open_hall_*.jl` use them. `test/mpi/pencil_mixed_hall.jl` compares them with their distributed
counterparts.
