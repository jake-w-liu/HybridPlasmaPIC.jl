# Distributed mixed Hall field operators

Load `PencilArrays` and `PencilFFTs` with HybridPlasmaPIC to use
`distributed_mixed_shock_operators(n, L; comm)`. Supply the same two- or
three-dimensional shape and a tuple of Float32 or Float64 lengths on every
rank. There are at least three nodes in x. Each rank owns full x lines for one
disjoint transverse tile. Both physical x faces are therefore partitioned
transversely. The backend rejects process grids that would create empty
physical or intermediate pencils.

`distributed_field(op)` allocates a zeroed scalar field on the local physical
pencil. Use `PencilArrays.global_view(field)` to write or read the rank's
tile by global logical indices. All vector operands have three components,
including in 2D. `mixed_gradient!` returns one component per spatial
dimension. `mixed_gradient!`, `mixed_curl!`, `mixed_divergence!` and
`mixed_derivative_transpose!` are collective. The transpose uses the ordinary
Euclidean inner product, as in the serial operator. Outputs need independent
storage on the same physical pencil. Public outputs are copied after all ranks
complete the operation. The operator and each Hall workspace are single-caller.

The x derivative uses the serial SBP-(2,1) stencil with physical endpoints at
`0` and `Lx`. Its norm is `dx` in the interior and `dx/2` at each endpoint.
The native pencil FFT plan applies the identity along x and transforms the
periodic axes. Transverse differentiation uses the odd Fourier symbol from the
serial mixed operator, with zero even Nyquist. Transposes redistribute the
periodic transforms without gathering physical fields. Full local x lines
eliminate normal stencil halo traffic under this ownership arrangement.

## Hall stage and boundary work

Allocate a reusable workspace with `distributed_mixed_hall_workspace(op)`.
Call `mixed_hall_rhs!(rate, B, n, ui, physics, op, work; pressure)` on all
ranks. It computes `J = curl B`, then
`E = -ui × B + (J × B)/n - grad(pe)/n` and `rate = -curl E`.
Use the grid-precision `IsothermalElectrons` closure with the pressure keyword
omitted, or `EvolvingElectrons` with the strictly positive stage pressure
supplied. The model requires original `η = ηH = de2 = 0` and density at least
`nfloor`. Recovery of a differentiated original product from a ranged local
Ohm result is outside this stage's supported range. If any rank encounters
that source case, all ranks reject before publishing a rate.

The report borrows its derived fields from `work` until the next use. It
includes the communicator-wide magnetic rate budget. The local volume sums
apply the SBP x norm. Each local face term uses the outward sign and transverse
area, with the low face using `-x` and the high face using `+x`. Exact sums of
the represented field products produce

```text
magnetic_power = integral B · rate
current_work = integral J · E
outward_poynting = outward_poynting_low + outward_poynting_high
identity_residual = magnetic_power + current_work + outward_poynting
```

Only fixed-size tuples of exact scalar contributions are exchanged for this
ledger. The residual includes the represented derivative and field arithmetic
at a single stage. Time integration has its own energy error.
`mixed_magnetic_rate_budget(B, E, J, rate, op)` can evaluate the same ledger
outside the Hall stage.

## Integration and validation scope

This entry point computes the raw magnetic source. A distributed open-Hall
advance still needs the constrained field/rate projection and SAT stages
described in [the serial mixed Hall guide](MIXED_HALL_OPERATORS.md), particle
gather and deposition on the mixed mesh, boundary particle and reservoir
ownership, and rollback and restart for those coupled stages.

Actual MPI acceptance should compare serial and distributed D2/D3 operators
and Hall sources in both precisions. It should cover a nonuniform transverse
partition, one- and multiple-rank layouts, SBP boundary and Euclidean adjoint
identities, transverse odd/even and singleton modes, curl divergence, and the
separate signed face budgets. A rank-local invalid operand or late Hall
source event should reject on all ranks with every caller-owned output
unchanged. This implementation has received source review only.
