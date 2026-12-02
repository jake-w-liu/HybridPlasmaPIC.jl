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

## Tangential magnetic boundary penalty

Use `distributed_mixed_hall_sat_workspace(op; targets, sat_speeds)` in the
same `mixed_hall_rhs!` call to assemble the raw induction and the tangential
simultaneous-approximation-term (SAT) penalty. Supply a pair of `(By, Bz)`
targets and a pair of nonnegative speeds, ordered low x then high x. Values
must be finite, at grid precision, and equal across ranks. The controls stay
fixed for that workspace.

On each active face the stage applies `-speed * (B_t - target) / H_x` to the
two tangential components, where `H_x = dx/2`. The normal component and
interior rows receive zero penalty, as do all rows on a zero-speed face.
The operator uses the same two rounding steps as the serial open Hall
model. It first stores the penalty in grid precision, then adds that value
to the represented raw Hall rate and rounds the combined row. A range error
in either step rejects the call on every rank before publishing the output.

The report contains the raw Hall report in `hall` and the combined borrowed
field in `rate`. The exact `budget` gives `ideal_sat_work` and `sat_work`
at each face, before and after rounding the penalty. `sat_rounding_work`
is their difference. `assembly_work` measures the separate rounding of the
full rate, again per face. Under a zero target the ideal penalty removes
magnetic energy. A prescribed nonzero target can supply or remove energy.
The total represented magnetic power satisfies

```text
budget.magnetic_power = hall.budget.magnetic_power
                      + sum(budget.sat_work) + sum(budget.assembly_work)
```

The raw outward Poynting terms remain in `hall.budget`. The penalty supplies
an additional boundary-work channel. Normal-field and divergence constraints
belong to the subsequent projection.

## Integration and validation scope

These entry points compute the magnetic source through SAT assembly. A
distributed open-Hall advance still needs the constrained field/rate
projection described in [the serial mixed Hall guide](MIXED_HALL_OPERATORS.md),
field/pressure time stages, particle gather and deposition on the mixed mesh,
boundary particle and reservoir ownership, and rollback and restart for those
coupled stages.

Actual MPI acceptance should compare serial and distributed D2/D3 operators
and Hall sources in both precisions. It should cover a nonuniform transverse
partition, one- and multiple-rank layouts, SBP boundary and Euclidean adjoint
identities, transverse odd/even and singleton modes, curl divergence, and the
separate signed face budgets. SAT acceptance should compare both faces against
the serial scalar rows with zero, driven, and absorbing targets, including a
zero-speed face and the exact combined-rate power identity. A rank-local
invalid operand, late Hall source event, or unrepresentable SAT or combined
row should reject on all ranks with every caller-owned output unchanged. This
implementation has received source review only.
