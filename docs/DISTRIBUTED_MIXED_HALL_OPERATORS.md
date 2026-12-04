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

## Perpendicular field and rate projection

Allocate `distributed_mixed_hall_projection_workspace(op)` on all ranks.
Call `project_mixed_field!(out, B, op, work)` for a magnetic field.
Call `project_mixed_rate!(out, rate, B, op, work)` for a raw or SAT-assembled
magnetic rate. Both calls use the serial controls for equation, constraint,
and work tolerances. The rate projection checks the separately supplied
magnetic field against its state tolerances.

The projection targets the same perpendicular space as the serial solver.
It sets the normal field to stored zero at both x faces and checks divergence
and both face currents against their tolerances. Each rank keeps the
independent multiplier rows for its transverse tile. The exclusion of
dependent rows uses global transverse parity, including the odd-symbol DC and
even Nyquist null modes. The solver checks that the total owned row count
equals the original global retained count.

The matrix-free MINRES-QLP solve uses the native SBP and transverse operators
and their Euclidean transposes. Multiplier vectors remain rank-owned.
The solver uses exact global sums of represented dot products and squares,
then rounds the shared scalar coefficients to grid precision. It uses a
common iteration bound. Every rank observes a fresh exact retained equation
defect, the diagnostic full equation defect, and fresh divergence and face
current on the actual stored candidate. Field reports include orthogonality
and energy. Rate reports include the actual represented change in magnetic
power against the checked field. A failed acceptance gate leaves the caller's
output untouched. Returned correction fields borrow workspace storage.

## Magnetic RK4 advance with prescribed moments

Construct `distributed_mixed_hall_step_workspace(op; targets, sat_speeds)`.
The optional SAT controls default to zero on both x faces. Call
`advance_mixed_hall_field!(out, B, n, ui, physics, op, work, dt)` collectively.
Use a grid-precision isothermal `HybridModel` with `η = ηH = de2 = 0`.
The supplied density and bulk ion velocity are held fixed throughout the
step, and the isothermal pressure is derived from that density. The input
field must already satisfy the magnetic state acceptance gate. The duration
must be positive and representable at grid precision.

At each of the four RK stages the operator forms the Hall rate, applies SAT,
and projects the combined rate. The intermediate fields and endpoint are
formed with the original stored duration and exact RK4 affine expressions
before rounding, then projected into the perpendicular constraint space.
The three output components may be disjoint from the input or exactly the
three input magnetic fields. All ranks complete the endpoint projection and
magnetic ledger before any caller-owned output is copied. A rejected advance
leaves the caller's fields intact.

The report contains the represented duration, magnetic energy before and
after the step, and the exact signed `field` and `faces` ledgers. Raw Hall
power, current work, outward Poynting power, SAT work, and rate-projection
work use the actual RK weights `dt * (1, 2, 2, 1) / 6`. The ledger separates
SAT and rate assembly rounding, the magnetic RK defect, and endpoint
projection work. Intermediate projection energy is reported separately.
The face channels retain low-x and high-x contributions. The step retains
the explicit solver's timestep restrictions. Successful algebraic gates
alone give no estimate of timestep stability or accuracy.

## Coupled scalar electron pressure

For grid-precision `EvolvingElectrons`, construct the same step workspace
with `electron_inflow_pressure = (low, high)` and call
`advance_mixed_hall_field!(out_B, out_pe, B, pe, n, ui, physics, op, work, dt)`.
Both face pressures and all represented initial, intermediate, and final
pressure values must be finite and strictly positive. Density and ion bulk
velocity are still prescribed for the step.

Each advancing pressure stage supplies the pressure gradient for its Hall
field. The pressure equation uses that stage's stored current and density
reciprocal to form `ue = ui - J * ninv`. Its rate is
`-γ div(pe * ue) + (γ - 1) ue ⋅ grad(pe)`, with the flux stored in grid
precision. The x-face correction replaces the stored outward normal trace
with the upwind trace. Inflow uses the configured face pressure and outflow
uses the local stage pressure. The two outward enthalpy contributions use
`γ * pe_upwind * normal ⋅ ue / (γ - 1)` and the represented transverse
cell area on each face.

Set `electron_outward_heat_flux = (low, high)` on the workspace to add a
constant heat flux per unit area at each x face. Positive values remove
electron energy, negative values supply it, and zero leaves that face
insulated from this source. All ranks must agree on the finite coefficients
at grid precision. A nonzero input that rounds to zero is rejected. The
source acts only on locally owned face nodes and adds `-(γ - 1) * q_out / H`
to the pressure rate at each RK stage, with `H` the face's SBP norm weight.
[Serial face convention](OPEN_HALL_THERMAL_BATH.md).

Use `electron_thermal_bath` for a pair of face laws, with
`(coefficient = g, temperature = Θb)` for exchange with a fixed thermostat,
`(outward_flux = q,)` for prescribed heat, and `nothing` for insulation.
A Robin face adds inward power `A*g*(Θb-pe/n)` at each owned node, where
`A` is the represented transverse cell area. It may heat some nodes and
cool others at the same RK stage. The other face may use any law. The
two keyword forms can coexist if they specify different active faces.
A prescribed face also accepts
`(outward_flux=(intercept=q0, slope=q1),)`. A Robin face can use a
[relaxing temperature](OPEN_HALL_THERMAL_BATH.md#relaxing-robin-temperature).
For either timed law, give the opening
`source_time` to `advance_mixed_hall_field!`, for example
`source_time=0` for the first advance. The exact represented opening can
come from an integer, rational or supported binary float. The pressure stages sample
the boundary law at the two interval ends and twice at its midpoint.
The caller advances its source clock between prescribed-moment calls.

Set `electron_conductivity = κ` for constant isotropic conduction, or supply
`(κx, κy)` in 2D or `(κx, κy, κz)` in 3D for fixed-axis conduction.
All coefficients must be finite and nonnegative at grid precision. An input
strictly above zero that rounds to zero is rejected. Zero coefficients and
singleton periodic axes have no conductive edges.

Constant conduction uses the same temperature and edge weights as serial open
Hall. For each pair of neighboring nodes it moves power toward the colder
node, using `Te = pe/n` from the stored pressure and density at that RK stage.
Normal edges stay on the owning rank and end at the physical x faces. Transverse
edges wrap periodically. For a decomposed axis, ranks exchange only the stored
pressure and density on the two neighboring planes. Each owner evaluates its
signed power at a shared edge, and only the owner on the positive-edge origin
adds its ideal entropy. The exact sum of all conductive powers must be zero.
Interior conduction and either x-face heat law can be active together.

The explicit step requires `dt * (γ - 1) * C / n ≤ 1` at each node.
Here `C = m_x κx / (dx H) + 2∑(κd / dx_d²)` over nonsingleton transverse axes,
and `m_x` is one at an x face and two in the interior. A thermostat adds
`g/H` to `C` on its face. If any thermostat is active, the combined bound
is strict. The common RK stage guards still require finite, strictly
positive stored pressure with advection, compression, and applied heat.

For capped field-aligned conduction, pass
`(parallel = κ∥, perpendicular = κ⊥, reference_temperature = Θref, magnetic_scale = B0)`
as `electron_conductivity`. The coefficients satisfy
`0 ≤ κ⊥ ≤ κ∥`, `Θref > 0`, and `B0 > 0`. The cap multiplies
the field-aligned tensor by `min(1, (Te/Θref)^(5/2))`. The tensor uses
the three components of the actual stage magnetic field, with a smooth
isotropic limit at zero field. [Serial formula](OPEN_HALL_EVOLVING_PRESSURE.md#field-aligned-conductive-heat-flux).

Each pencil evaluates the two half-volume entropy-gradient samples at
its owned nodes. The x stencil uses one-sided samples at the physical
faces. On each decomposed transverse axis a pencil first receives the
represented pressure and density of its neighbors' adjacent planes.
It then sends the signed exact transpose contributions to those neighbors
so that every transfer enters the two owners with opposite signs. This
retains cross-axis terms at pencil corners using face exchanges. Only
scalar ledgers are reduced globally. Interior heat conserves total energy
exactly before rate rounding and produces nonnegative ideal entropy.
Apply the strict thermal bound with
`C = S * (m_x/H + 2∑(1/dx_d))` and
`S = 4κ∥ ∑(1/dx_d)`, excluding singleton axes from both sums and
counting only transverse axes in the sum within `C`. A thermostat
adds `g/H` independently at its face.

The optional `report.thermal.conduction` gives the RK-integrated
`energy_defect`, `ideal_entropy`, and `represented_entropy`. Its represented
channels compare the rounded pressure rate with conduction to the rounded
advective rate at the same stage. The boundary heat receipt then compares
against the already conducting rate. The thermal ledger's spatial defect
includes the represented conductive energy defect.

The coupled step uses the same four-stage RK update for the magnetic field
and pressure. Pressure-range and positivity failures reject both outputs.
Each output may independently reuse its own input storage, and the two
fields publish together after the magnetic and thermal ledgers complete.
The field-only call keeps the accepted B and pressure in caller-owned
pencils. Its workspace and heat planes are scratch. Reconstruct the same
workspace configuration after restoring your fields.
In `report.thermal`, the two endpoint energies use SBP quadrature of
`pe / (γ - 1)`. The ledger gives RK-integrated pressure work and separate
signed low/high enthalpy, plus spatial and time-integration defects. The
optional `report.thermal.boundary_heat` receipt holds low/high pairs for
`ideal_outward` signed net energy (time-integrated flux times represented area for a prescribed face),
`represented_inward` energy (RK-weighted change of the stored pressure rates
due to the source), and `storage_defect` (their signed sum). The exact
represented energy identity subtracts the outward enthalpy and ideal
outward heat. Its spatial defect includes the heat storage defect.
Robin and affine laws also record separate positive `ideal_inward` and
`ideal_removed` RK4 stage sums across each face. The joint gas-plus-thermostat
entropy uses `W*(1/Θ - 1/Θb)` at each Robin face patch, with either the ideal
power or its isolated change to the represented pressure rate. Prescribed
flux has no exterior entropy term.

## Integration and validation scope

The [live-ion model](DISTRIBUTED_MIXED_HALL_PIC.md) uses this same field advance
and adds owned particle evolution and absorbing x-face work.

These entry points advance the magnetic field for prescribed ion moments
under the constraints described in
[the serial mixed Hall guide](MIXED_HALL_OPERATORS.md), with isothermal or
evolving scalar electron pressure. A coupled distributed open-Hall solver
uses the accepted ion moments as inputs to this field owner at each step.

Actual MPI acceptance should compare serial and distributed D2/D3 operators
and Hall sources in both precisions. It should cover a nonuniform transverse
partition, one- and multiple-rank layouts, SBP boundary and Euclidean adjoint
identities, transverse odd/even and singleton modes, curl divergence, and the
separate signed face budgets. SAT acceptance should compare both faces against
the serial scalar rows with zero, driven, and absorbing targets, including a
zero-speed face and the exact combined-rate power identity. A rank-local
invalid operand, late Hall source event, or unrepresentable SAT or combined
row should reject on all ranks with every caller-owned output unchanged.
Projection acceptance should cover global parity classes split among ranks,
unequal owned row counts, zero-residual and nontrivial solves, failed
iteration and work limits, fresh full divergence and both face currents, and
composition with both Hall stage variants. MPI timing and iteration scaling
with the exact scalar reductions remain to be measured. Step acceptance
should compare all four projected stages with serial fixed-moment RK4,
including driven SAT, exact work closure, in-place publication, and a failed
late projection with unchanged output. Coupled pressure acceptance should
also check upwind selection under flow reversal, nonuniform current and
density, both signed enthalpy channels, exact thermal ledger closure, and a
late pressure rejection leaving both caller fields unchanged. Conductive
acceptance should also compare serial edge rates and entropy across uneven
partitions, width-one owners, and size-two and singleton periodic axes. It
should cover a pure x flux, simultaneous prescribed heat, and rollback when
one rank exceeds the diffusion bound. Thermostat controls should cover both
flux signs on one face, temperature equality, independent laws on the other
face, exact joint entropy, and rejection at the combined thermal bound.
Affine controls should cover variable intervals, a sign change inside an
interval, the exact global net and stage sums on uneven partitions, and
unchanged output after a rejected thermal stage.
This implementation has received source review only.
