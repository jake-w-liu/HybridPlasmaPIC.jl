# Charge-conserving adaptive Maxwell

`AdaptiveMaxwellSourced` evolves the same fixed 3D adaptive Yee topology and
positive field Hodge as [adaptive vacuum Maxwell](ADAPTIVE_MAXWELL_VACUUM.md).
The model owns the synchronized electric edge integrals, magnetic face fluxes,
and extensive nodal charge. Source data are current impulses integrated over
one field step. Supply `AdaptiveYeeCurrent(topology, q_before, q_after, impulse)`
to `step_maxwell!(model, h, current)`. The model checks the supplied starting
charge and the exact identity `q_after - q_before = Gᵀ impulse` on every node.
Calling the step without a current keeps the prescribed charge fixed.

`init!(model, electric, magnetic, charge)` starts a fresh phase. The specified
bulk Gauss discrepancy remains visible, and fully periodic topology requires
exact total neutrality. To initialize from deposited charge,
`init!(model, charge; magnetic=nothing)` solves the original bulk Gauss equation
for the curl-free electric field. PEC potential is zero. A torus pins one
potential and still checks that row's charge balance. Field publication rounds
once and diagnostics report any resulting represented discrepancy.

The homogeneous PEC wall constrains tangential E and
normal B. Nodal source charge on a wall remains part of the continuity ledger.
Induced conductor charge is reported separately. Impulses on constrained wall
edges are accounted for by continuity, while the reciprocal Ampère step and
field work use the free electric edge block.

The electric drift subtracts the edge impulse from the dual Ampère load.
Before rounding, the step checks that bulk electric Gauss changes by exactly
the charge change and that the field's modified energy changes by
`-(E_before + E_after)ᵀ impulse / 2`. Diagnostics report signed work into the
prescribed current, publication roundoff work, represented fields and the
bulk Gauss discrepancy. Fixed-step stability uses the vacuum bound for the
homogeneous evolution.

The sourced checkpoint and archive kind stores the complete synchronized
field record, nodal charge, and last current work. Load requires the original
topology, speed and precision and validates the fixed clock before publication.
The caller supplies subsequent source impulses.

## Deposit prescribed particle paths

`AdaptiveYeeCoupling(mesh)` uses the canonical balanced Cartesian hierarchy.
It splits each actual face tile about its face center and cones those
triangles to the leaf center. The shared face trace continues across a
coarse/fine interface and through periodic cuts. Nonnegative barycentric
weights distribute endpoint charge among the actual nodes. The tile center
uses the tile's four corners and the leaf center uses the leaf's eight.

`adaptive_yee_deposit_current` integrates the Whitney edge shape along each
straight trajectory. It splits a periodic lift at each crossed cut and
clips the remaining segments to the tetrahedra. Oriented chains lift each
virtual edge back to physical edges. A shared face chain distributes the
tile's circulation among the fan triangles by area. The constructor checks
each virtual edge chain against the corresponding nodal endpoint weights. This gives exact
continuity at wall nodes, hanging nodes and periodic seams. A stationary
nodal background can be supplied at both endpoints.

`adaptive_yee_gather_electric` evaluates the same interpolating edge field.
Pairing its path integral with the particle macrocharge gives the per-path
current paired with those electric cochains. This is compatible with the
field step's midpoint-cochain work measurement.
`adaptive_yee_gather_magnetic` uses a Raviart–Thomas reconstruction on the
same fan. It shares normal flux across face tiles, commutes with the lifted
electric curl, and distributes each leaf's divergence by tetrahedron volume.
Grounded particle coordinates
must remain strictly inside the box. The periodic start is canonical, and
each periodic endpoint is specified in the lifted real coordinate. This mode
advances the field from prescribed paths. [Adaptive Yee EMPIC](ADAPTIVE_YEE_EMPIC.md)
generates those paths from its own synchronized particles and fields.

```julia
using HybridPlasmaPIC

mesh = CartesianAMRHierarchy((4, 4, 4), (1.0, 1.0, 1.0), ((0, (2, 2, 2)),);
                             periodic=(true, false, true))
coupling = AdaptiveYeeCoupling(mesh)
model = AdaptiveMaxwellSourced(coupling.topology)
start = (7//8, 1//2, 1//2)
reference = (3//8, 1//2, 1//2)
paths = [AdaptiveYeeTrajectory(start, (9//8, 1//2, 1//2), 1),
         AdaptiveYeeTrajectory(reference, reference, -1)]
current = adaptive_yee_deposit_current(coupling, paths)
init!(model, current.charge_before)
step_maxwell!(model, 0.25 * maxwell_cfl(model), current)
budget = adaptive_maxwell_diagnostics(model)
```

The path and field identities have source-level review. Runtime, convergence
and measured resource costs still require qualification.

## Global source substeps

Pass an ordered vector of at least two integrated currents to
`step_maxwell!(model, dt, currents)`. Each entry owns the actual path over one
equal fast interval. For example, with two successive path collections
`paths_first` and `paths_second` whose endpoint charges agree, use

```julia
currents = [adaptive_yee_deposit_current(coupling, paths_first),
            adaptive_yee_deposit_current(coupling, paths_second)]
step_maxwell!(model, 2h, currents)
```

The represented `dt` must divide exactly into positive representable
intervals `h` below the global Maxwell bound. After the first advance,
each interval must equal the existing fixed step, including when switching
between single steps and a batch. Each fast interval uses the previous
represented fields. It enforces all-node continuity and the exact bulk
Gauss-change and modified-energy identities with that interval's impulse.
The entire hierarchy advances on each interval. Only the final fields,
charge, clock, and receipts publish. A later invalid current rejects the
whole batch.

The public clock `time` advances by repeated represented additions of
`h`, and `step` counts the completed fast intervals. `last_dt`,
`last_current_work` and `last_roundoff_work` describe the final fast
interval. The additional `last_subcycle` report gives the batch's start,
duration, interval count, endpoint modified energies, and exact totals of
current and rounding work. Its modified-energy change equals total rounding
work minus total current work. A later successful single step clears this
report.

A completed batch writes sourced schema 2. Restore accepts it alongside the
older schema 1 single-step state and checks the batch's fixed-clock replay,
duration, counted intervals and final modified energy. This is synchronized
global substepping on adaptive geometry. Different time steps at different
leaves and local interface current reconciliation remain open.
