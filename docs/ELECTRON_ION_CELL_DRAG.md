# Electron–ion drag

Two isolated sources exchange bulk momentum between a finite-mass electron
reservoir and positive ion populations, turning the removed relative-drift
energy into heat.

- `electron_ion_drift_exchange!` acts on one homogeneous reservoir.
- `ElectronIonCellDrag` applies the same pair law independently in every cell
  of a periodic Cartesian grid and supports checkpoints.

Both are CPU, Float32/Float64, Vector-backed ion storage, with an ion marker of
weight `w` carrying mass `m*w`. Electron mass and thermal energy use the same
normalization. Neither source uses an RNG. Spatial transport, fields and
electron inertia in a field model belong to the caller.

## Pair law

For ion species `s`, let `Ms = sum(m*w)` over its positive-weight markers,
`us = sum(m*w*v)/Ms`, `ue` the electron bulk velocity, `Me` the electron mass
and `μ = Me*Ms/(Me+Ms)`. The rate `νs ≥ 0` is the decay rate of the pair's
relative velocity. Over a pair interval `τ`:

```text
d   = us - ue                      relative velocity before
r   = exp(-νs*τ)                   remaining fraction
I   = μ*(1-r)*d                    impulse to the electrons
ue' = ue + I/Me,  us' = us - I/Ms  bulk velocities after
ΔUe = μ*(1-r^2)*|d|^2/2            electron heating
```

The centre-of-mass velocity is fixed and `us' - ue' = r*d`. Every
positive-weight marker of the species gets the same shift `us' - us`, so
velocity deviations about the species mean are preserved by the bulk exchange.
By default all removed pair energy heats the electrons. Zero-weight markers, empty
populations and zero-rate species do not participate.

Several active species use a symmetric split: half intervals in the given
order, a full interval for the last active species, then the same half
intervals in reverse. With one active species this is a single exact pair
solve. The decay coefficient uses 288-bit fixed-point arithmetic; a depth
`νs*τ ≥ 4096` is treated as complete relaxation (`exp(-4096) < 2^-5900`).
Intermediate values are exact rationals, and each published velocity and
thermal energy is rounded once at the end.

## Homogeneous drift exchange

```julia
electrons = ElectronDriftReservoir(Me, (ux, uy, uz), Ue)
receipt = electron_ion_drift_exchange!(electrons, species, dt;
    relaxation_rates = (nu1, nu2))
```

`ElectronDriftReservoir(mass, velocity, thermal_energy)` holds a fixed positive
total mass, a three-component bulk velocity and a nonnegative total thermal
energy. `relaxation_rates` is a tuple or vector with one finite nonnegative
rate per ion population. A zero duration validates inputs and changes nothing.

The receipt is exact rational: `before` and `after` budgets (ion kinetic,
electron bulk and thermal energy, momenta and totals), `drift_heating`,
`heating_by_species`, `thermal_rounding`, `kinetic_rounding`,
`energy_defect` (their sum) and `momentum_defect`. All endpoints are prepared
before anything is published; invalid input, aliased storage or a non-finite
rounded result aborts the whole call. The source keeps no history; a caller
integrating it owns phase and rollback. Tests:
`test/electrons/drift_exchange.jl`.

## Spatial cell drag

```julia
using HybridPlasmaPIC

grid = FourierGrid((16,), (1.0,))
ions = ParticleSet{1,Float64}(1; q = 1.0, m = 2.0)
ions.x[1][1] = 0.4
ions.v[1][1] = 0.3
ions.weight[1] = 1.0
species = [ions]
source = ElectronIonCellDrag(grid, species;
    mass = fill(0.02, grid.n),
    velocity = ntuple(_ -> zeros(grid.n), 3),
    thermal_energy = fill(0.1, grid.n),
    dt = 0.01,
    relaxation_rates = (2.0,),
)
step!(source, species)          # or step!(source, species, dt); dt must equal the bound dt
report = electron_cell_drag_diagnostics(source)
```

`mass`, the three `velocity` arrays and `thermal_energy` match the grid shape
and precision (1–3D). Mass and thermal energy are cell totals. An
electron-vacuum cell has zero mass, velocity and heat and provides no drag.
Markers are binned with the same periodic cell index as the local Coulomb
operator. Each cell applies the pair law with its own electron state and local
ion means; the full and half transfer coefficients are computed once at
construction. `dt` is fixed and positive; `step!` with zero duration is a
no-op. Positions, weights, charges, IDs and tags are not changed, so an
external mover may advance ions between calls.

## Ion share of drift heat

Set `ion_heat_fraction=f` on `ElectronIonCellDrag` to transfer a fraction
`0 ≤ f ≤ 1` of each species' accumulated pair loss `H` to its own random
motion. Apply the split after the symmetric sequence in each cell. Electrons
receive `(1−f)H`. The same fraction applies to all species and steps.

For positive initial random kinetic energy `K`, the target velocity is
`us' + (v−us) * sqrt(1+fH/K)`. The centered deviations have zero weighted
mean. Their energy increases by `fH` and the bulk impulse stays unchanged.

For a cold population with positive assigned heat, take the first nonzero
relative drift in the pair sequence as direction `d`. The heaviest marker
(first in storage order on ties) has mass fraction `r`. Give it deviation
`(1−r) A d` and every other contributing marker `−r A d`, where
`A² = 2 fH / (Ms r (1−r) |d|²)`. This deterministic two-stream seed
preserves the pair momentum. It is anisotropic. Positive assigned heat with
only one contributing marker rejects the whole step before publication.
Each final component is rounded once by comparing the exact radical to
binary grid points. Zero-weight rows do not enter the split.

## Diagnostics

`electron_cell_drag_diagnostics` returns the completed source `time` and
`step` and two exact ledgers, `last` and `cumulative`, each with
`heating_by_species`, `drift_heating`, `momentum_defect`, `kinetic_rounding`,
`thermal_rounding` and `energy_defect`. The ledgers are accumulated from the
cells and markers each step changes. With sharing enabled, the two ledgers
also give the ideal `ion_heating_by_species`, `ion_heating` and
`electron_heating`. The total pair loss remains `drift_heating`.
`kinetic_rounding` includes ion fluctuation rounding and both bulk species'
velocity rounding. The electron reservoir records `thermal_rounding`.
A rejected step leaves every public
velocity, thermal value and ledger unchanged.

## Reference campaign

`julia --project=. benchmark/cell_drag_reference.jl` compares the spatial
source with the continuous pair law. One species must match the exact
exponential map. Two species with unequal cells must approach an independent
solution at second order in velocity, heat and entropy. It also checks cold
ion heat and rollback with a single marker.

[Run 50445616351](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/50445616351)
passed at `cc50719a`. The one-species errors are at most 5.6e-17. With two
species, the measured orders from 8 to 16 steps are 1.997 to 2.000, and the
largest error at 16 steps is 2.7e-5. An
[earlier run](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/50443739132)
failed with ion velocity errors up to 0.858 because of the rounding defect
[EXACT-ROOT-001](DEEP_DEBUG_TRACKER.md#open-defects). Heated ion velocities
computed before that correction can be wrong.

## Restart and scope

`save_checkpoint(path, source, species)`, `load_checkpoint!`,
`archive_run(path, source, species; rng_seed)` and `load_archive!` use
`integrator = :electron_ion_cell_drag`. Schema 1 retains the electron-only
policy. Schema 2 binds the positive fraction and cold-stream policy. They store the
fixed configuration (grid, interval, rates, species q/m), the three electron
fields, ordered ion records, the source clock and both ledgers. `rng_seed` is
provenance only. Loading requires the same precision, grid, cell masses,
interval, rates and ordered charges and masses; particle counts may differ.

Advances, diagnostics and restart all require the source time to match the
repeated additions of the fixed interval in the grid precision. Ten steps
of `0.1` make this distinction visible in both Float32 and Float64. The
[tests at `512d685d`](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/51875996366/job/160383973971)
check that replacing this time by exactly one prevents a further step and
leaves the plasma unchanged.

[Temperature equilibration](ELECTRON_ION_THERMAL_EXCHANGE.md) is a separate
source. The cell map prescribes rates and excludes field evolution and
MPI/device execution. `test/electrons/electron_ion_cell_drag.jl` compares the
relaxation with its closed form and checks the ledgers, restarts and refused
input. The reference campaign above checks cold cells and single-marker rollback.
