# Electron–ion drag

Two isolated sources exchange bulk momentum between a finite-mass electron
reservoir and positive ion populations, turning the removed relative-drift
energy into electron heat:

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
velocity deviations about the species mean are preserved. All removed pair bulk
energy goes into electron heat (no ion heating). Zero-weight markers, empty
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
`test/test_electron_ion_drift_exchange.jl`.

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

## Diagnostics

`electron_cell_drag_diagnostics` returns the completed source `time` and
`step` and two exact ledgers, `last` and `cumulative`, each with
`heating_by_species`, `drift_heating`, `momentum_defect`, `kinetic_rounding`,
`thermal_rounding` and `energy_defect`. The ledgers are accumulated from the
cells and markers each step changes. A rejected step leaves every public
velocity, thermal value and ledger unchanged.

## Restart and scope

`save_checkpoint(path, source, species)`, `load_checkpoint!`,
`archive_run(path, source, species; rng_seed)` and `load_archive!` use
`integrator = :electron_ion_cell_drag`, `schema_version = 1`. They store the
fixed configuration (grid, interval, rates, species q/m), the three electron
fields, ordered ion records, the source clock and both ledgers. `rng_seed` is
provenance only. Loading requires the same precision, grid, cell masses,
interval, rates and ordered charges and masses; particle counts may differ.

Not covered: self-consistent Coulomb rates, ion heating, electron–ion
temperature equilibration (see
[thermal exchange](ELECTRON_ION_THERMAL_EXCHANGE.md)), field coupling, and
MPI/device execution. `ElectronIonCellDrag` has no test file yet; only the
homogeneous source is exercised by the test suite.
