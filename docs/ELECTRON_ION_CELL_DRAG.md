# Spatial electron–ion cell drag

`ElectronIonCellDrag` evolves an electron bulk velocity and thermal energy
in every occupied cell of a periodic Cartesian grid. Each cell has a fixed
total electron mass. The source exchanges the opposite bulk impulse with
the actual ion markers assigned to that cell. Spatial transport and the
fields belong to the caller's mover. This source uses a fixed-duration
transaction and stores its own completed source clock.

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
step!(source, species)
report = electron_cell_drag_diagnostics(source)
```

Use ordinary Float32 or Float64 arrays in one to three dimensions. The
arrays share the grid precision and shape. Mass and thermal energy are cell
totals in the same units as the ion marker masses `m*w` and kinetic energy.
An electron-vacuum cell has zero mass, velocity and thermal energy and
provides no drag. The rates are finite nonnegative relative-velocity decay
frequencies in inverse time units, one per ordered positive-ion species.
Zero-weight ions and zero-rate populations do not participate. Markers use
the same periodic cell index as the local Coulomb collision operator.

## Local momentum and heat

Within a cell and an active species, compute ion mass and mean velocity
from its positive-weight markers. The electron mean comes from the cell's
stored bulk velocity. Each pair interval uses the same decay, recoil and
heating law as the [homogeneous drift source](ELECTRON_ION_DRIFT_EXCHANGE.md).
The endpoint ion shift applies equally to that species' local positive-weight
markers. The exact opposite impulse goes into the electron bulk state. All
removed pair bulk energy goes into the cell's electron heat.

The species split runs half intervals in order, a full interval for the last
active species, and half intervals in reverse. Each cell solves independently.
The full and half transfer coefficients are built once for the fixed interval
and reused in every cell. Intermediate velocities and heat use exact rational
composition of these coefficients. Each changed output rounds once.

`electron_cell_drag_diagnostics` reports exact last-step and cumulative heat
by species, signed total momentum defects, and separate kinetic and thermal
rounding defects. Their energy sum is the represented source energy change.
The source accumulates these differences from changed cells and markers, so
it needs no full-grid before/after energy reduction or electron field copy.
The ledger covers this operation's changes even when an outer mover advances
the ions between source calls. Charge, positions, weights, IDs and tags retain
their values during the source. A rejected candidate preserves every public
velocity, thermal value and ledger.

## Restart and scope

`save_checkpoint(path, source, species)` and `archive_run(path, source,
species; rng_seed)` store the fixed physical configuration, all three electron
fields, ordered ion records, the completed source clock and both ledgers.
The source has no RNG. `rng_seed` is archive provenance. Load requires the
same precision, grid, cell masses, interval, rates and ordered charges and
masses. Particle counts can differ in the destination. Restore validates the
complete incoming record and clock before copying it onto the existing
destination arrays.

This isolated source supplies spatial electron recoil and heating. Electron
advection and inertia in the field model, self-consistent Coulomb rates,
microscopic heat partition, electron–ion temperature equilibration, and MPI
or device execution remain separate. Runtime, conservation and resource
qualification are pending.
