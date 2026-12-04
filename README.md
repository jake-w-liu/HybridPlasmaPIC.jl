# HybridPlasmaPIC.jl

HybridPlasmaPIC is a Julia plasma simulation toolkit with a periodic hybrid
particle-in-cell core. It advances kinetic ions and fluid electrons on Fourier
grids and includes separate electrostatic, electromagnetic, Hall-MHD,
gyrokinetic, and adaptive-grid models. Each solver has its own supported
geometry, physics, backend, and restart requirements.

## Installation

Use Julia 1.12 or later. Julia resolves the registered `SpectralOperators`
dependency automatically.

```julia
using Pkg
Pkg.add(url="https://github.com/jake-w-liu/HybridPlasmaPIC.jl.git")
```

## Quickstart

Advance a small ion-acoustic perturbation on a periodic 1D3V grid. The lattice
weights set the reference density to one. This example uses the hybrid
normalization with proton charge-to-mass ratio one. Length is measured in
ion inertial lengths, time in inverse ion gyrofrequencies, and velocity in
Alfvén speeds. `PlasmaUnits`, `to_SI`, and `to_normalized` convert SI inputs
and outputs.

```julia
using HybridPlasmaPIC, Random

n = 64
L = 2π
grid = FourierGrid((n,), (L,))
ions = ParticleSet{1,Float64}(n * 400)
load_lattice_1d!(ions, 0.0, L)
set_density_weight!(ions, 1.0, grid)
load_quiet_velocities!(ions, MersenneTwister(1), (0.0, 0.0, 0.0), (0.0, 0.0, 0.0))
for i in eachindex(ions.weight)
    ions.v[1][i] += 0.005 * sin(ions.x[1][i])
end

electrons = IsothermalElectrons(1.0)
sim = HybridStepper(grid, HybridModel(electrons), CIC(), nparticles(ions))
init!(sim, ions)
for _ in 1:700
    step!(sim, ions, 0.02)
end

energy_budget(ions, sim.fields.B, sim.fields.n, electrons, grid)
```

The complete example measures the wave frequency. For a different setup, use
the timestep guidance for the chosen integrator and normalization. [Ion-acoustic example](examples/ion_acoustic.jl) · [Two-ion example](examples/two_ion_hybrid.jl) · [Hybrid electron models](docs/EVOLVING_ELECTRONS.md)

## Models and backends

| Area | Guides |
|---|---|
| Hybrid PIC | [Evolving electrons](docs/EVOLVING_ELECTRONS.md), [implicit hybrid](docs/IMPLICIT_HYBRID.md), [open Hall](docs/OPEN_HALL_HYBRID.md), [toroidal annulus](docs/TOROIDAL_ANNULUS_HYBRID.md) |
| Electrostatic and electromagnetic PIC | [Species and schedules](docs/EMPIC_SPECIES_IMPLEMENTATION.md), [adaptive electrostatics](docs/ADAPTIVE_COMPOSITE_ELECTROSTATIC.md), [adaptive Yee](docs/ADAPTIVE_YEE_EMPIC.md), [implicit Yee](docs/IMPLICIT_YEE_EM.md) |
| Collisions and sources | [Local Coulomb](docs/LOCAL_COULOMB.md), [ionization and recombination](docs/IONIZING_ELECTROSTATIC.md), [antennas](docs/ANTENNA_HYBRID.md), [Raycon](docs/RAYCON_ANNULUS_HEATING.md) |
| Other reductions | [Slab gyrokinetics](docs/SLAB_GYROKINETIC.md), [electron inertia](docs/QUASINEUTRAL_INERTIAL_HYBRID.md), [finite-mass Yee electrons](docs/YEE_COLD_ELECTRON_FLUID.md) |
| MPI, CUDA, and Metal | [MPI pencils](docs/DISTRIBUTED_HYBRID_IMPLEMENTATION.md), [CUDA](docs/CUDA_ELECTROSTATIC.md), [Metal](docs/METAL_ELECTROSTATIC.md), [MPI/CUDA slabs](docs/CUDA_MPI_ELECTROSTATIC.md) |

Use the support matrix for exact dimensional, shape, and restart coverage.
For the full guide index, see the documentation map. [Support matrix](docs/OPENCODE_SUPPORT_MATRIX.md) · [Documentation map](docs/DOCUMENTATION_MAP.md)

## Verification and development

GitHub Actions runs the suite on Julia 1.12 and latest stable, including MPI
jobs at 2, 4, and 8 ranks. The status tracker distinguishes implemented source
from scientific qualification and records the remaining work. [GitHub Actions](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/workflows/HybridPlasmaPIC-CI.yml) · [Package status](docs/OPENCODE_PACKAGE_STATUS.md) · [Exact-revision evidence](docs/DEEP_DEBUG_TRACKER.md#current-progress)

The repository includes analytic validation cases and paper benchmark drivers.
See the contribution guide for development commands and the current handoff
for the implementation queue. [Validation cases](validation/) · [Paper benchmark drivers](benchmark/tps_papers/README.md) · [Contributing](CONTRIBUTING.md) · [Implementation handoff](docs/CLAUDE_HANDOFF.md)
