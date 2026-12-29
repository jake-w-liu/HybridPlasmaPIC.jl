# HybridPlasmaPIC.jl

A Julia toolkit for particle-in-cell plasma simulation.

The core model is **hybrid PIC**: ions are tracked as particles and electrons
are treated as a fluid. The package also includes fully kinetic electrostatic
and electromagnetic PIC, gyrokinetics, collisions and ionization, adaptive
grids, and MPI, CUDA and Metal versions of several solvers.

The [periodic CUDA hybrid](docs/CUDA_CARTESIAN_HYBRID.md) supports
Float32 and Float64 ions on Cartesian grids in one to three dimensions.
The electron pressure can be isothermal, quadratic or evolved with the
magnetic field. Evolving pressure supports adiabatic flow or
[isotropic and field-aligned spectral conduction](docs/CUDA_CARTESIAN_HYBRID.md#spectral-heat-transport)
with optional [harmonic saturation](docs/CUDA_CARTESIAN_HYBRID.md#harmonic-heat-flux).
[CUDA electrostatic PIC](docs/CUDA_ELECTROSTATIC.md#cartesian-coulomb-scattering)
supports self and cross-species Coulomb scattering in one to three
dimensions with Float32 or Float64 particles.
[Conducting plates](docs/CUDA_YEE_PEC_PARTICLES.md) on a line support
classical or relativistic particles, synchronized subcycles and
[prescribed step durations](docs/CUDA_YEE_PEC_PARTICLES.md#prescribed-intervals).
For coupled implicit Maxwell and particle evolution see the
[CPU pencil solver](docs/DISTRIBUTED_IMPLICIT_EM.md) and
[CUDA Yee solver](docs/CUDA_IMPLICIT_YEE_EM.md). Their grids and
checkpoint formats differ. The [support matrix](docs/OPENCODE_SUPPORT_MATRIX.md)
lists tested combinations and open qualification work.

For [serial electromagnetic collections](docs/EMPIC_SPECIES_IMPLEMENTATION.md),
each species can have its own velocity update schedule while all markers
contribute to the current. The [restart study](benchmark/measurements/empic_schedule_2026_12_27/README.md)
covers dividing schedules, persistent deadlines and older checkpoints.

For a circular torus, the [3D mapped hybrid](docs/TOROIDAL_GRID_HYBRID.md)
couples Cartesian ion motion with a cold electron fluid on a toroidal
grid. It supports confined trajectories and stationary conducting walls.
Its [particle weights](docs/TOROIDAL_GRID_HYBRID.md#particle-weights-and-physical-volume)
preserve a uniform physical density through the first ring. The corrected
wall transfer improves current convergence. The guide
reports the measured tradeoffs in induction accuracy and step cost.

## Install

Requires Julia 1.13 or a newer Julia 1.x release.

```julia
using Pkg
Pkg.add(url="https://github.com/jake-w-liu/HybridPlasmaPIC.jl.git")
```

## First simulation

A small ion-acoustic wave on a periodic 1D grid:

```julia
using HybridPlasmaPIC, Random

n, L = 64, 2π
grid = FourierGrid((n,), (L,))

ions = ParticleSet{1,Float64}(n * 400)
load_lattice_1d!(ions, 0.0, L)
set_density_weight!(ions, 1.0, grid)
load_quiet_velocities!(ions, MersenneTwister(1), (0.0, 0.0, 0.0), (0.0, 0.0, 0.0))
for i in eachindex(ions.weight)
    ions.v[1][i] += 0.005 * sin(ions.x[1][i])   # small velocity kick
end

sim = HybridStepper(grid, HybridModel(IsothermalElectrons(1.0)), CIC(), nparticles(ions))
init!(sim, ions)
for _ in 1:700
    step!(sim, ions, 0.02)
end
```

Quantities are in normalized units (ion inertial length, inverse ion
gyrofrequency, Alfvén speed). Use `to_SI` and `to_normalized` to convert.
The full version measures the wave frequency:
[`examples/ion_acoustic.jl`](examples/ion_acoustic.jl).

### Long runs

Start long simulations with `julia --heap-target-increment=1G --gc-sweep-always-full`. Many models
use exact integers, and Julia 1.13 does not subtract all of their memory from its heap size when it
frees them. Its garbage collector then waits longer and longer, and the process can run out of
memory after some ten thousand steps. With these options it collects after each new GB instead. A
limit from `--heap-size-hint` alone does not help, because Julia compares it with the same number.

## Learn more

- [Documentation map](docs/DOCUMENTATION_MAP.md): a guide for every model
- [Support matrix](docs/OPENCODE_SUPPORT_MATRIX.md): which dimensions,
  backends and restart options each solver supports
- [Examples](examples/) and [validation cases](validation/)
- [Contributing](CONTRIBUTING.md)

## Status

CI runs on the latest stable Julia 1.x release and tests the distributed
models on 4 MPI ranks. The [package status](docs/OPENCODE_PACKAGE_STATUS.md) lists
implemented models and the validation work that remains.
