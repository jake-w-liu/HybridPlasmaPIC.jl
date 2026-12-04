# HybridPlasmaPIC.jl

A Julia toolkit for particle-in-cell plasma simulation.

The core model is **hybrid PIC**: ions are tracked as particles and electrons
are treated as a fluid. The package also includes fully kinetic electrostatic
and electromagnetic PIC, gyrokinetics, collisions and ionization, adaptive
grids, and MPI, CUDA and Metal versions of several solvers.

## Install

Requires Julia 1.12 or later.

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

## Learn more

- [Documentation map](docs/DOCUMENTATION_MAP.md): a guide for every model
- [Support matrix](docs/OPENCODE_SUPPORT_MATRIX.md): which dimensions,
  backends and restart options each solver supports
- [Examples](examples/) and [validation cases](validation/)
- [Contributing](CONTRIBUTING.md)

## Status

Active development. CI tests every change on Julia 1.12 and the latest
release, including MPI runs on 2, 4 and 8 ranks. Some models are still being
completed or validated; the [package status](docs/OPENCODE_PACKAGE_STATUS.md)
page lists what is finished and what remains.
