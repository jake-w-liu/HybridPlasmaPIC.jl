# Changelog

## Unreleased

Changes below describe the staged and published source. The package tracker
records which capabilities have executable and scientific evidence. [Package status](docs/OPENCODE_PACKAGE_STATUS.md)

### Added

- Periodic implicit hybrid supports Newton-base Hall advection and constant
  Ohmic induction with paired electron Joule heating. Compatible implicit
  Yee PIC accepts fixed uniform and nodal charge backgrounds. [Implicit hybrid](docs/IMPLICIT_HYBRID.md) · [Implicit Yee](docs/IMPLICIT_YEE_EM.md)
- Open Hall supports evolving pressure, independently scheduled ion inflow,
  affine prescribed heat, and relaxing Robin bath temperatures. The native
  solver retains heat and source phase through supported repartitions. [Open Hall](docs/OPEN_HALL_HYBRID.md) · [Native Open Hall](docs/DISTRIBUTED_MIXED_HALL_PIC.md)
- Cartesian adaptive PIC adds material, electrode and boundary changes with
  associated regrid work, selectable absorbing Yee faces, and periodic
  field-aligned thermal transport. [Adaptive electrostatics](docs/ADAPTIVE_COMPOSITE_ELECTROSTATIC.md) · [Adaptive Yee](docs/ADAPTIVE_YEE_EMPIC.md) · [Adaptive hybrid](docs/ADAPTIVE_YEE_HYBRID_PIC.md)
- Native pencil PIC adds variable collision intervals in ES and EM, global-cell
  collision streams, restart across supported layouts, and diagonal conduction
  in hybrid PIC. [Native ES collisions](docs/DISTRIBUTED_COLLISIONAL_ELECTROSTATIC.md) · [Native EM collisions](docs/DISTRIBUTED_COLLISIONAL_EMPIC.md) · [Pencil hybrid](docs/DISTRIBUTED_HYBRID_IMPLEMENTATION.md)
- Resident CUDA and Metal Yee EM and MPI/CUDA electrostatics add TSC coupling.
  [CUDA Yee](docs/CUDA_YEE_ELECTROMAGNETIC.md) · [Metal Yee](docs/METAL_YEE_ELECTROMAGNETIC.md) · [MPI/CUDA electrostatics](docs/CUDA_MPI_ELECTROSTATIC.md)
- Finite-mass Yee electrons add combined tensor relaxation and an optional
  tensor heat-flux cap. The toroidal annulus adds mixed radial wall policies,
  imported equilibrium pressure, and nodal pressure reservoirs. [Electron fluid](docs/YEE_COLD_ELECTRON_FLUID.md) · [Toroidal annulus](docs/TOROIDAL_ANNULUS_HYBRID.md)
- Full-time Coulomb EMPIC accepts fixed charge sources, and impact ionization
  supports finite-mass recoil from independently depleting streams. [Coulomb EMPIC](docs/COLLISIONAL_EMPIC.md) · [Ionization](docs/IONIZING_ELECTROSTATIC.md)
- The TPS benchmark source and generation scripts are integrated. [Paper benchmarks](benchmark/tps_papers/README.md)

### Changed

- Hosted CI separates long-running package, MPI, and restart groups and covers
  minimum Julia 1.12 and latest stable. [CI guide](docs/CI.md)
- The README and documentation index point to model guides, acceptance
  evidence, and the current implementation handoff. [Documentation map](docs/DOCUMENTATION_MAP.md)

## 0.1.0

Initial package version with the periodic hybrid core, companion plasma
models, and examples. Detailed release notes and earlier unreleased changes
are retained in the [historical changelog](handoff/history/CHANGELOG_THROUGH_20261204.md).
