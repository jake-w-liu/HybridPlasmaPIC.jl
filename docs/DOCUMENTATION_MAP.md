# Documentation map

Start with the [README](../README.md) for installation and a first run. Use the
[support matrix](OPENCODE_SUPPORT_MATRIX.md) to find a solver with the geometry,
deposition shape, backend and restart policy you need.

## Model guides

| Area | Guides |
|---|---|
| Hybrid electrons and pressure | [Evolving electrons](EVOLVING_ELECTRONS.md), [gyrotropic electrons](EVOLVING_GYROTROPIC_ELECTRONS.md), [spectral flux-limited conduction](FLUX_LIMITED_ELECTRON_CONDUCTION.md), [face flux-limited conduction](FACE_FLUX_LIMITED_ELECTRON_CONDUCTION.md), [mixed Hall operators](MIXED_HALL_OPERATORS.md) |
| Implicit solvers and electron inertia | [Implicit hybrid](IMPLICIT_HYBRID.md), [implicit spectral EM](IMPLICIT_EM.md), [implicit Yee](IMPLICIT_YEE_EM.md), [quasineutral inertia](QUASINEUTRAL_INERTIAL_HYBRID.md), [finite-mass Yee electron fluid](YEE_COLD_ELECTRON_FLUID.md), [3-D shock Crank–Nicolson](SHOCK_CN.md) |
| Curvilinear and open hybrid | [Periodic shear](SHEARED_PERIODIC_HYBRID.md), [toroidal annulus](TOROIDAL_ANNULUS_HYBRID.md), [open Hall](OPEN_HALL_HYBRID.md), [open Hall pressure and thermal boundaries](OPEN_HALL_EVOLVING_PRESSURE.md) |
| Toroidal solvers | [Solid torus fields, particles and equilibria](TOROIDAL_SOLID_POISSON.md), [guiding centres](TOROIDAL_GUIDING_CENTRE.md), [MPI toroidal sectors](DISTRIBUTED_TOROIDAL_SOLID_ELECTROSTATIC.md) |
| Electrostatic and electromagnetic PIC | [Electrostatic species](ELECTROSTATIC_SPECIES_IMPLEMENTATION.md), [EMPIC species](EMPIC_SPECIES_IMPLEMENTATION.md), [coupled EMPIC error control](EMPIC_COUPLED_ERROR_CONTROL.md) |
| Bounded Yee fields and walls | [Bounded Yee Maxwell](BOUNDED_MAXWELL_IMPLEMENTATION.md), [vacuum checkpoints](MAXWELL_VACUUM_CHECKPOINT.md), [particle coupling](BOUNDED_PARTICLE_COUPLING_PLAN.md), [longitudinal reflection](YEE_IMPACT_LONGITUDINAL.md), [reflection error contract](BOUNDED_EVENT_COVERAGE_CONTRACT.md), [absorbing longitudinal PIC](YEE_ABSORBING_LONGITUDINAL.md), [particle capture and walls](YEE_TERMINAL_CAPTURE.md), [material walls and MPI](MATERIAL_YEE_PIC.md), [conductive absorber](YEE_CONDUCTIVE_LAYER.md), [transverse conductive layer](YEE_TRANSVERSE_CONDUCTIVE_PIC.md), [PML](YEE_PML.md) |
| Adaptive grids | [Static composite ES](STATIC_COMPOSITE_ELECTROSTATIC.md), [dynamic composite ES](DYNAMIC_COMPOSITE_ELECTROSTATIC.md), [Cartesian adaptive ES](ADAPTIVE_COMPOSITE_ELECTROSTATIC.md), [periodic adaptive ES](PERIODIC_ADAPTIVE_COMPOSITE_ELECTROSTATIC.md), [adaptive vacuum Maxwell](ADAPTIVE_MAXWELL_VACUUM.md), [charge-conserving adaptive Maxwell](ADAPTIVE_MAXWELL_SOURCED.md), [adaptive Yee topology](ADAPTIVE_YEE_TOPOLOGY.md), [adaptive Yee EMPIC](ADAPTIVE_YEE_EMPIC.md), [adaptive Yee Hall induction](ADAPTIVE_YEE_HALL_INDUCTION.md), [adaptive Yee hybrid PIC](ADAPTIVE_YEE_HYBRID_PIC.md) |
| Kinetic reductions and collisions | [Slab gyrokinetics](SLAB_GYROKINETIC.md), [adaptive slab](ADAPTIVE_SLAB_GYROKINETIC.md), [local Coulomb](LOCAL_COULOMB.md), [collisional ES](COLLISIONAL_ELECTROSTATIC.md), [collisional EM](COLLISIONAL_EMPIC.md), [collisional hybrid](COLLISIONAL_HYBRID.md), [collisional CGL](COLLISIONAL_CGL.md), [electron–ion drag](ELECTRON_ION_CELL_DRAG.md), [electron–ion thermal exchange](ELECTRON_ION_THERMAL_EXCHANGE.md) |
| Reactions, sources and waves | [Ionization and recombination](IONIZING_ELECTROSTATIC.md), [antennas](ANTENNA_HYBRID.md), [radiating EMPIC](RADIATING_EMPIC.md), [radiation factor bounds](RADIATION_FORCE_SPAN_PLAN.md), [ray tracing](RAY_TRACING.md), [Raycon annulus heating](RAYCON_ANNULUS_HEATING.md) |
| Particles | [Boris accuracy](BORIS_ACCURACY_IMPLEMENTATION.md), [kinematics range](PARTICLE_KINEMATICS_RANGE_PLAN.md), [storage contracts](PARTICLE_STORAGE_CONTRACTS.md), [device counter stream](DEVICE_COUNTER_STREAM.md) |
| MPI field and particle models | [Fourier operators](DISTRIBUTED_FOURIER_OPERATORS.md), [Maxwell](DISTRIBUTED_MAXWELL_IMPLEMENTATION.md), [electrostatics](DISTRIBUTED_ELECTROSTATIC_IMPLEMENTATION.md), [EMPIC](DISTRIBUTED_EMPIC_IMPLEMENTATION.md), [hybrid](DISTRIBUTED_HYBRID_IMPLEMENTATION.md), [hybrid antenna](DISTRIBUTED_HYBRID_ANTENNA.md), [hybrid checkpoints](DISTRIBUTED_HYBRID_CHECKPOINT.md), [mixed Hall operators](DISTRIBUTED_MIXED_HALL_OPERATORS.md), [open Hall PIC](DISTRIBUTED_MIXED_HALL_PIC.md) |
| MPI collisions | [Collisional ES](DISTRIBUTED_COLLISIONAL_ELECTROSTATIC.md), [collisional EMPIC](DISTRIBUTED_COLLISIONAL_EMPIC.md), [collisional hybrid](DISTRIBUTED_COLLISIONAL_HYBRID.md), [collision streams](DISTRIBUTED_COLLISION_GLOBAL_STREAM.md) |
| CUDA hybrid and open boundaries | [CAM-CL](CUDA_CAMCL.md), [thermal transport](CUDA_HYBRID_THERMAL_TRANSPORT.md), [CGL](CUDA_HYBRID_CGL.md), [axial Open Hall](CUDA_AXIAL_OPEN_HALL.md) |
| CUDA particle and field solvers | [Implicit electrostatics](CUDA_IMPLICIT_ELECTROSTATIC.md), [longitudinal current correction](CUDA_YEE_CURRENT_CORRECTION.md), [conducting plates](CUDA_YEE_PEC_PARTICLES.md), [adaptive Maxwell](CUDA_ADAPTIVE_MAXWELL.md), [slab gyrokinetics](CUDA_SLAB_GYROKINETIC.md), [solid torus](CUDA_TOROIDAL_SOLID_ELECTROSTATIC.md) |
| Accelerators | [CUDA electrostatic](CUDA_ELECTROSTATIC.md), [CUDA hybrid](CUDA_HYBRID.md), [CUDA Yee EM](CUDA_YEE_ELECTROMAGNETIC.md), [CUDA/MPI electrostatic](CUDA_MPI_ELECTROSTATIC.md), [Metal electrostatic](METAL_ELECTROSTATIC.md), [Metal hybrid](METAL_HYBRID.md), [Metal Yee EM](METAL_YEE_ELECTROMAGNETIC.md), [Metal vacuum Maxwell](METAL_MAXWELL_VACUUM.md) |

## Development and status

- [CI and qualification](CI.md) and the [contributing guide](../CONTRIBUTING.md)
- [Continuation handoff](CLAUDE_HANDOFF.md)
- [44-package status](OPENCODE_PACKAGE_STATUS.md), [package acceptance criteria](OPENCODE_IMPLEMENTATION_HANDOFF.md) and [milestone tracker](OPENCODE_ACCEPTANCE_TRACKER.md)
- [Open defects](DEEP_DEBUG_TRACKER.md) and the [MPFR upstream report](../handoff/history/MPFR_UPSTREAM_REPORT.md) ([patch](patches/mpfr-4.2.2-shared-cache-precision.patch))
- [Validation cases](../validation/README.md) and [paper benchmarks](../benchmark/tps_papers/README.md)
- [Frozen November handoff](../handoff/2026-11-09/README.md)
