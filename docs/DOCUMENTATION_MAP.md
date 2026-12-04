# Documentation map

Start with the [README](../README.md) for installation and the first hybrid
run. Use the [support matrix](OPENCODE_SUPPORT_MATRIX.md) to find a solver with
the needed geometry, deposition shape, backend, and restart policy.

## Model guides

| Area | Guides |
|---|---|
| Periodic hybrid and pressure | [Evolving electrons](EVOLVING_ELECTRONS.md), [gyrotropic electrons](EVOLVING_GYROTROPIC_ELECTRONS.md), [field-aligned conduction](FIELD_ALIGNED_CONDUCTION.md), [spectral flux limiting](FLUX_LIMITED_ELECTRON_CONDUCTION.md), [face flux limiting](FACE_FLUX_LIMITED_ELECTRON_CONDUCTION.md) |
| Implicit solvers and electron inertia | [Implicit hybrid](IMPLICIT_HYBRID.md), [implicit spectral EM](IMPLICIT_EM.md), [implicit Yee](IMPLICIT_YEE_EM.md), [quasineutral inertia](QUASINEUTRAL_INERTIAL_HYBRID.md), [finite-mass Yee electron fluid](YEE_COLD_ELECTRON_FLUID.md) |
| Curvilinear and open hybrid | [Periodic shear](SHEARED_PERIODIC_HYBRID.md), [toroidal annulus](TOROIDAL_ANNULUS_HYBRID.md), [open Hall](OPEN_HALL_HYBRID.md), [open Hall pressure](OPEN_HALL_EVOLVING_PRESSURE.md), [thermal boundaries](OPEN_HALL_THERMAL_BATH.md), [open Hall restart](OPEN_HALL_HYBRID_CHECKPOINT.md) |
| Electrostatic and electromagnetic PIC | [Electrostatic species](ELECTROSTATIC_SPECIES_IMPLEMENTATION.md), [EMPIC species](EMPIC_SPECIES_IMPLEMENTATION.md), [coupled EMPIC error control](EMPIC_COUPLED_ERROR_CONTROL.md), [Yee particle capture](YEE_TERMINAL_CAPTURE.md), [conductive Yee layer](YEE_TRANSVERSE_CONDUCTIVE_PIC.md), [PML](YEE_PML.md) |
| Adaptive grid models | [Static composite ES](STATIC_COMPOSITE_ELECTROSTATIC.md), [dynamic composite ES](DYNAMIC_COMPOSITE_ELECTROSTATIC.md), [Cartesian adaptive ES](ADAPTIVE_COMPOSITE_ELECTROSTATIC.md), [adaptive vacuum Maxwell](ADAPTIVE_MAXWELL_VACUUM.md), [adaptive Yee EMPIC](ADAPTIVE_YEE_EMPIC.md), [adaptive Yee hybrid PIC](ADAPTIVE_YEE_HYBRID_PIC.md) |
| Kinetic reductions and collisions | [Slab gyrokinetics](SLAB_GYROKINETIC.md), [local Coulomb](LOCAL_COULOMB.md), [collisional ES](COLLISIONAL_ELECTROSTATIC.md), [collisional EM](COLLISIONAL_EMPIC.md), [collisional hybrid](COLLISIONAL_HYBRID.md), [collisional CGL](COLLISIONAL_CGL.md), [electron–ion drag](ELECTRON_ION_CELL_DRAG.md) |
| Reaction and field sources | [Ionization and recombination](IONIZING_ELECTROSTATIC.md), [antennas](ANTENNA_HYBRID.md), [radiating EMPIC](RADIATING_EMPIC.md), [Raycon annulus heating](RAYCON_ANNULUS_HEATING.md) |
| MPI field and particle models | [Maxwell](DISTRIBUTED_MAXWELL_IMPLEMENTATION.md), [electrostatics](DISTRIBUTED_ELECTROSTATIC_IMPLEMENTATION.md), [EMPIC](DISTRIBUTED_EMPIC_IMPLEMENTATION.md), [hybrid](DISTRIBUTED_HYBRID_IMPLEMENTATION.md), [open Hall](DISTRIBUTED_MIXED_HALL_PIC.md), [global collision streams](DISTRIBUTED_COLLISION_GLOBAL_STREAM.md) |
| MPI collision models and restart | [Collisional ES](DISTRIBUTED_COLLISIONAL_ELECTROSTATIC.md), [collisional EMPIC](DISTRIBUTED_COLLISIONAL_EMPIC.md), [collisional hybrid](DISTRIBUTED_COLLISIONAL_HYBRID.md), [hybrid checkpoints](DISTRIBUTED_HYBRID_CHECKPOINT.md) |
| Accelerators | [CUDA electrostatic](CUDA_ELECTROSTATIC.md), [CUDA hybrid](CUDA_HYBRID.md), [CUDA Yee EM](CUDA_YEE_ELECTROMAGNETIC.md), [CUDA/MPI electrostatic](CUDA_MPI_ELECTROSTATIC.md), [Metal electrostatic](METAL_ELECTROSTATIC.md), [Metal hybrid](METAL_HYBRID.md), [Metal Yee EM](METAL_YEE_ELECTROMAGNETIC.md), [Metal vacuum Maxwell](METAL_MAXWELL_VACUUM.md) |

## Development and evidence

- [Hosted CI and qualification](CI.md)
- [Continuation handoff](CLAUDE_HANDOFF.md) and [implementation workflow](IMPLEMENTATION_WORKFLOW.md)
- [44-package status](OPENCODE_PACKAGE_STATUS.md) and [package acceptance criteria](OPENCODE_IMPLEMENTATION_HANDOFF.md)
- [Milestone tracker](OPENCODE_ACCEPTANCE_TRACKER.md), [completeness roadmap](PLASMA_COMPLETENESS_IMPLEMENTATION_PLAN.md), and [audit evidence](DEEP_DEBUG_TRACKER.md)
- [Validation cases](../validation/), [paper benchmarks](../benchmark/tps_papers/README.md), and [contributing guide](../CONTRIBUTING.md)
- [Archived implementation records](../handoff/history/README.md) and [frozen November handoff](../handoff/2026-11-09/README.md)
