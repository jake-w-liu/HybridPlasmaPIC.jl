"""
    HybridPlasmaPIC

Plasma simulation toolkit with electrostatic and electromagnetic PIC,
kinetic-ion hybrid models, and finite-mass electron fluids. Model families use
periodic spectral operators, Yee differences, or adaptive meshes. Spectral
operators are supplied by SpectralOperators.jl. See
`docs/OPENCODE_PACKAGE_STATUS.md` for implementation status.
"""
module HybridPlasmaPIC

using FFTW
using LinearAlgebra
using Random
import SpectralOperators
using SpectralOperators:
    FourierGrid,
    deriv!,
    deriv,
    gradient!,
    divergence!,
    curl!,
    laplacian!,
    nyquist_channel!,
    project_divfree!,
    exp_filter!,
    dealias_two_thirds!,
    fft_friendly_size,
    with_fftw_wisdom,
    smoothing_transfer,
    BinomialSmoothWorkspace,
    binomial_smooth!,
    SBP1D,
    sbp_deriv!,
    sbp_deriv,
    sbp_deriv_x!,
    FourierDerivYWorkspace,
    fourier_deriv_y!

include("extensions.jl")
include("utils/validation.jl")
include("utils/exact_arithmetic.jl")
include("utils/error_free_arithmetic.jl")
include("utils/bounded_double.jl")
include("utils/enclosure.jl")
include("utils/double_double.jl")
include("utils/exact_linear_solve.jl")
include("utils/krylov_solvers.jl")
include("utils/scalar_ops.jl")

# §5.3 source tree. Grouped by subsystem directory; include order is the original
# verified dependency order. Spectral and mixed SBP/Fourier operators live in the
# sibling SpectralOperators.jl package and are imported above.

# --- Meshes ---
include("meshes/cartesian_mesh.jl")
include("meshes/local_finite_difference.jl")
include("meshes/curvilinear_mesh.jl")
include("meshes/periodic_shear_mesh.jl")
include("meshes/adaptive_mesh_refinement.jl")
include("meshes/static_amr_hierarchy.jl")
include("meshes/cartesian_amr_hierarchy.jl")
include("meshes/adaptive_yee_topology.jl")
include("meshes/dynamic_composite_adaptation.jl")
include("fields/yee_fields.jl")
include("fields/adaptive_yee_transfer.jl")
include("fields/adaptive_yee_hodge.jl")

# --- Particles ---
include("models/abstract_model.jl")
include("particles/particle_set.jl")
include("particles/loading.jl")
include("particles/kinematics_range.jl")
include("particles/relativistic_priming_dd.jl")
include("particles/boris_accuracy.jl")
include("particles/relativistic_boris_accuracy.jl")
include("particles/boris.jl")
include("particles/radiation_reaction.jl")
include("particles/sorting.jl")
include("particles/coulomb_scattering.jl")
include("particles/ionization_bounds.jl")
include("particles/collisions.jl")
include("particles/coulomb_local.jl")
include("parallel/domain_decomposition.jl")
include("parallel/pencil_decomposition.jl")
include("particles/provenance.jl")
include("particles/counter_rng.jl")
include("particles/migration.jl")

# --- Particle boundaries ---
include("boundaries/periodic.jl")
include("boundaries/reflecting_wall.jl")
include("boundaries/open_field_boundary.jl")
include("boundaries/yee_conductor.jl")

# --- Coupling: deposition / gather / moments ---
include("coupling/shapes.jl")
include("coupling/tsc_derivatives.jl")
include("coupling/deposit.jl")
include("coupling/gather.jl")
include("coupling/moments.jl")
include("coupling/sheared_hybrid_coupling.jl")
include("coupling/yee_charge.jl")
include("coupling/composite_cloud.jl")
include("coupling/cartesian_composite_cloud.jl")
include("coupling/periodic_composite_cloud.jl")
include("coupling/yee_transverse.jl")
include("coupling/yee_straight_flights.jl")
include("coupling/periodic_yee_cloud.jl")

# --- Electrons + hybrid model + field state ---
include("electrons/closures.jl")
include("electrons/isothermal_energy.jl")
include("electrons/polytropic_pressure.jl")
include("electrons/polytropic_energy.jl")
include("fields/field_state.jl")              # HybridFields
include("fields/antenna.jl")                  # external antenna/RF field source
include("models/hybrid_pic.jl")               # HybridModel + compute_moments!
include("electrons/ohms_law.jl")
include("electrons/viscosity.jl")
include("electrons/species_friction.jl")     # friction of several ion species
include("fields/sheared_hybrid_operators.jl")
include("electrons/energy_equation.jl")
include("electrons/spectral_conduction.jl")
include("electrons/face_flux_limited_conduction.jl")
include("electrons/joint_face_flux_conduction.jl")

# --- Integrators ---
include("integrators/abstract_integrator.jl")
include("integrators/extrapolated_leapfrog.jl")
include("electrons/evolving_gyrotropic.jl")
include("integrators/antenna_hybrid.jl")
include("electrons/thermal_exchange.jl")
include("electrons/drift_exchange.jl")
include("integrators/collisional_hybrid.jl")
include("integrators/camcl.jl")
include("integrators/semi_implicit.jl")

# --- Initial conditions: waves + shocks ---
include("initial_conditions/rankine_hugoniot_shock.jl")
include("initial_conditions/linear_waves.jl")
include("initial_conditions/reflecting_wall_shock.jl")
include("boundaries/particle_reservoir.jl")
include("initial_conditions/reflecting_wall_shock2d.jl")
include("initial_conditions/reflecting_wall_shock3d.jl")
include("initial_conditions/shock_ramp.jl")

# --- Models: full PIC ---
include("models/electrostatic.jl")
include("electrons/electron_ion_cell_drag.jl")
include("models/empic_transaction.jl")
include("models/empic_integer_fft.jl")
include("models/full_pic.jl")
include("models/empic_collection.jl")
include("models/empic_schedule_planning.jl")
include("integrators/radiating_empic.jl")
include("models/empic_coupled_error_control.jl")
include("models/empic_radix_fft.jl")
include("models/empic_ngp_macro.jl")
include("models/empic_ngp_persistent.jl")
include("integrators/collisional_empic.jl")
include("integrators/collisional_electrostatic.jl")
include("integrators/ionizing_electrostatic.jl")
include("integrators/paired_empic.jl")
include("integrators/implicit_hybrid.jl")
include("integrators/implicit_em.jl")
include("meshes/nonuniform_yee_grid.jl")
include("integrators/implicit_yee_em.jl")
include("integrators/implicit_pic_nonlinear.jl")
include("models/maxwell_vacuum.jl")
include("models/yee_cold_electron_fluid.jl")
include("electrons/yee_ten_moment.jl")
include("models/yee_fluid_ions.jl")
include("electrons/quasineutral_inertia.jl")
include("models/quasineutral_inertial_hybrid.jl")
include("models/adaptive_maxwell_vacuum.jl")
include("models/adaptive_maxwell_sourced.jl")
include("models/adaptive_maxwell_multirate.jl")
include("coupling/adaptive_yee_current.jl")
include("coupling/adaptive_yee_magnetic.jl")
include("coupling/adaptive_yee_ion_orbit.jl")
include("fields/adaptive_yee_hall_induction.jl")
include("fields/adaptive_yee_ion_friction.jl")
include("fields/adaptive_yee_path_ion_density.jl")
include("fields/adaptive_yee_hybrid_step.jl")
include("models/adaptive_yee_hybrid_pic.jl")
include("models/yee_thermal_flux.jl")
include("models/adaptive_yee_empic.jl")
include("models/yee_conductive_layer.jl")
include("models/yee_pml.jl")
include("models/yee_longitudinal_pic.jl")
include("models/static_composite_electrostatic.jl")
include("models/dynamic_composite_electrostatic.jl")
include("diagnostics/dynamic_composite_electrostatic.jl")
include("fields/cartesian_composite_poisson.jl")
include("models/adaptive_composite_electrostatic.jl")
include("meshes/cartesian_composite_adaptation.jl")
include("models/yee_electromagnetic_pic.jl")
include("models/material_yee_pic.jl")
include("models/yee_impact_longitudinal_pic.jl")
include("models/yee_absorbing_longitudinal_pic.jl")
include("models/hall_mhd.jl")
include("fields/mixed_shock_operators.jl")
include("fields/mixed_mode_projection.jl")
include("fields/mixed_hall_projection.jl")
include("models/open_hall_hybrid.jl")
include("models/open_hall_pressure_transport.jl")
include("coupling/mixed_cic.jl")
include("boundaries/open_hall_reservoir.jl")
include("models/gyrokinetics.jl")
include("models/slab_gyrokinetic_pic.jl")
include("models/adaptive_slab_gyrokinetic.jl")
include("models/toroidal_guiding_centre.jl")
include("models/sheared_periodic_hybrid_pic.jl")
include("models/cuda_hybrid.jl")
include("models/cuda_camcl.jl")
include("models/cuda_axial_open_hall.jl")
include("models/cuda_electrostatic.jl")
include("models/cuda_toroidal_solid_electrostatic.jl")
include("models/cuda_implicit_electrostatic.jl")
include("models/cuda_implicit_yee_em.jl")
include("models/cuda_implicit_em.jl")
include("models/cuda_yee_em.jl")
include("models/cuda_adaptive_maxwell.jl")
include("models/cuda_slab_gyrokinetic.jl")
include("models/cuda_mpi_electrostatic.jl")
include("models/metal_electrostatic.jl")
include("models/metal_maxwell_vacuum.jl")
include("models/metal_yee_em.jl")
include("models/metal_hybrid.jl")
include("initial_conditions/sheared_hybrid.jl")
include("meshes/toroidal_annulus_mesh.jl")
include("electrons/annulus_rf_heating.jl")
include("coupling/toroidal_annulus_hybrid_coupling.jl")
include("fields/toroidal_annulus_hybrid_operators.jl")
include("models/toroidal_annulus_hybrid_pic.jl")
include("initial_conditions/toroidal_annulus_hybrid.jl")
include("meshes/toroidal_solid_mesh.jl")
include("meshes/toroidal_solid_import.jl")
include("coupling/toroidal_solid_particles.jl")
include("fields/toroidal_solid_poisson.jl")
include("initial_conditions/toroidal_solid_rotating.jl")
include("models/toroidal_solid_electrostatic.jl")
include("models/toroidal_solid_hall.jl")
include("models/toroidal_solid_hybrid_pic.jl")
include("fields/toroidal_grid_operators.jl")
include("coupling/toroidal_grid_particles.jl")
include("models/toroidal_hybrid_pic.jl")

# --- Diagnostics ---
include("diagnostics/pressure_tensor.jl")
include("diagnostics/phase_space.jl")
include("diagnostics/spectra.jl")
include("diagnostics/relativistic_moments.jl")
include("diagnostics/empic_coupled_error_control.jl")
include("diagnostics/empic_coupled_effectivity.jl")
include("diagnostics/conservation.jl")        # energy/momentum budgets (needs kinetic_energy)
include("diagnostics/implicit_em.jl")
include("diagnostics/implicit_yee_em.jl")
include("diagnostics/open_hall_energy.jl")
include("diagnostics/toroidal_annulus_hybrid.jl")
include("diagnostics/adaptive_composite_electrostatic.jl")
include("diagnostics/shock_surface.jl")       # shock diag (needs PerpShock2D/3D)
include("diagnostics/synthetic_spacecraft.jl")
include("diagnostics/ray_tracing.jl")         # WKB ray tracing (needs _require_finite_point3)
include("diagnostics/yee_diagnostics.jl")

# --- Parallel ---
include("parallel/threads.jl")
include("parallel/gpu.jl")
include("parallel/mpi.jl")

# --- IO ---
include("io/publication.jl")
include("io/checkpoint.jl")
include("io/electron_ion_cell_drag_checkpoint.jl")
include("io/antenna_hybrid_checkpoint.jl")
include("io/static_composite_electrostatic_checkpoint.jl")
include("io/dynamic_composite_electrostatic_checkpoint.jl")
include("io/adaptive_composite_electrostatic_checkpoint.jl")
include("io/slab_gyrokinetic_checkpoint.jl")
include("io/adaptive_slab_gyrokinetic_checkpoint.jl")
include("io/toroidal_guiding_centre_checkpoint.jl")
include("io/sheared_hybrid_checkpoint.jl")
include("io/toroidal_annulus_hybrid_checkpoint.jl")
include("io/toroidal_solid_electrostatic_checkpoint.jl")
include("io/toroidal_solid_hall_checkpoint.jl")
include("io/toroidal_solid_hybrid_checkpoint.jl")
include("io/toroidal_hybrid_checkpoint.jl")
include("io/toroidal_geqdsk.jl")
include("io/implicit_hybrid_checkpoint.jl")
include("io/implicit_em_checkpoint.jl")
include("io/implicit_yee_em_checkpoint.jl")
include("io/maxwell_vacuum_checkpoint.jl")
include("io/yee_cold_electron_fluid_checkpoint.jl")
include("io/quasineutral_inertial_hybrid_checkpoint.jl")
include("io/adaptive_maxwell_vacuum_checkpoint.jl")
include("io/adaptive_maxwell_multirate_checkpoint.jl")
include("io/adaptive_maxwell_sourced_checkpoint.jl")
include("io/adaptive_yee_hybrid_checkpoint.jl")
include("io/adaptive_yee_hybrid_archive.jl")
include("io/adaptive_yee_empic_checkpoint.jl")
include("io/material_yee_checkpoint.jl")
include("parallel/mpi_material_yee.jl")
include("parallel/mpi_toroidal_solid_electrostatic.jl")
include("io/yee_conductive_layer_checkpoint.jl")
include("io/yee_pml_checkpoint.jl")
include("io/empic_collection_checkpoint.jl")
include("io/radiating_empic_checkpoint.jl")
include("io/empic_coupled_error_control_checkpoint.jl")
include("io/empic_ngp_persistent_checkpoint.jl")
include("io/yee_longitudinal_checkpoint.jl")
include("io/yee_electromagnetic_checkpoint.jl")
include("io/yee_impact_longitudinal_checkpoint.jl")
include("io/yee_absorbing_longitudinal_checkpoint.jl")
include("io/collisional_checkpoint.jl")
include("io/collisional_empic_checkpoint.jl")
include("io/collisional_electrostatic_checkpoint.jl")
include("io/ionizing_electrostatic_checkpoint.jl")
include("io/paired_empic_checkpoint.jl")
include("io/open_hall_checkpoint.jl")
include("io/metadata.jl")
include("io/hdf5_output.jl")
include("io/restart.jl")
include("io/leroy_shock_checkpoint.jl")

# --- Verification ---
include("verification/normalization.jl")
include("raycon/Raycon.jl")                   # RAYCON port (normalized API needs PlasmaUnits)
include("raycon/annulus_heating.jl")
include("verification/shock_sweep.jl")        # run_perp_shock (used by Oracles/Campaign)
include("verification/shock_campaign.jl")
include("verification/shock_convergence.jl")
include("verification/instability_sweep.jl")   # firehose_growth (Phase-1 kinetic instabilities)
include("verification/oracles.jl")
include("verification/metrics.jl")
include("verification/tps_surface.jl")
include("verification/tps_onset.jl")
include("verification/tps_linear_iv.jl")
include("verification/tps_trapped.jl")
include("verification/tps_surface_waves.jl")
include("verification/tps_surface_layer.jl")
include("verification/tps_forecast.jl")
include("verification/tps_prepare.jl")
include("verification/tps_nonlinear.jl")
include("verification/tps_open_kinetics.jl")
include("verification/tps_open_modes.jl")
include("verification/tps_open_pulse.jl")

export FourierGrid, deriv!, deriv, gradient!, divergence!, curl!, project_divfree!, laplacian!
export ParticleSet,
    nparticles,
    load_uniform!,
    load_lattice!,
    load_lattice_1d!,
    load_maxwellian!,
    load_quiet_velocities!,
    set_density_weight!,
    rank_seed,
    rank_rng,
    global_particle_id,
    assign_global_particle_ids!,
    ParticleProvenanceLog,
    record_injection!,
    record_crossing!,
    record_reflection!,
    record_max_kinetic_energy!,
    provenance_summary,
    boris_kick,
    push_uniform!,
    push_gathered!,
    apply_radiation_reaction!,
    apply_antenna!,
    apply_periodic!,
    apply_reflecting!,
    apply_absorbing!
export ShapeFunction,
    NGP,
    CIC,
    TSC,
    PCS,
    deposit_scalar!,
    gather_scalar!,
    gather_vector!,
    density!,
    momentum!,
    current!,
    pressure_tensor!,
    temperature_components
export ElectronClosure,
    EvolvingElectrons,
    TransportElectrons,
    ConductingElectrons,
    FieldAlignedConductingElectrons,
    FluxLimitedConductingElectrons,
    FieldAlignedFluxLimitedConductingElectrons,
    FieldAlignedSpitzerConductingElectrons,
    FaceFluxLimitedConductingElectrons,
    JointFaceFluxLimitedConductingElectrons,
    face_flux_conduction_diagnostics,
    IsothermalElectrons,
    PolytropicElectrons,
    CGLElectrons,
    EvolvingCGLElectrons,
    gyrotropic_electron_pressures,
    gyrotropic_electron_diagnostics,
    cgl_pperp,
    cgl_ppar,
    is_anisotropic,
    electron_pressure!,
    anisotropic_pressure_force!,
    closure_gamma,
    HybridModel,
    CoulombHybridModel,
    HybridFields,
    compute_moments!,
    ohms_law!,
    faraday_rhs!,
    magnetic_divergence!,
    project_b!,
    compute_moments_multi!,
    advance_electron_pressure!,
    electron_velocity!
export HybridStepper,
    AntennaHybridStepper,
    antenna_work,
    ImplicitHybridStepper,
    ImplicitHybridSolveReport,
    ImplicitHybridConvergenceError,
    implicit_hybrid_diagnostics,
    ImplicitEMPICStepper,
    ImplicitEMSolveReport,
    ImplicitEMConvergenceError,
    implicit_em_diagnostics,
    ImplicitYeeEMPICStepper,
    NonuniformYeeGrid,
    CompatibleYeeSolveReport,
    RelativisticYeeSolveReport,
    implicit_yee_em_diagnostics,
    CUDAHybridStepper,
    CUDACAMCLStepper,
    cuda_camcl_stepper,
    cuda_camcl_host_snapshot,
    cuda_camcl_host_diagnostics,
    cuda_hybrid_stepper,
    cuda_hybrid_host_snapshot,
    cuda_hybrid_host_diagnostics,
    CUDAAxialOpenHall,
    cuda_axial_open_hall,
    cuda_axial_open_hall_host_snapshot,
    cuda_axial_open_hall_host_diagnostics,
    CUDAElectrostaticStepper,
    cuda_electrostatic_stepper,
    cuda_electrostatic_host_snapshot,
    cuda_electrostatic_host_diagnostics,
    CUDAToroidalSolidElectrostatic,
    cuda_toroidal_solid_electrostatic_stepper,
    cuda_toroidal_solid_electrostatic_host_snapshot,
    cuda_toroidal_solid_electrostatic_host_diagnostics,
    CUDAImplicitElectrostaticStepper,
    cuda_implicit_electrostatic_stepper,
    cuda_implicit_electrostatic_host_snapshot,
    cuda_implicit_electrostatic_host_diagnostics,
    CUDAImplicitYeeEMPICStepper,
    CUDAImplicitEMPICStepper,
    cuda_implicit_empic,
    cuda_implicit_em_host_snapshot,
    cuda_implicit_em_host_diagnostics,
    cuda_implicit_yee_em_stepper,
    cuda_implicit_yee_em_host_snapshot,
    cuda_implicit_yee_em_host_diagnostics,
    CUDAYeeEMStepper,
    cuda_yee_em_stepper,
    cuda_yee_pec_em_stepper,
    cuda_yee_em_host_snapshot,
    cuda_yee_em_host_diagnostics,
    CUDAMPIElectrostaticStepper,
    cuda_mpi_electrostatic_stepper,
    cuda_mpi_electrostatic_host_snapshot,
    cuda_mpi_electrostatic_diagnostics,
    cuda_mpi_electrostatic_rebalance!,
    MetalElectrostaticStepper,
    metal_electrostatic_stepper,
    metal_electrostatic_host_snapshot,
    metal_electrostatic_host_diagnostics,
    MetalMaxwellVacuum,
    metal_maxwell_vacuum,
    metal_maxwell_vacuum_host_snapshot,
    metal_maxwell_vacuum_host_diagnostics,
    MetalYeeEMStepper,
    metal_yee_em_stepper,
    metal_yee_em_host_snapshot,
    metal_yee_em_host_diagnostics,
    MetalHybridStepper,
    metal_hybrid_stepper,
    metal_hybrid_host_snapshot,
    metal_hybrid_host_diagnostics,
    CollisionalHybridStepper,
    collisional_hybrid_phase,
    ElectronIonThermalExchange,
    ElectronDriftReservoir,
    electron_ion_drift_exchange!,
    ElectronIonCellDrag,
    electron_cell_drag_diagnostics,
    CollisionalEMPICStepper,
    CollisionalElectrostaticPIC,
    IonizingElectrostaticPIC,
    init!,
    step!,
    kinetic_energy,
    kinetic_energy_relativistic,
    magnetic_energy,
    electron_internal_energy,
    electron_conduction_diagnostics,
    electron_ion_exchange_diagnostics,
    mode_amplitude,
    recommended_dt
export MHDState, rankine_hugoniot
export save_checkpoint, load_checkpoint!
export kdv_soliton, kdv_solve
export SBP1D, sbp_deriv!, sbp_deriv, sbp_deriv_x!, FourierDerivYWorkspace, fourier_deriv_y!
export MixedShockOperators,
    mixed_gradient!,
    mixed_curl!,
    mixed_divergence!,
    mixed_derivative_transpose!,
    MixedHallWorkspace,
    mixed_hall_rhs!,
    mixed_magnetic_rate_budget,
    MixedHallProjectionWorkspace,
    MixedHallProjectionError,
    project_mixed_field!,
    project_mixed_rate!
export PeriodicShearGrid, ShearedPeriodicHybridPIC, ShearedHybridFieldReport
export ToroidalAnnulusGrid, ToroidalAnnulusHybridPIC
export ToroidalAnnulusStageReport, ToroidalAnnulusStepReport
export load_toroidal_annulus_cold!,
    load_toroidal_annulus_rotating!, load_toroidal_annulus_canonical!
export toroidal_annulus_vacuum_flux, toroidal_annulus_diagnostics, read_toroidal_geqdsk
export toroidal_annulus_contact, toroidal_annulus_specular_contact, toroidal_annulus_specular_drift
export ToroidalAnnulusMaterialPhase,
    toroidal_annulus_material_phase, toroidal_annulus_material_stencil
export ToroidalSolidGrid,
    toroidal_solid_topology,
    toroidal_solid_poisson!,
    toroidal_solid_charge,
    toroidal_solid_gather,
    load_toroidal_solid_cold!,
    toroidal_solid_rotating_equilibrium
export ToroidalSolidElectrostaticPIC, toroidal_solid_diagnostics
export ToroidalSolidHall, toroidal_solid_hall_fields
export ToroidalSolidHybridPIC, toroidal_solid_hybrid_snapshot
export toroidal_metrics, toroidal_curl, ToroidalHybridPIC
export toroidal_hybrid_snapshot, toroidal_hybrid_diagnostics
export to_logical, load_sheared_uniform!, sheared_hybrid_diagnostics
export ToroidalGrid,
    gridsize,
    scale_factors,
    jacobian,
    to_cartesian,
    metric_gradient,
    metric_divergence,
    AMRGrid,
    ncells,
    cell_center,
    refine_flags,
    refine,
    restrict!,
    prolong!,
    effective_resolution
export PerpShock,
    ShockInjector, init_shock!, step_shock!, deposit_moments!, compute_E!, shock_density_weight
export LeroyBoundary, step_leroy_shock!
export Electrostatic1D,
    ElectrostaticPIC, init_espic!, step_espic!, poisson_E!, field_energy, electrostatic_diagnostics
export flux_speed, flux_per_density, inject_face_1d!
export total_momentum,
    total_momentum_relativistic,
    electric_work,
    temperatures_par_perp,
    velocity_histogram,
    phase_space_histogram,
    power_spectrum,
    pressure_strain,
    shock_front
export cell_index, sort_particles!, particles_per_cell, memory_bytes
export LogicalRankLayout,
    nranks,
    rank_coords,
    rank_index,
    rank_bounds,
    rank_of_position,
    PencilDecomposition3D,
    pencil_decomposition,
    pencil_nranks,
    pencil_rank_coords,
    pencil_rank_index,
    pencil_bounds,
    pencil_local_size,
    pencil_owner,
    pencil_orientation_axes,
    GPUAwareMPIStatus,
    gpu_aware_mpi_status,
    mpi_buffer_uses_host_staging,
    host_staging_buffer,
    copy_from_host_staging!,
    MPIBufferPlan,
    prepare_mpi_buffer,
    finish_mpi_buffer!,
    ensure_mpi_initialized!,
    mpi_initialized,
    mpi_comm_size,
    mpi_comm_rank,
    mpi_dims_create,
    MPICartesianCommunicator,
    create_cartesian_communicator,
    free_mpi_communicator!,
    mpi_cartesian_neighbor,
    mpi_rank_layout_description,
    MPI_CHECKPOINT_SCHEMA_VERSION,
    save_mpi_checkpoint,
    load_mpi_checkpoint!,
    mpi_allreduce_diagnostics,
    mpi_compute_moments!,
    mpi_exchange_field_halos!,
    mpi_exchange_ghost_moments!,
    mpi_init!,
    mpi_step!,
    mpi_migrate_particles!,
    exchange_field_halos!,
    exchange_ghost_moments!,
    reduce_diagnostics,
    sum_diagnostics,
    min_diagnostics,
    max_diagnostics,
    append_particles!,
    migrate_particles!
export particle_array_backend,
    particle_storage_backend,
    BackendMemoryStatus,
    backend_memory_status,
    memory_pressure,
    reclaim_backend_memory!,
    copy_particles_to_backend,
    copy_particles_to_host,
    prepare_gpu_backend!
export binomial_smooth!, smoothing_transfer, BinomialSmoothWorkspace
export supported_extensions,
    extension_name,
    extension_dependency_name,
    extension_loaded,
    loaded_extensions,
    require_extension,
    extension_dependency_module,
    extension_device_array_type,
    disallow_scalar_indexing!,
    write_field_hdf5,
    read_field_hdf5,
    distributed_fft_plan,
    distributed_fft_input,
    distributed_fft_output,
    distributed_fft_forward!,
    distributed_fft_inverse!,
    distributed_fft_roundtrip_error,
    distributed_fourier_grid,
    with_active_distributed_fourier_grid,
    distributed_mixed_shock_operators,
    distributed_mixed_hall_workspace,
    distributed_mixed_hall_sat_workspace,
    distributed_mixed_hall_projection_workspace,
    distributed_mixed_hall_step_workspace,
    advance_mixed_hall_field!,
    distributed_mixed_hall_pic,
    mixed_hall_pic_state,
    distributed_field,
    staggered_shift!,
    staggered_shift,
    staggered_deriv!,
    staggered_deriv,
    distributed_maxwell_vacuum,
    distributed_maxwell_diagnostics,
    repartition_maxwell!,
    advance_maxwell_subcycles!,
    discard_maxwell_subcycles!,
    distributed_poisson_field!,
    distributed_electrostatic_pic,
    repartition_espic!,
    distributed_collisional_electrostatic_pic,
    distributed_collisional_empic,
    distributed_collisional_hybrid,
    distributed_empic,
    distributed_implicit_empic,
    repartition_empic!,
    distributed_hybrid,
    repartition_hybrid!,
    pencil_rebalance_plan,
    hybrid_diagnostics
export gather_at,
    SyntheticProbe,
    sample!,
    advance!,
    shock_frame,
    dehoffmann_teller_velocity,
    classify_reflected,
    reflected_flux_fraction
export RunMetadata, capture_metadata, CHECKPOINT_SCHEMA_VERSION, save_run, load_run
export PlasmaUnits, alfven_speed, gyrofrequency, inertial_length, to_SI, to_normalized
export coulomb_normalization
export rh_branches
export SpectralOperators, exp_filter!, dealias_two_thirds!, fft_friendly_size, with_fftw_wisdom
export OpenHallHybrid, OpenHallReservoir, OpenHallStepReport, OpenHallControllerError
export open_hall_pressure_transport
export ReservoirDrawBudgetError, open_hall_diagnostics
export GyrocentreSet, SlabGyrokineticPIC, SlabGyrokineticFieldReport, slab_gyrokinetic_diagnostics
export CUDASlabGyrokineticPIC, cuda_slab_gyrokinetic_pic, cuda_slab_gyrokinetic_snapshot
export AdaptiveSlabGyrokineticPIC
export ToroidalGuidingCentre,
    toroidal_guiding_centre_field,
    toroidal_guiding_centre_snapshot,
    toroidal_guiding_centre_diagnostics
export GuidingCentre,
    exb_drift, gradb_drift, curvature_drift, drift_velocity, push_guiding_centre!, gyroaverage
export CAMCLStepper, init_camcl!, step_camcl!
export PairedEMPICStepper
export EMPIC, EMPIC1D, init_empic!, step_empic!, em_field_energy, charge_conservation_residual
export empic1d_charge_jump, empic1d_ngp_localize, empic1d_ngp_trial, empic1d_ngp_macro
export PlanarNGPEMPICStepper
export set_empic1d_schedule!, set_empic_schedule!
export EMPICSchedulePlan, plan_empic_schedule
export electromagnetic_diagnostics, empic_error_effectivity
export RadiatingEMPICStepper, radiation_ledger
export YeeLongitudinalPIC, yee_longitudinal_diagnostics
export StaticAMRHierarchy1D, StaticCompositeElectrostaticPIC, StaticCompositeESReport
export DynamicCompositeElectrostaticPIC, DynamicCompositeESRegridReport, regrid!, adapt!
export CartesianAMRHierarchy,
    cartesian_amr_patch_ghosts,
    AdaptiveCompositeElectrostaticPIC,
    AdaptiveCompositeESSolveReport,
    AdaptiveCompositeESStepReport,
    AdaptiveCompositeESRegridReport,
    composite_electric_field
export composite_electrostatic_diagnostics, patch_electric_field, set_neumann_flux!
export set_electrode_corners!, set_electrostatic_boundary_profiles!, set_dielectric_permittivity!
export AdaptiveYeeTopology,
    adaptive_yee_gradient, adaptive_yee_curl, adaptive_yee_divergence, adaptive_yee_restrict
export AdaptiveMaxwellVacuum, AdaptiveMaxwellMultirate, adaptive_maxwell_diagnostics
export CUDAAdaptiveMaxwellStepper, cuda_adaptive_maxwell_multirate, cuda_adaptive_maxwell_snapshot
export AdaptiveMaxwellSourced, AdaptiveYeeCurrent, adaptive_maxwell_leaf_energy_density
export AdaptiveYeeCoupling,
    AdaptiveYeeTrajectory, adaptive_yee_deposit_current, adaptive_yee_gather_electric
export adaptive_yee_gather_magnetic, adaptive_yee_ion_orbit
export AdaptiveYeeHallInduction, adaptive_yee_hall_induction, adaptive_yee_hall_midpoint
export AdaptiveYeePathIonDensity, adaptive_yee_hybrid_step
export AdaptiveYeeHybridPIC, adaptive_yee_hybrid_state
export AdaptiveYeeEMPIC, adaptive_yee_particles
export MaterialYeePIC, material_yee_snapshot, material_yee_diagnostics
export DistributedMaterialYeePIC, distributed_material_yee_pic
export DistributedToroidalSolidElectrostaticPIC, distributed_toroidal_solid_electrostatic_pic
export toroidal_solid_local_snapshot
export YeeColdElectronFluid, yee_cold_electron_diagnostics, yee_fluid_ions
export yee_electron_pressure_tensor
export QuasineutralInertialHybrid, quasineutral_inertial_state, quasineutral_inertial_diagnostics
export YeeElectromagneticPIC, yee_electromagnetic_diagnostics
export YeeImpactLongitudinalPIC, yee_impact_longitudinal_diagnostics
export YeeAbsorbingLongitudinalPIC, yee_absorbing_longitudinal_diagnostics
export YeeGrid,
    YeeFields,
    yee_coordinates,
    yee_curl!,
    yee_divergence!,
    yee_electric_charge!,
    YeeChargeWorkspace,
    YeeTriangularCloud,
    yee_particle_charge!,
    yee_longitudinal_impulse!,
    yee_longitudinal_voltage,
    yee_longitudinal_field,
    apply_yee_pec!,
    MaxwellVacuum,
    YeeConductiveLayer,
    YeePML,
    pml_diagnostics,
    absorber_diagnostics,
    maxwell_cfl,
    step_maxwell!,
    yee_poynting,
    yee_poynting_flux,
    yee_source_work,
    yee_modified_energy
export HallMHDModel, HallMHDState, hall_mhd_ohms_law!, hall_mhd_rhs!, step_hall_mhd!
export run_perp_shock, run_perp_shock_rh, run_perp_shock_leroy, perp_shock_sweep
export firehose_growth, ion_cyclotron_growth, weibel_growth, reconnection_growth
export collide_bgk!, collide_coulomb!, collide_neutral_mcc!, ionize_mcc!
export CoulombCollisionWorkspace
export deposit_scalar_threaded!, density_threaded!
export energy_budget, momentum_budget, jdotE_density, resistive_dissipation
export archive_run, load_archive, load_archive!, sample_particles
export initial_ramp!, ramp_width_scan, box_length_scan
export PerpShock2D,
    init_shock2d!,
    step_shock2d!,
    deposit_moments2d!,
    compute_E2d!,
    shock2d_density_weight,
    shock_surface
export PerpShock3D,
    ShockCNWorkspace,
    ShockCNConvergenceError,
    init_shock3d!,
    step_shock3d!,
    deposit_moments3d!,
    compute_E3d!,
    shock3d_density_weight,
    shock_surface3d,
    magnetic_divergence3d,
    run_perp_shock3d
export checkpoint_shock3d,
    restore_shock3d, production_3d_case, shock_campaign_3d, compare_dims_shock
export cn_multiplier, run_whistler, compare_integrators_whistler
export crossing_time, four_spacecraft_timing, four_spacecraft_traces
export load_imbalance,
    tile_loads,
    particle_load_imbalance,
    balanced_tile_ranges,
    balanced_tile_loads,
    particle_load_balance
export TPSSurface, TPSTrapped, TPSOnset, TPSLinearIV
export TPSSurfaceWaves
export TPSSurfaceLayer
export TPSForecast
export TPSPrepare
export TPSNonlinear
export TPSOpenKinetics
export TPSOpenModes
export TPSOpenPulse
export compare_to_reference,
    reproduce_established_shock,
    published_hybrid_reference_ids,
    published_hybrid_reference_metadata,
    published_hybrid_reference,
    compare_to_published_hybrid_reference
export boundary_energy_flux,
    shock_surface_spectrum,
    transverse_coherence,
    CrossingLogger,
    log_crossings!,
    crossing_count,
    energy_gain,
    boundary_reflection_fraction,
    normal_incidence_frame
export particle_work!, mixed_divcurl_residual
export RayMedium,
    AnalyticRayMedium,
    GridRayMedium,
    hybrid_wave_dispersion,
    hybrid_wave_frequencies,
    hybrid_wavenumbers,
    wave_group_velocity,
    trace_ray
export Raycon, raycon_annulus_heating, raycon_annulus_ion_heating, raycon_annulus_timestep
export write_field, read_field, async_save
export mach_sweep, convergence_study

end # module
