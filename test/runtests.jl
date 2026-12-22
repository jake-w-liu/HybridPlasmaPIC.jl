# Run the package tests. Arguments select files by the start of their path, so
#
#   Pkg.test("HybridPlasmaPIC"; test_args = ["particles", "models/empic"])
#
# runs particles/*.jl and models/empic*.jl. README.md holds the rules for writing a test.
using HybridPlasmaPIC, Serialization, Test
import MPI

include("support/TestSupport.jl")
using .TestSupport: ReportedTestSet

if haskey(ENV, "HPIC_SEEDED_DEFINITION") # tools/seeded_faults.jl starts the ranks with it.
    import PencilArrays, PencilFFTs # The definition can be in their extension.
    Core.eval(deserialize(ENV["HPIC_SEEDED_DEFINITION"])...)
end

# From the arithmetic up to the models, so that the first failure is the most basic one.
const DIRECTORIES = [
    "utils",
    "parallel",
    "meshes",
    "particles",
    "boundaries",
    "coupling",
    "fields",
    "electrons",
    "integrators",
    "initial_conditions",
    "models",
    "raycon",
    "io",
    "diagnostics",
    "verification",
    "quality",
    "mpi",
    "device",
]
const ON_RANKS = haskey(ENV, "PMI_RANK") # Set by the MPICH launcher.

function selected_files()
    files = String[]
    for directory in filter(name -> isdir(joinpath(@__DIR__, name)), DIRECTORIES)
        for file in filter(endswith(".jl"), readdir(joinpath(@__DIR__, directory)))
            push!(files, "$directory/$file")
        end
    end
    # Device tests need the hardware and run only on request.
    isempty(ARGS) && return filter(!startswith("device/"), files)
    append!(files, filter(startswith("test_"), readdir(@__DIR__))) # Not converted yet.
    for argument in ARGS
        any(startswith(argument), files) || error("No test file starts with $argument")
    end
    return filter(file -> any(prefix -> startswith(file, prefix), ARGS), files)
end

# Each file gets its own module, so files cannot depend on each other.
function run_file(file)
    name = Symbol(replace(first(splitext(file)), r"\W" => '_'))
    sandbox = @eval(Main, module $name end)
    Base.include(sandbox, joinpath(@__DIR__, file))
    return nothing
end

# One launch shares the compilation between the MPI files. Every rank starts this script.
function launch_ranks(files; options = ``)
    ranks = get(ENV, "HPIC_MPI_RANKS", "4")
    julia = `$(Base.julia_cmd()) $options --project=$(Base.active_project())`
    return `$(MPI.mpiexec()) -n $ranks $julia $(@__FILE__) $files`
end

# HPIC_TEST_GROUP selects one suite group ("1".."16"); unset/"all" runs every group in order.
# Groups are contiguous slices rebalanced from measured CI timings; a handful of
# unmeasured tail files were estimated at 5 min each when choosing boundaries.
is_present(file) = isfile(joinpath(@__DIR__, file))
const HPIC_TEST_GROUPS = [
    [
        "test_exact_arithmetic.jl",
        "test_exact_linear_solve.jl",
        "test_exact_ieee_packing.jl",
        "test_slab_gyrokinetic.jl",
        "test_slab_gyrokinetic_oracles.jl",
        "test_slab_gyrokinetic_guides.jl",
        "test_slab_gyrokinetic_pairs.jl",
        "test_slab_gyrokinetic_em.jl",
        "test_slab_gyrokinetic_weights.jl",
        "test_sheared_hybrid.jl",
        "test_toroidal_annulus_hybrid.jl",
        "test_toroidal_solid_models.jl",
        "test_implicit_em.jl",
        "test_implicit_yee_em.jl",
        "test_implicit_yee_transverse.jl",
        "test_implicit_hybrid_phase.jl",
        "test_implicit_hybrid.jl",
        "test_implicit_hybrid_pressure.jl",
        "test_implicit_hybrid_heating.jl",
        "test_static_composite_electrostatic.jl",
        "test_dynamic_composite_electrostatic.jl",
        "test_adaptive_composite_electrostatic.jl",
        "test_periodic_adaptive_composite_electrostatic.jl",
        "test_shared_scalar_shapes.jl",
        "test_open_hall_hybrid.jl",
        "test_yee_particle_charge.jl",
        "test_yee_longitudinal_pic.jl",
        "test_yee_electromagnetic_pic.jl",
        "test_linear_cn_range.jl",
        "test_whistler_packet_allocation.jl",
        "test_whistler_bigint_count.jl",
        "test_operators.jl",
        "test_spectral_extra.jl",
        "test_particles.jl",
    ],
    [
        "test_particle_kinematics_range.jl",
        "test_boris_accuracy.jl",
        "test_native_device_factors.jl",
        "test_coordinate_range_endpoints.jl",
        "test_relativistic_validation.jl",
        "test_relativistic_output_closure.jl",
        "test_relativistic_species_factors.jl",
        "test_boundary_edges.jl",
        "test_interval_validation.jl",
        "test_provenance.jl",
        "test_reference_provenance.jl",
        "test_validation_frequency.jl",
        "test_mode_history.jl",
        (is_present("tps_study_files.jl") ? include("tps_study_files.jl") : ())...,
        "test_parallel_wave_history.jl",
        "test_oblique_hall_history.jl",
    ],
    [
        "test_cgl_energy_range.jl",
        "test_cgl_energy_boundaries.jl",
        "test_cgl_energy_resources.jl",
        "test_inertia.jl",
        "test_inertia_energy_range.jl",
        "test_forcing.jl",
        "test_antenna_hybrid.jl",
        "test_hall_mhd.jl",
        "test_dispersion.jl",
    ],
    [
        "test_dispersion_oracle.jl",
        "test_ray_tracing.jl",
        "test_raycon.jl",
        "test_phase_helpers.jl",
        "test_rk4_mixed_stability.jl",
        "test_rk4_original_duration.jl",
        "test_timestep_bigfloat_context.jl",
        "test_provenance_log.jl",
    ],
    [
        "test_camcl.jl",
        "test_variable_steps.jl",
        "test_multispecies_hybrid.jl",
        "test_collisional_hybrid.jl",
        "test_collisional_checkpoint.jl",
        "test_collisional_cgl.jl",
        "test_electron_ion_thermal_exchange.jl",
        "test_electron_ion_drift_exchange.jl",
        "test_electron_ion_overlap.jl",
        "test_collisional_physics.jl",
        "test_ionizing_electrostatic.jl",
        "test_collisional_wrappers.jl",
        "test_multispecies_diagnostics.jl",
    ],
    ["test_step_clocks.jl", "test_shock.jl", "test_dimensions.jl"],
    ["test_io_hybrid_core.jl", "test_io_electrostatic.jl"],
    [
        "test_extensions.jl",
        "test_gpu_backend.jl",
        "test_backend_memory_status.jl",
        "test_metal_uniform_push.jl",
        "test_ngp_metal_boundaries.jl",
        "test_kdv.jl",
        "test_mixed.jl",
        "test_diagnostics.jl",
        "test_diag_phase6.jl",
        "test_diagnostic_reductions.jl",
        "test_physics2.jl",
        "test_particle_sort.jl",
        "test_smoothing.jl",
        "test_spacecraft.jl",
        "test_metadata.jl",
        "test_normalization.jl",
        "test_normalization_range.jl",
        "test_push_long.jl",
        "test_shock_sim.jl",
        "test_shock_sweep.jl",
        "test_shock_ramp.jl",
        "test_shock2d.jl",
        "test_shock3d.jl",
        "test_shock_cn.jl",
        "test_phase_final.jl",
        "test_shock_diag.jl",
        "test_shock_energy_flux.jl",
        "test_shock_total_flux.jl",
        "test_shock_injection.jl",
    ],
    [
        "test_instabilities.jl",
        "test_external_reference.jl",
        "test_fusion.jl",
        "test_amr.jl",
        "test_completeness.jl",
        "test_io_extra.jl",
        "test_shock_converge.jl",
        "test_threaded.jl",
        "test_budgets.jl",
        "test_resistive_dissipation_range.jl",
        "test_relativistic_energy_range.jl",
        "test_kinetic_energy_range.jl",
        "test_kinetic_energy_certificate.jl",
        "test_kinetic_energy_operations.jl",
        "test_repro.jl",
        "test_collisions.jl",
        "test_coulomb_weight_mean.jl",
        "test_coulomb_null_rotation.jl",
        "test_coulomb_angle_range.jl",
        "test_coulomb_finite_draw.jl",
        "test_coulomb_sampled_update.jl",
        "test_local_coulomb.jl",
        "test_local_coulomb_rates.jl",
        "test_local_coulomb_boundaries.jl",
        "test_local_coulomb_statistics.jl",
        "test_local_coulomb_thermal.jl",
        "test_local_coulomb_range.jl",
        "test_local_coulomb_resources.jl",
        "test_ionization_arithmetic.jl",
        "test_exact_square_root.jl",
        "test_inject.jl",
        "test_mpi.jl",
        "test_mpi_checkpoint.jl",
        "test_mpi_checkpoint_collections.jl",
        "test_moment_storage_mpi.jl",
        "test_multispecies_mpi.jl",
        "test_evolving_pressure_mpi.jl",
    ],
    [
        "test_espic.jl",
        "test_electrostatic_species.jl",
        "test_model_factor_admission.jl",
        "test_electrostatic_species_diversity.jl",
        "test_empic.jl",
        "test_empic_integer_fft.jl",
        "test_empic_species.jl",
        "test_empic_species_schedule.jl",
        "test_empic_persistent_schedule.jl",
        "test_empic_coupled_error_control.jl",
        "test_empic_controller_replay.jl",
        "test_empic1d_species.jl",
        "test_empic_relativistic_species.jl",
        "test_empic1d.jl",
        "test_bounded_maxwell.jl",
        "test_yee_pml.jl",
    ],
    [
        "test_yee_impact_longitudinal_pic.jl",
        "test_yee_absorbing_longitudinal_pic.jl",
        "test_sourced_yee.jl",
        "test_sourced_yee_modes.jl",
        "test_sourced_yee_additional.jl",
        "test_hybrid_field_energy_range.jl",
        "test_field_energy_accuracy.jl",
        "test_quadratic_energy_integration.jl",
        "test_cgl_quadratic_integration.jl",
        "test_isothermal_energy.jl",
        "test_isothermal_energy_keys.jl",
        "test_isothermal_logrange.jl",
        "test_isothermal_first_pass.jl",
        "test_isothermal_reuse.jl",
        "test_polytropic_pressure.jl",
        "test_polytropic_energy.jl",
        "test_jet.jl",
        "test_quality.jl",
    ],
    [
        "test_migration.jl",
        "test_migration_storage.jl",
        "test_migration_storage_mpi.jl",
        "test_periodic_migration.jl",
        "test_periodic_migration_mpi.jl",
        "test_particle_growth.jl",
        "test_ionization_growth_alias.jl",
        "test_pencil_decomposition.jl",
        "test_rank_classification.jl",
        "test_distributed_fft.jl",
        "test_deposit.jl",
        "test_ngp_boundaries.jl",
        "test_moment_storage.jl",
        "test_moment_normalization.jl",
        "test_empic_charge_combination.jl",
        "test_empic_charge_conservation.jl",
        "test_empic_nyquist_range.jl",
        "test_empic_legacy_current_mode.jl",
        "test_empic_current_combination.jl",
        "test_hybrid.jl",
        "test_ohm_scalar_range.jl",
        "test_original_ideal_faraday_range.jl",
        "test_evolving_pressure.jl",
        "test_evolving_pressure_accuracy.jl",
        "test_evolving_pressure_energy.jl",
        "test_evolving_pressure_io.jl",
        "test_transport_electrons.jl",
        "test_transport_electrons_io.jl",
        "test_electron_conduction.jl",
        "test_field_aligned_conduction.jl",
        "test_flux_limited_conduction.jl",
        "test_transport_hyperresistivity.jl",
        "test_transport_hyperresistive_range.jl",
        "test_transport_source_range.jl",
        "test_scalar_pressure_range.jl",
        "transport_hyperresistivity/edge_modes.jl",
        "test_cgl.jl",
    ],
    ["test_gathered_midpoint_storage.jl", "test_gathered_field_storage.jl"],
    [
        "test_io_electromagnetic.jl",
        "test_io_hall_mhd.jl",
        "test_io_collections.jl",
        "test_io_particle_storage.jl",
        "test_io_clock.jl",
        "test_adaptive_yee_open_migration.jl",
        "test_adaptive_yee_open_empic.jl",
        "test_adaptive_yee_walls.jl",
        "test_material_yee_pic.jl",
        "test_adaptive_maxwell.jl",
    ],
    [
        "test_io_configuration_ownership.jl",
        "test_io_publication.jl",
        "test_io_configuration_serialization.jl",
        "test_io_hybrid_factors.jl",
    ],
    [
        "test_yee_em_tangential_restitution.jl",
        "test_yee_cpml.jl",
        "test_shock_cn_fourier_cache.jl",
        "test_implicit_hybrid_subcycle.jl",
        "test_implicit_yee_cell_tiling.jl",
        "test_implicit_yee_nonuniform.jl",
        "test_implicit_yee_subcycles.jl",
        "test_implicit_yee_pec.jl",
        "test_toroidal_annulus_canonical_load.jl",
        "test_toroidal_annulus_walls.jl",
        "test_toroidal_annulus_inputs.jl",
        "test_slab_gyrokinetic_mirror_thermal_pairs.jl",
        "test_harmonic_adaptive_composite_electrostatic.jl",
        "test_adaptive_yee_heat_subcycling.jl",
        "test_electrostatic_kinetic_reference.jl",
        "test_empic_coupled_effectivity.jl",
        "test_collisional_empic_fixed_sources.jl",
        "test_open_hall_limited_heat.jl",
        "test_open_hall_boundaries.jl",
        "test_ionizing_maxwellian_bath.jl",
        "test_ionizing_neutral_stock_growth.jl",
        "test_ionizing_targets.jl",
        "test_collisional_hybrid_two_sided.jl",
        "test_raycon_annulus_power_envelope.jl",
        "test_counter_rng.jl",
        "test_yee_fluid_saturated_conduction.jl",
        "test_yee_cold_face_donor.jl",
        "test_quasineutral_friction.jl",
        "test_metal_hybrid_resistive.jl",
        "test_yee_reflecting_layer_em_pic.jl",
        "test_yee_open_em_pic.jl",
        "test_yee_relativistic_capture.jl",
        "test_empic_variants.jl",
        "test_evolving_gyrotropic.jl",
        "test_toroidal_guiding_centre.jl",
        "test_electron_transfer_models.jl",
        "test_adaptive_hybrid_models.jl",
    ],
]
# Preserve the unsharded include order when running all tests.
const HPIC_TEST_ORDER = (1, 13, 2, 12, 3, 4, 5, 6, 7, 14, 15, 8, 9, 10, 11, 16)
@assert sort!(collect(HPIC_TEST_ORDER)) == eachindex(HPIC_TEST_GROUPS)
@assert allunique(vcat(HPIC_TEST_GROUPS...))

function _hpic_selected_groups()
    selected = get(ENV, "HPIC_TEST_GROUP", "all")
    selected == "all" && return HPIC_TEST_ORDER
    group = tryparse(Int, selected)
    group !== nothing && 1 <= group <= length(HPIC_TEST_GROUPS) && return (group,)
    error(
        "HPIC_TEST_GROUP must be \"all\" or an integer in 1..$(length(HPIC_TEST_GROUPS)); got $(repr(selected))",
    )
end

@testset ReportedTestSet failfast = ON_RANKS "HybridPlasmaPIC" begin
    if haskey(ENV, "HPIC_TEST_GROUP") # The files that are not converted yet.
        for group in _hpic_selected_groups(), file in filter(is_present, HPIC_TEST_GROUPS[group])
            @testset "$file" begin
                include(file)
            end
        end
    elseif !isempty(ARGS) && startswith(first(ARGS), "test_distributed_models")
        # The old rank programs take options, as in `test_distributed_models_extended.jl other`.
        report, program = joinpath(@__DIR__, "support", "testset_report.jl"), abspath(ARGS[1])
        julia = `$(Base.julia_cmd()) --project=$(Base.active_project())`
        run(
            `$(MPI.mpiexec()) -n $(get(ENV, "HPIC_MPI_RANKS", "4")) $julia $report $program $(ARGS[2:end])`,
        )
    else
        files = selected_files()
        parallel = ON_RANKS ? String[] : filter(startswith("mpi/"), files)
        for file in setdiff(files, parallel)
            @testset "$file" begin
                run_file(file)
            end
        end
        isempty(parallel) || @testset "mpi" begin
            @test success(run(ignorestatus(launch_ranks(parallel))))
        end
    end
end

if !ON_RANKS && haskey(ENV, "HPIC_SEEDED_FAULTS")
    include("../tools/seeded_faults.jl")
    if all(startswith("mpi/"), selected_files())
        import PencilArrays, PencilFFTs # The faults can be in their extension.
        launch = launch_ranks(selected_files(); options = `--code-coverage=none`)
        SeededFaults.main_on_ranks(launch, split(ENV["HPIC_SEEDED_FAULTS"]))
    else
        SeededFaults.main(run_file, selected_files(), split(ENV["HPIC_SEEDED_FAULTS"]))
    end
end
