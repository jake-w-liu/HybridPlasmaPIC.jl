using HybridPlasmaPIC, FFTW, Random, Serialization, Test
include("../../../test/models/support/radiating_empic.jl")
include("../../source_restart.jl")
Threads.nthreads() == 1 || error("Use one Julia thread")
FFTW.set_num_threads(1)

function coupled_model(kind, stable)
    error_control = stable ? (; CONTROL..., source_projection = :stable_v1) : CONTROL
    if kind === :radiating
        return beam((; FULL_TIME..., error_control); receiver = (capacity = 1,))
    end
    species = [particles((0.1, 0.25, 0); q = -1), particles((0, -0.125, 0.1); q = 1, m = 4)]
    inner =
        EMPIC(grid(), species; c = 2, species_dt = [1 / 4, 1 / 4], event_budget = 16, error_control)
    model = CollisionalEMPICStepper(
        inner,
        species;
        dt = 1 / 16,
        rng = Xoshiro(5),
        coulomb_log = 1.5,
        epsilon0 = 1 / 4,
        weight_to_number = 1 / 4,
        collision_velocity_policy = :full_time_endpoint,
        split = kind,
    )
    return init!(model, species), species
end

function exercise(directory)
    path = joinpath(directory, "state")
    for kind in (:radiating, :field_then_coulomb, :coulomb_field_coulomb), stable in (false, true)
        run = coupled_model(kind, stable)
        step!(run..., 1 / 16)
        state = H._checkpoint_state(run...)
        outer = kind === :radiating ? state.schema_version : state.schema
        @test outer == (kind === :radiating ? 12 : kind === :field_then_coulomb ? 4 : 9)
        @test state.inner.schema_version == (stable ? 36 : 4)
        save_checkpoint(path, run...)
        archive_run(path * ".archive", run...; rng_seed = 5)
        step!(run..., 1 / 16)
        after = H._checkpoint_state(run...)
        for (load!, file) in ((load_checkpoint!, path), (load_archive!, path * ".archive"))
            loaded = coupled_model(kind, stable)
            load!(loaded..., file)
            @test same(state, H._checkpoint_state(loaded...))
            step!(loaded..., 1 / 16)
            @test same(after, H._checkpoint_state(loaded...))
            other = coupled_model(kind, !stable)
            before = H._checkpoint_state(other...)
            @test_throws ArgumentError load!(other..., file)
            @test same(before, H._checkpoint_state(other...))
        end
        println((; kind, stable, outer, inner = state.inner.schema_version))
    end
end
@testset "Nested full-time controller restart" begin
    mktempdir(exercise)
end
