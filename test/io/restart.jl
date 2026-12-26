# Archives of a run with its description, and samples of the particles. The restart from an
# archive is part of the tests of each model.
using HybridPlasmaPIC, Test, Main.TestSupport
using Serialization

@testset "An archive holds the checkpoint of the run and its description" begin
    in_directory() do directory
        path, checkpoint = joinpath(directory, "archive"), joinpath(directory, "checkpoint")
        grid = FourierGrid((3,), (1.0,))
        fluid = HallMHDState(grid, HallMHDModel(IsothermalElectrons(0.5)))
        fill!(fluid.fields.n, 1)
        given = (
            normalization = "SI",
            filter_desc = "none",
            boundary_desc = "open",
            diagnostic_desc = "energy",
            rank_layout = "mpi;ranks=4",
        )
        @test archive_run(path, fluid; rng_seed = 7, given...) == path
        save_checkpoint(checkpoint, fluid)
        meta, state = load_archive(path)
        @test isequal(state, deserialize(checkpoint))
        @test meta.rng_seed == 7
        @test meta.backend == "CPU"
        @test_throws MethodError archive_run(path, fluid; rng_seed = 7, backend = "CUDA")
        @test all(getfield(meta, name) == value for (name, value) in pairs(given))
        archive_run(path, fluid; rng_seed = 7)
        (; meta) = load_archive(path)
        @test (meta.normalization, meta.boundary_desc) == ("Omega_ci", "periodic")
        @test meta.filter_desc == meta.diagnostic_desc == ""
        # A damaged run does not replace its archive.
        fluid.time[] = -1
        @test_throws "non-negative" archive_run(path, fluid; rng_seed = 7)
        @test isequal(load_archive(path).state, state)
    end
end

@testset "A sample copies every n-th particle" begin
    particles = ParticleSet{2,Float32}(10)
    components = (particles.x..., particles.v...)
    foreach((c, a) -> a .= c .+ (1:10) ./ 100, 1:5, components)
    sample = sample_particles(particles, 4)
    @test sample.index == [1, 5, 9]
    @test (sample.x..., sample.v...) == map(a -> a[[1, 5, 9]], components)
    sample.x[1][1] = 0
    @test particles.x[1][1] != 0
    @test sample_particles(particles, 1).index == 1:10
    @test_throws "stride must be ≥ 1" sample_particles(particles, 0)
end
