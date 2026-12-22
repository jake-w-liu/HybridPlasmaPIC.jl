# Random streams of the ranks, names of the particles and the record of their history.
using HybridPlasmaPIC, Random, Test, Main.TestSupport
# The code of this file runs too rarely to be worth optimizing.
Base.Experimental.@compiler_options optimize = 0 compile = min infer = false

@testset "Every rank and every stream has its own seed" begin
    layout(n = (2, 3), periodic = (true, false)) = LogicalRankLayout(n; periodic)
    seeds = [rank_seed(1234, layout(), r; stream) for r = 1:6, stream = 0:1]
    others = (
        rank_seed(1235, layout(), 1),
        rank_seed(1234, layout((3, 2)), 1),
        rank_seed(1234, layout((2, 3), (true, true)), 1),
        rank_seed(1234, LogicalRankLayout((2,)), 1),
    )
    @test allunique([vec(seeds); others...])
    # A program in another language gave this number, which old runs need to be repeated.
    @test rank_seed(1234, layout(), 4; stream = 1) === seeds[4, 2] === 0x1802e9c9e83f1f6a
    @test rand(rank_rng(1234, layout(), 4; stream = 1), 4) == rand(MersenneTwister(seeds[4, 2]), 4)
    check_inputs(
        "base_seed must be nonnegative" => () -> rank_seed(-1, layout(), 1),
        "stream must be nonnegative" => () -> rank_seed(1, layout(), 1; stream = -1),
        "stream must fit in UInt64" => () -> rank_seed(1, layout(), 1; stream = big(2)^64),
    )
end

@testset "A name holds the species and the global number" begin
    @test global_particle_id(42; species = 3) === UInt64(3) << 48 | UInt64(42)
    @test global_particle_id(2^48 - 1; species = 2^16 - 1) === typemax(UInt64)
    ps = ParticleSet{2,Float64}(3)
    @test assign_global_particle_ids!(ps) === ps
    @test ps.id == 1:3
    assign_global_particle_ids!(ps, 4; species = 7)
    @test ps.id == [global_particle_id(i; species = 7) for i = 4:6]
    assign_global_particle_ids!(ps, [2, 8, 5]; species = 1)
    @test ps.id == [global_particle_id(i; species = 1) for i in (2, 8, 5)]
    names = copy(ps.id)
    check_inputs(
        "index must be >= 1" => () -> global_particle_id(0),
        "index must be <=" => () -> global_particle_id(2^48),
        "species must be nonnegative" => () -> global_particle_id(1; species = -1),
        "species must be <=" => () -> global_particle_id(1; species = 2^16),
        "particle ID range exceeds" => () -> assign_global_particle_ids!(ps, 2^48 - 2),
        "length must equal nparticles" => () -> assign_global_particle_ids!(ps, [1, 2]),
        "index must be >= 1" => () -> assign_global_particle_ids!(ps, [1, 0, 2]),
    )
    @test ps.id == names
    @test isempty(assign_global_particle_ids!(ParticleSet{1,Float64}(0)).id)
end

@testset "The history of a particle is found by its name" begin
    log, ps = ParticleProvenanceLog(), ParticleSet{1,Float64}(2; m = 2.0)
    assign_global_particle_ids!(ps; species = 3)
    first_id, second_id = ps.id
    record_injection!(log, first_id, 0.5; source_region = 7, batch = 2)
    foreach(t -> record_crossing!(log, first_id, t), (2.0, 3.0, 1.0))
    record_reflection!(log, first_id, 1.5)
    foreach(c -> ps.v[c] .= (c, 0), 1:3)
    record_max_kinetic_energy!(log, ps, 1.0)
    # The markers trade their places, and both lose energy or gain it.
    reverse!(ps.id)
    foreach(c -> ps.v[c] .= (c == 1 ? 4 : 0, c == 2 ? 1 : 0), 1:3)
    record_max_kinetic_energy!(log, ps, 2.0)
    @test provenance_summary(log, first_id) === (;
        id = first_id,
        species = UInt64(3),
        injection_time = 0.5,
        source_region = 7.0,
        injection_batch = 2.0,
        crossing_count = 3,
        first_crossing_time = 1.0,
        last_crossing_time = 3.0,
        reflection_flag = true,
        max_kinetic_energy = 14.0,
    )
    all_of_them = provenance_summary(log)
    @test Set(keys(all_of_them)) == Set(ps.id)
    second = all_of_them[second_id]
    @test (second.crossing_count, second.reflection_flag) == (0, false)
    @test isnan(second.injection_time) && isnan(second.first_crossing_time)
    @test second.max_kinetic_energy == 16
end
