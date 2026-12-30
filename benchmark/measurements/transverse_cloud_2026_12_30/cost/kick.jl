# Exercise the public raw-checkpoint API with exact, force-free motion.
using HybridPlasmaPIC, Serialization, Test
VERSION >= v"1.13" || error("Use Julia 1.13 or newer")
Base.Experimental.@compiler_options optimize = 0 compile = min infer = false
function pair(T)
    mesh = CartesianAMRHierarchy((2, 2), (T(2), T(2)); periodic = true)
    species = [ParticleSet{2,T}(1; q = T(q), m = T(1)) for q in (1, -1)]
    for ps in species
        ps.x[1][1], ps.x[2][1], ps.v[1][1], ps.weight[1] = T(1 / 4), T(3 / 8), T(1 / 4), T(1)
    end
    cloud = YeeTriangularCloud(T(1 / 8))
    st = AdaptiveCompositeElectrostaticPIC(mesh, species; clouds = (cloud, cloud))
    return init!(st, species), species
end
@testset "A final kick cannot reverse a particle in a zero electric field" begin
    mktempdir(@__DIR__) do dir
        for T in (Float64, Float32)
            st, species = pair(T)
            h = T(1 / 16)
            step!(st, species, h)
            original = joinpath(dir, "clean.jls")
            damaged = joinpath(dir, "velocity.jls")
            save_checkpoint(original, st, species)
            payload = deserialize(original)
            @test all(iszero, payload.current.phi)
            @test payload.current.transport.half_velocity[1][1][1] == T(1 / 4)
            @test payload.current.species[1].x[1][1] == T(17 / 64)
            @test payload.current.species[1].v[1][1] == T(1 / 4)
            payload.current.species[1].v[1][1] = T(-1 / 4)
            serialize(damaged, payload)
            dest, particles = pair(T)
            @test_throws ArgumentError load_checkpoint!(dest, particles, damaged)
            @test iszero(dest.step) && particles[1].v[1][1] == T(1 / 4)
            if !iszero(dest.step)
                step!(dest, particles, h)
                println((T, altered_position = particles[1].x[1][1], expected = T(18 / 64)))
            end
            load_checkpoint!(dest, particles, original)
            step!(dest, particles, h)
            @test particles[1].x[1][1] == particles[2].x[1][1] == T(18 / 64)
        end
    end
end
