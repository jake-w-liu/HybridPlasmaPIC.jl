# A single free grounded basis. The scaled matrix and Jacobi operator are
# exactly 1. A positive, finite, representable source converges in one
# iteration. No writer can produce the two-iteration receipt below.
using HybridPlasmaPIC, Serialization, Test
VERSION >= v"1.13" || error("Use Julia 1.13 or newer")
Base.Experimental.@compiler_options optimize = 0 compile = min infer = false
function origin()
    ps = ParticleSet{2,Float64}(1)
    ps.x[1][1], ps.x[2][1], ps.weight[1] = 0.5, 0.5, 1.0
    mesh = CartesianAMRHierarchy((2, 2), (2.0, 2.0))
    clouds = YeeTriangularCloud.((1 / 8, 1 / 8))
    species = [ps]
    st = AdaptiveCompositeElectrostaticPIC(mesh, species; clouds)
    return init!(st, species), species
end
function edited(payload, status)
    r = payload.current.last_solve_report
    bad = typeof(r)(2, status, r.solved, r.max_residual, r.source_norm, r.tolerance, r.scale)
    return merge(payload, (current = merge(payload.current, (last_solve_report = bad,)),))
end
@testset "A unit Jacobi solve cannot report two iterations" begin
    mktempdir(@__DIR__) do folder
        st, species = origin()
        original = joinpath(folder, "clean.jls")
        damaged = joinpath(folder, "impossible-count.jls")
        save_checkpoint(original, st, species)
        record = deserialize(original)
        r = record.current.last_solve_report
        @test record.schema_version == 1
        @test st.phi == [3 / 32] && r.source_norm == 1 // 4 && r.scale == 8 // 3
        @test r.iterations == 1 && r.max_residual == 0
        for text in (r.status, "maximum number of iterations exceeded")
            serialize(damaged, edited(record, text))
            step!(st, species, 1 / 16)
            @test_throws ArgumentError load_checkpoint!(st, species, damaged)
            @test st.step == 1
            load_checkpoint!(st, species, original)
            @test st.step == 0
        end
    end
end
