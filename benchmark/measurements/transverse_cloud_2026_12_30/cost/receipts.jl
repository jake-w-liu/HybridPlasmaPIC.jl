# Three independent damage probes on a neutral, empty 2D torus.
using HybridPlasmaPIC, Serialization, Test
VERSION >= v"1.13" || error("Use Julia 1.13 or newer")
Base.Experimental.@compiler_options optimize = 0 compile = min infer = false
function replace_field(item, name, val)
    values = map(fieldnames(typeof(item))) do field
        field == name ? val : getfield(item, field)
    end
    return typeof(item)(values...)
end
function start()
    mesh = CartesianAMRHierarchy((2, 2), (2.0, 2.0), ((0, (1, 1)),); periodic = true)
    species = [ParticleSet{2,Float64}(0)]
    cloud = YeeTriangularCloud(0.125)
    st = AdaptiveCompositeElectrostaticPIC(mesh, species; clouds = (cloud, cloud))
    return init!(st, species), species
end
@testset "A zero-source coarsening on a periodic box" begin
    mktempdir(@__DIR__) do dir
        st, particles = start()
        adapt!(st, particles; refine_threshold = 1.0, coarsen_threshold = 0.5, max_level = 1)
        step!(st, particles, 1 / 16)
        path = joinpath(dir, "save.jls")
        save_checkpoint(path, st, particles)
        state = deserialize(path)
        report, solve = state.last_regrid_report, state.current.last_solve_report
        @test report.before_refinements == ((0, (1, 1)),) && report.after_refinements == ()
        @test report.selection.max_level == 1
        @test solve.source_norm == solve.iterations == report.max_residual == 0
        altered = replace_field(solve, :iterations, 1)
        level = merge(report.selection, (max_level = 0,))
        gauge = merge(report.after_inventory, (gauge_residual = big(1) // big(1),))
        for (name, record) in (
            :iterations =>
                merge(state, (current = merge(state.current, (last_solve_report = altered,)),)),
            :level =>
                merge(state, (last_regrid_report = replace_field(report, :selection, level),)),
            :gauge => merge(
                state,
                (last_regrid_report = replace_field(report, :after_inventory, gauge),),
            ),
        )
            @testset "$name" begin
                dest, others = start()
                serialize(path, record)
                @test_throws ArgumentError load_checkpoint!(dest, others, path)
                @test iszero(dest.step) && iszero(dest.regrid_count)
            end
        end
    end
end
