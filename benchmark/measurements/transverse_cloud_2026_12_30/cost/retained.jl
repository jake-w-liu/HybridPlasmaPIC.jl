# Public P23 regression probe. Requires Julia >= 1.13.
using HybridPlasmaPIC, Serialization, Test
VERSION >= v"1.13" || error("Use Julia 1.13 or newer")
Base.Experimental.@compiler_options optimize = 0 compile = min infer = false
torus(refs = ()) = CartesianAMRHierarchy((2, 2), (2.0, 2.0), refs; periodic = true)
function fresh(refs = ())
    cloud = YeeTriangularCloud(0.125)
    p = ParticleSet{2,Float64}(1; q = 0.0, m = 1.0)
    p.x[1][1], p.x[2][1], p.v[1][1] = 0.25, 0.375, 0.25
    species = [p]
    model = AdaptiveCompositeElectrostaticPIC(torus(refs), species; clouds = (cloud, cloud))
    return init!(model, species), species
end
function retarget(report, refs)
    values = map(fieldnames(typeof(report))) do name
        name == :before_refinements ? refs : getfield(report, name)
    end
    return typeof(report)(values...)
end
@testset "Remesh records keep the tree of the preceding physical step" begin
    mktempdir(@__DIR__) do dir
        old = ((0, (1, 1)),)
        other = ((0, (2, 2)),)
        st, particles = fresh(old)
        step!(st, particles, 1 / 16)
        regrid!(st, particles, torus())
        original = joinpath(dir, "clean.jls")
        damaged = joinpath(dir, "wrong-old-tree.jls")
        save_checkpoint(original, st, particles)
        payload = deserialize(original)
        report = payload.last_regrid_report
        @test report.regrid == 1 && report.step == payload.step
        @test payload.history.state.refinements == report.before_refinements == old
        @test report.before_dofs == length(torus(other).free) == 4
        @test report.before_leaves == length(torus(other).addresses) == 7
        changed = retarget(report, other)
        serialize(damaged, merge(payload, (last_regrid_report = changed,)))
        # Loading into a model on the proposed tree also covers the mesh fast path.
        for initial in ((), other)
            dest, observers = fresh(initial)
            @test_throws ArgumentError load_checkpoint!(dest, observers, damaged)
            @test iszero(dest.step) && iszero(dest.regrid_count)
            @test dest.mesh.refinements == initial && observers[1].x[1][1] == 0.25
            load_checkpoint!(dest, observers, original)
            @test dest.step == dest.regrid_count == 1
            @test dest.last_regrid_report.before_refinements == old
            step!(dest, observers, 1 / 16)
            dest.last_regrid_report = retarget(dest.last_regrid_report, other)
            @test_throws ArgumentError step!(dest, observers, 0)
        end
        # A second regrid at the same clock has a different immediate parent.
        regrid!(st, particles, torus(other))
        save_checkpoint(original, st, particles)
        @test st.regrid_count == 2 && st.last_regrid_report.before_refinements == ()
    end
end
