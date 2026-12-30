# Run first with fc8c71e8 (Krylov 0.10.14) and arguments "write <new folder>".
# Run next with candidate and "read <same folder>", on the same Julia 1.13.x.
using HybridPlasmaPIC, Serialization, Test
using LinearAlgebra
VERSION >= v"1.13" || error("Use Julia 1.13 or newer")
BLAS.set_num_threads(1)
Base.Experimental.@compiler_options optimize = 0 compile = min infer = false
function setup(charged)
    mesh = CartesianAMRHierarchy((2, 2), (2.0, 2.0))
    cloud = YeeTriangularCloud(0.125)
    p = ParticleSet{2,Float64}(Int(charged); m = 1.0, q = 1.0)
    if charged
        p.x[1][1], p.x[2][1], p.weight[1] = 0.5, 0.5, 1.0
    end
    species = [p]
    st = AdaptiveCompositeElectrostaticPIC(mesh, species; clouds = (cloud, cloud))
    return init!(st, species), species
end
mode, folder = ARGS
@assert mode in ("write", "read")
mode == "write" && mkdir(folder)
@show VERSION pathof(HybridPlasmaPIC)
@testset "Grounded regrid from an earlier writer" begin
    for charged in (false, true)
        @testset "charged=$charged" begin
            path = joinpath(folder, string(charged) * ".jls")
            st, species = setup(charged)
            fine = CartesianAMRHierarchy((2, 2), (2.0, 2.0), ((0, (1, 1)),))
            regrid!(st, species, fine)
            ref, others = setup(charged)
            @test st.regrid_count == 1
            mode == "write" && save_checkpoint(path, st, species)
            saved = deserialize(path)
            report = saved.current.last_solve_report
            @test saved.schema_version == 19
            @show report.status report.iterations report.max_residual
            witness = saved.regrid_witness.before.last_solve_report
            @show witness.status witness.iterations witness.max_residual
            @test st.phi == saved.current.phi
            @test load_checkpoint!(ref, others, path) === ref
            @test st.mesh.refinements == ref.mesh.refinements && st.phi == ref.phi
            step!(st, species, 1 / 16)
            step!(ref, others, 1 / 16)
            @test st.phi == ref.phi
            @test species[1].x == others[1].x && species[1].v == others[1].v
        end
    end
end
