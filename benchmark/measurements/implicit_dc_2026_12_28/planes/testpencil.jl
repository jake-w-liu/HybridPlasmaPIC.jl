include("pencil.jl")
include(joinpath(pwd(), "test/support/implicit_em.jl"))
@testset "projection planes, current, exact DC" begin
    for T in (Float32, Float64), layout in unique([(1, nranks), (nranks, 1)])
        g = distributed_fourier_grid(DC_CELLS, T.(DC_CELLS); process_grid = layout)
        build(ps; kwargs...) = distributed_implicit_empic(g, ps; kwargs...)
        function paint!(dest, data)
            a = PencilArrays.global_view(dest)
            for I in CartesianIndices(a)
                a[I] = data[I]
            end
            return dest
        end
        check_projection_dc(T, build, rank+1:nranks:prod(DC_CELLS), paint!)
        check_projection_planes(T, build, rank+1:nranks:prod(DC_CELLS), paint!)
    end
end
