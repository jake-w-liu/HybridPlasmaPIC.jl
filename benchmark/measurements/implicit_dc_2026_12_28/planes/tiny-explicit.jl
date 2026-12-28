module ScaleCheck
include("tiny.jl")
end

# The explicit pencil test fixture fixes four ranks, so exercise its
# unmodified public path here with an empty collection on one or two.
module ExplicitCheck
using HybridPlasmaPIC, Test
import MPI, PencilArrays, PencilFFTs
@testset "Explicit pencil compatibility" begin
    g = distributed_fourier_grid((5, 5, 3), (5.0, 5.0, 3.0))
    b = ntuple(_ -> distributed_field(g), 3)
    for k = 1:3
        fill!(parent(b[k]), k)
    end
    HybridPlasmaPIC.SpectralOperators.project_divfree!(b, g)
    @test all(k -> maximum(abs, parent(b[k]) .- k) <= 32eps(), 1:3)
    p = [ParticleSet{3,Float64}(0; q = -1, m = 1)]
    st = distributed_empic(g, p; grid_dc = :project, c = 2)
    fill!(parent(st.E[2]), 0.25)
    init_empic!(st, p)
    @test maximum(abs, parent(st.E[2]) .- 0.25) < 1e-14
    step_empic!(st, p, 1 / 64)
    @test all(a -> all(iszero, parent(a)), st.J)
    @test maximum(abs, parent(st.E[2]) .- 0.25) < 1e-14
end
end
