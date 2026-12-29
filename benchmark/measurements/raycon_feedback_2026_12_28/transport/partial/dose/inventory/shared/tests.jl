using Test
@assert !haskey(ENV, "PMI_RANK")
ENV["HPIC_TEST_PROCESSES"] = "1"
append!(
    ARGS,
    [
        "raycon/",
        "electrons/annulus_rf_heating",
        "models/toroidal_annulus_ion_rf",
        "models/toroidal_annulus_hybrid",
        "models/toroidal_annulus_walls",
    ],
)
include(joinpath(pwd(), "test", "runtests.jl"))
@testset "Combined oblique stencils bound all nonnegative volume averages" begin
    # Exact reference for all cells as point masses. A linear functional
    # on the simplex attains its maximum at one of these vertices.
    Q253 = Rational{BigInt}
    volumes = reshape(Q253.(BigInt[1, 11, 17, 13, 5, 7]), 2, 3)
    cells = collect(vec(CartesianIndices(volumes)))
    for sectors in (1, 3, 7), count in (2, 3, 12), shift = 0:11
        W = map(
            (k, j) -> Q253(mod(shift + j^2 + 5k + 2k * j, 17)),
            repeat(1:count, 1, 6),
            repeat((1:6)', count, 1),
        )
        for k in axes(W, 1)
            W[k, :] ./= sum(W[k, :])
        end
        rows = [[cells[j] => W[k, j] for j in axes(W, 2) if !iszero(W[k, j])] for k in axes(W, 1)]
        actual = HybridPlasmaPIC._tah_rf_summed_peak(rows, volumes, sectors)
        support = [sum(W[:, j]) / (sectors * volumes[j]) for j in eachindex(cells)]
        @test actual == maximum(support)
        @test actual == HybridPlasmaPIC._tah_rf_summed_peak(reverse(rows), volumes, sectors)
        @test 2actual == HybridPlasmaPIC._tah_rf_summed_peak(vcat(rows, rows), volumes, sectors)
    end
end
@show Int(Sys.maxrss())
