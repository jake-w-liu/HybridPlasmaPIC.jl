# No changes to the trajectories or their rate tests. For the difference
# of two complete velocity vectors, D = E + I, where E is the corresponding
# electron-only difference and I is the difference of the two ion responses
# after removing electron-only velocities. Bound the endpoint rate for every
# possible relative direction. Use 1e-6 relative padding on each reported
# norm, and test the original 1.3 upper rate exactly as ratio^5 > 2^13.
using Test, LinearAlgebra
@assert VERSION == v"1.13.5" && Threads.nthreads() == BLAS.get_num_threads() == 1
@show VERSION Threads.nthreads() BLAS.get_num_threads()
const Q = Rational{BigInt}
const lines = readlines(joinpath(@__DIR__, "norms.txt"))
function norms(species, kind)
    row = only(filter(s -> startswith(s, "(field = :$species, kind = :$kind, delta = ("), lines))
    vals = split(only(match(r"delta = \(([^)]+)\)", row).captures), ",")
    return Q.(parse.(Float64, strip.(vals)))
end
@testset "Fixed-grid triangle bounds" begin
    for species in (:hevel, :dvel)
        total = norms(species, :full)
        e = norms(species, :electrons)
        i = norms(species, :combined_minus_electrons)
        pad = 1 // 1000000
        low = abs.(e .- i) .- pad .* (e .+ i)
        high = (1 + pad) .* (e .+ i)
        @test all(low .<= total .<= high)
        @test all(>(0), low)
        q = low[1] / high[3]
        @test q^5 > 2^13
        @test total[1] / total[3] >= q
        @test 0.7 <= log2(Float64(i[1] / i[3])) / 2 <= 1.3
        println((;
            species,
            minimum_ratio = Float64(q),
            minimum_order = log2(Float64(q)) / 2,
            observed_order = log2(Float64(total[1] / total[3])) / 2,
            isolated_order = log2(Float64(i[1] / i[3])) / 2,
        ))
    end
end
