module TPSPreparedWaveTest
using Test
include(joinpath(@__DIR__, "../benchmark/tps_papers/prepared_wave/seed.jl"))
@testset "tps_prepared_wave common phase-space seed and trust boundary" begin
    v = collect(range(-3.0, 3.0; length = 513))
    dv = (last(v) - first(v)) / (length(v) - 1)
    a = exp.(-v .^ 2)
    b = exp.(-2 .* (v .- 0.4) .^ 2)
    n = ComplexF64[3e-8+2e-8im, -4e-8im]
    p = ComplexF64[-2e-7im, 3e-7+9e-8im]
    g, bounds = affine_modes(v, a, b, n, p)
    @test dv * vec(sum(g; dims = 1)) ≈ n atol = 1e-20
    @test dv * vec(transpose(v) * g) ≈ p atol = 1e-20
    @test min(bounds...) >= 0 && g == first(affine_modes(v, b, a, n, p))
    @test maximum(abs, g - first(affine_modes(v, a, a, n, p))) > 1e-8
    phase = 0.83
    paper = conj.(g)
    @test 2real.(g * cis.(phase .* (1:2))) ≈ 2real.(paper * cis.(-phase .* (1:2)))
    @test minimum(a + 2real.(g * cis.(phase .* (1:2)))) >= minimum(bounds)
    @test_throws "all-phase" affine_modes(v, a, b, n .* 1e8, p .* 1e8)
    @test_throws "no common" affine_modes(v, a, zero(b), n, p)
    mktempdir() do path
        f = joinpath(path, "r.toml")
        hash = wsave(f, Dict("branch" => "history"))
        @test wdoc(f, hash)["branch"] == "history"
        open(io -> println(io, "# same decoded metadata, different bytes"), f, "a")
        @test_throws "SHA-256 mismatch" wdoc(f, hash)
        @test_throws "expected history or reset" read_pair(path, hash, "retained")
        @test_throws "refusing output" woutside(joinpath(path, "oops"), path)
    end
end
end
