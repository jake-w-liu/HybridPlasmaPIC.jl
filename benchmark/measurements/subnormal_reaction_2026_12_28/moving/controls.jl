include("startup.jl")
using Random, Test, SHA
function warm(T; seed)
    n = 65536
    rng = Xoshiro(seed + 35)
    p = ParticleSet{1,T}(n; q = -1, m = 1)
    p.weight .= 1
    init = ntuple(_ -> randn(rng, T, n), 3)
    work = ntuple(_ -> zeros(T, n), 3)
    gas = Xoshiro(seed)
    function run()
        return collide_neutral_mcc!(
            p,
            T(1 / 8);
            nσ = T(1.25),
            m_n = T(4),
            T_n = T(0.4),
            u_n = (T(0.3), T(-0.2), T(0.1)),
            rng,
            work,
        )
    end
    function prepare()
        copy!(rng, gas)
        foreach(copyto!, p.v, init)
    end
    prepare()
    run()
    prepare()
    alloc = @allocated run()
    next = rand(rng, UInt64)
    sha = bytes2hex(sha256(reinterpret(UInt8, vcat(p.v...))))
    times = map(1:21) do _
        prepare()
        @elapsed run()
    end
    @show T n seed alloc next sha sort(times)[11] * 1000
end
function cold(T)
    n = 65536
    # Equal energies of an elastic collision distribute with isotropic
    # direction cosines; relative speed is 2. Density-area = 3/4 and dt=1/4.
    r = Xoshiro(552628)
    p = ParticleSet{1,T}(n; q = -1, m = 1)
    p.weight .= 1
    p.v[2] .= 2
    collide_neutral_mcc!(p, T(0.25); nσ = T(0.75), m_n = T(3), T_n = 0, rng = r)
    v = map(a -> Float64.(a), p.v)
    hit = findall(!=(0.0), v[1])
    nh = length(hit)
    P = -expm1(-3 / 8)
    zgate = (nh - n * P) / sqrt(n * P * (1 - P))
    direction = (v[1][hit] ./ 1.5, (v[2][hit] .- 0.5) ./ 1.5, v[3][hit] ./ 1.5)
    means = map(a -> sum(a) * sqrt(3 / nh), direction)
    second = map(a -> (sum(abs2, a) - nh / 3) / sqrt(4nh / 45), direction)
    cross = ntuple(j -> sum(direction[j] .* direction[mod1(j + 1, 3)]) * 3 / sqrt(nh), 3)
    sphere = maximum(abs, sum(a -> a .^ 2, direction) .- 1) / eps(T)
    # Conditional speed^2/2 = 5/4+3/4*direction_y, unconditional no-hit gives 2.
    K = sum(a -> sum(abs2, a), v) / (2n)
    zenergy = (K - (2 - 3P / 4)) / sqrt((P * (9 / 16) / 3 + P * (1 - P) * (9 / 16)) / n)
    @show T n nh zgate means second cross sphere K zenergy
    @test maximum(abs, (zgate, means..., second..., cross..., zenergy)) <= 4.5
    @test sphere <= 64
end
@testset "Scalar control" begin
    for T in (Float32, Float64)
        cold(T)
        for seed in (55441, 90213, 72902, 106037)
            warm(T; seed)
        end
    end
end
module ExistingWarm
include(
    joinpath(
        pwd(),
        "benchmark/measurements/subnormal_reaction_2026_12_28/relative/typical_after.jl",
    ),
)
end
@show Sys.maxrss()
