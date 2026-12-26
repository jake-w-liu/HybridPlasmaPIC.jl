using Test, Random, Statistics
module Previous
Base.include_string(
    @__MODULE__,
    read(`git show f46c43f3:src/initial_conditions/rankine_hugoniot_shock.jl`, String),
)
end
include(joinpath(pwd(), "src", "initial_conditions", "rankine_hugoniot_shock.jl"))
function slowref(up, γ)
    u = Previous.MHDState{BigFloat}(up.ρ, up.ux, up.uy, up.p, up.Bn, up.Bt)
    g = BigFloat(γ)
    μ = one(g)
    ff = Previous._energy_flux(u, g, μ)
    R(X) = Previous._energy_flux(Previous._downstream(u, X, μ), g, μ) - ff
    m2 = u.ρ * u.ux^2 / u.Bn^2
    δ = big"1e-50"
    # Isolate fast, reversed and gaslike branches independently on the
    # shock-frame energy jump, preserving 256 bits through the bisection.
    mid = (m2 + (g + 1) / (g - 1)) / 2
    intervals = [(one(g) + δ, m2 - δ), (m2 + δ, mid), (mid, (g + 1) / (g - 1))]
    sols = []
    for (x, y) in intervals
        @assert sign(R(x)) != sign(R(y)) (x, y, R(x), R(y))
        root = Previous._bisect_compression(R, x, y, R(x))
        push!(sols, (root, Previous._downstream(u, root, μ)))
    end
    return sols
end
function compare_ref(T)
    diffs = Float64[]
    fields = Float64[]
    for bt in (+1e-2, -1e-3, +1e-4, -1e-6, +1e-8, -1e-10, 1e-12),
        ux in (1.25, 1.5, 1.7),
        n in (-1, 1)

        γ = T(5 / 3)
        up = MHDState{T}(1, ux, -0.123, 0.01, n, bt)
        xs = rh_branches(up, γ)
        ref = slowref(up, γ)
        @test length(xs) == 3
        for (b, r) in zip(xs, ref)
            push!(diffs, Float64(abs(b.X - r[1]) / r[1] / eps(T)))
            for key in (:ρ, :ux, :uy, :p, :Bn, :Bt)
                reference = getfield(r[2], key)
                push!(
                    fields,
                    Float64(
                        abs(getfield(b.down, key) - reference) / max(1, abs(reference)) / eps(T),
                    ),
                )
            end
        end
    end
    @show T, length(diffs), maximum(diffs), maximum(fields)
    @test maximum(diffs) < 8
    @test maximum(fields) < 12
end
function stress(T)
    rng = MersenneTwister(33)
    vals = Float64[]
    allc = Dict(i => 0 for i = 0:3)
    for i = 1:10000
        a = rand(rng)
        b = 10.0^(-10 * rand(rng))
        p = 10.0^(-3 * rand(rng))
        v = rand(rng) - 0.5
        γ = T(rand(rng) + 1.1)
        up = MHDState{T}(1, 1, v, p, sqrt(a), b)
        xs = rh_branches(up, γ)
        x = rankine_hugoniot(up, γ)
        @assert isempty(xs) ? x.down == up : x.down == first(xs).down
        @assert issorted([b.X for b in xs])
        allc[length(xs)] += 1
        for y in xs
            q = maximum(y.residuals)
            push!(vals, q / eps(T))
        end
    end
    @show T, length(vals), quantile(vals, [0.1, 0.85, 0.95, 0.99, 1.0]), allc
    @test maximum(vals) < 32
end
function case25()
    for MA in (4, 6, 8, 10)
        current = rankine_hugoniot(MHDState{Float64}(1, MA, 0, 1, 0, 1), 5 / 3)
        old = Previous.rankine_hugoniot(Previous.MHDState{Float64}(1, MA, 0, 1, 0, 1), 5 / 3)
        @test current.X === old.X && current.residuals === old.residuals
        @test all(
            k -> getfield(current.down, k) === getfield(old.down, k),
            (:ρ, :ux, :uy, :p, :Bn, :Bt),
        )
        @show MA, old.X, current.X
    end
end
function perf(f, state, n)
    s = 0.0
    for i = 1:n
        r = f(state, 5 / 3)
        s += r.X
    end
    s
end
function bench()
    n = 2000
    for (bn, bt, p) in ((1.0, 1e-4, 0.01), (1.0, 0.0, 0.01), (0.0, 1.0, 1.0))
        old = Previous.MHDState(1.0, bn == 0.0 ? 6.0 : 1.5, 0.0, p, bn, bt)
        new = MHDState(1.0, old.ux, 0.0, p, bn, bt)
        for (name, f, arg) in
            ((:old, Previous.rankine_hugoniot, old), (:new, rankine_hugoniot, new))
            perf(f, arg, 10)
            runs = [@timed perf(f, arg, n) for _ = 1:5]
            @show bn,
            bt,
            name,
            1e6 * median(getfield.(runs, :time)) / n,
            runs[end].bytes / n,
            runs[end].value / n
        end
    end
end
@testset "independent" begin
    case25()
    for T in (Float32, Float64)
        compare_ref(T)
        stress(T)
    end
end
bench()
@show Float64.(first.(slowref(MHDState(1.0, 1.5, -0.2, 0.01, 1.0, 1e-4), 5 / 3)))
for T in (Float32, Float64)
    n = T === Float32 ? -22 : -159
    for j in (-12, -18, -20, n, n - 2)
        up = MHDState{T}(1, 1.5, 0, 0.01, 1, T(10)^j)
        out = rh_branches(up, 5 / 3)
        @show T, j, length(out), [maximum(b.residuals) for b in out]
    end
end
function extra()
    for T in (Float32, Float64)
        bits = T === Float32 ? (-60, -70, -100, -115, -120) : (-450, -500, -520, -700, -1000)
        for e in bits, s in (-1, 1)
            up = MHDState{T}(1, 1.5, -0.2, 0.01, 1, s * exp2(T(e)))
            xs = rh_branches(up, 5 / 3)
            @assert length(xs) == 3 && sign(xs[1].down.Bt) == s && sign(xs[2].down.Bt) == -s
            @assert all(x -> maximum(x.residuals) <= 32eps(T), xs)
        end
        println("underflow sweep OK ", T)
    end
end
extra()
using Random, Statistics

function check_regular(T, ns)
    rng = MersenneTwister(4)
    errs = Float64[]
    counts = NamedTuple[]
    mismatch = 0
    maxr = 0.0
    onecase = nothing
    for i = 1:ns
        ρ = T(rand(rng) * 2 + 0.2)
        u = T(rand(rng) * 2 + 0.2)
        v = T(rand(rng) - 0.5)
        μ = T(rand(rng) * 3 + 0.5)
        p = T(rand(rng) * 1.2)
        a = T(i % 2 == 1 ? 1 + rand(rng) * 3 : 0)
        b = T(10.0^(-5rand(rng)))
        γ = T(1.2 + rand(rng) * 0.8)
        up = MHDState{T}(ρ, u, v, p * ρ * u^2, sqrt(a * μ * ρ) * u, b * sqrt(μ * ρ) * u)
        out = rankine_hugoniot(up, γ; μ0 = μ)
        xs = rh_branches(up, γ; μ0 = μ)
        @assert (out.X > 1) == (!isempty(xs))
        @assert length(xs) < 2
        if out.X > 1
            dr = maximum(out.residuals) / eps(T)
            push!(errs, dr)
            m = abs(first(xs).X - out.X) / eps(T)
            if m > maxr
                maxr = m
                onecase = (up, γ, μ, out, xs)
            end
            m = abs(first(xs).X - out.X) / eps(T)
            mismatch += m > 256
        end
    end
    @show T, length(errs), quantile(errs, [0.95, 0.99, 1]), mismatch, maxr
end
check_regular(Float32, 5000)
check_regular(Float64, 5000)
