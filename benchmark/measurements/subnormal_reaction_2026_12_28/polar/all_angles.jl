using Test, HybridPlasmaPIC, Random, LinearAlgebra, FFTW
const H = HybridPlasmaPIC
FFTW.set_num_threads(1)
@show VERSION Threads.nthreads() BLAS.get_num_threads() FFTW.get_num_threads() pathof(H)
@assert VERSION == v"1.13.5" &&
        Threads.nthreads() == BLAS.get_num_threads() == FFTW.get_num_threads() == 1
@assert startswith(pathof(H), pwd())
const before_path = joinpath(@__DIR__, "base/src/particles/collisions.jl")
before_text = replace(read(before_path, String), "\r\n" => "\n")
function between(a, b)
    m = findfirst(a, before_text)
    n = findnext(b, before_text, last(m))
    before_text[first(m):prevind(before_text, first(n))]
end
sections = [
    between(
        "@inline function _collision_probability(rate::T, speed::T, dt::T)",
        "@inline function _convex_weighted_mean",
    ),
    between(
        "@inline function _collision_probability(rate::T, speed::T, dt::T, v)",
        "# A density times area",
    ),
    between(
        "function collide_neutral_mcc!(",
        "# ---------------------------------------------------------------- electron-impact ionization",
    ),
]
for body in sections
    previous = replace(
        body,
        "_collision_probability(" => "_audit125_previous_probability(",
        "_neutral_mcc_apply!" => "_audit125_previous_apply!",
        "collide_neutral_mcc!" => "_audit125_previous!",
    )
    Core.eval(H, Meta.parseall(previous))
end
function batch(f::F, p, ws, seed, initial, h, r) where {F}
    for c = 1:3
        p.v[c] .= initial[c]
    end
    rng = Xoshiro(seed)
    f(p, h; nσ = r, m_n = 4, T_n = 0, rng, work = ws)
    return rng
end
function analytic(p0, p1, kind, T, v, h, r, seed)
    isequal(p0.v, p1.v) && return 0
    rng = Xoshiro(seed)
    changed = 0
    for j in eachindex(p0.weight)
        ntuple(_ -> randn(rng, T), 3)
        rand(rng, T) < H._audit125_previous_probability(r, hypot(v...), h, v) || continue
        z = 2rand(rng, T) - 1
        turn = rand(rng, T)
        a = map(x -> x[j], p0.v)
        b = map(x -> x[j], p1.v)
        isequal(a, b) && continue
        @test 1 - z * z < T(1 / 16384)
        sy, cx = sincospi(2big(turn))
        f = sqrt(1 - big(z)^2)
        n = (f * cx, f * sy, big(z))
        truth = big.(v) ./ 5 .+ (4 * sqrt(sum(abs2, big.(v))) / 5) .* n
        if kind == :ordinary
            old_error = maximum(abs, big.(a) .- truth)
            new_error = maximum(abs, big.(b) .- truth)
            @test new_error <= 64eps(T) * maximum(abs, truth)
            err_before = big.(a) .- truth
            err_after = big.(b) .- truth
            idx = findall(x -> x != 0, a .- b)
            magnitude_ratio = sqrt(sum(abs2, err_after) / sum(abs2, err_before))
            @test isequal(a[3], b[3])
            @test new_error <= old_error
            @test magnitude_ratio < 1
            @test sqrt(sum(abs2, collect(err_after)[idx])) <
                  sqrt(sum(abs2, collect(err_before)[idx]))
            println((;
                idx,
                a,
                b,
                before = Float64.(err_before),
                after = Float64.(err_after),
                l2 = Float64(magnitude_ratio),
            ))
            println((; kind, T, seed, j, z, turn, ratio = Float64(new_error / old_error)))
        else
            @test T.(truth) == b
        end
        changed += 1
    end
    changed
end
function paired(T, kind; n = 16384, nrep = 13)
    q = nextfloat(zero(T))
    v, h, r = if kind == :ordinary
        (T(4), zero(T), zero(T)), T(0.5), T(5 / 16)
    elseif kind == :saturated
        (4q, zero(T), zero(T)), T(64) / eps(T), inv(floatmin(T))
    elseif kind == :partial
        (q, -2q, 3q), T(0.25) / eps(T), inv(floatmin(T))
    elseif kind == :subrate
        (T(5 / 8), zero(T), zero(T)), T(0.75), q
    else
        (T(5 / 8), zero(T), zero(T)), T(0.8), q
    end
    a = ParticleSet{1,T}(n; q = -1, m = 1)
    b = deepcopy(a)
    ws = ntuple(_ -> zeros(T, n), 3)
    prev(k) = batch(H._audit125_previous!, a, ws, k, v, h, r)
    curr(k) = batch(collide_neutral_mcc!, b, ws, k, v, h, r)
    @test prev(33) == curr(33)
    changes = analytic(a, b, kind, T, v, h, r, 33)
    results = NTuple{4,Float64}[]
    for i = 1:nrep
        if isodd(i)
            x = @timed prev(200 + i)
            y = @timed curr(200 + i)
        else
            y = @timed curr(200 + i)
            x = @timed prev(200 + i)
        end
        @test x.value == y.value
        changes += analytic(a, b, kind, T, v, h, r, 200 + i)
        push!(results, (1e3x.time, 1e3y.time, x.bytes, y.bytes))
    end
    med(k) = sort(getindex.(results, k))[nrep÷2+1]
    println((;
        T,
        kind,
        n,
        nrep,
        changes,
        ms = (med(1), med(2)),
        bytes = (med(3), med(4)),
        gain = med(1) / med(2),
        checksum = map(v -> sum(Float64, v), a.v),
    ))
    flush(stdout)
end
function exactstress(T; n = 12000)
    q = nextfloat(zero(T))
    rng = Xoshiro(514)
    yes = zero_depth = ordinary = saturate = 0
    for j = 1:n
        e = rand(rng, 0:precision(T)-3)
        v = ntuple(_ -> ldexp(q, e) * T(2rand(rng) - 1), 3)
        iszero(maximum(abs, v)) && continue
        r = ldexp(T(rand(rng) + 1), Base.exponent(floatmax(T)) - 2)
        h = ldexp(T(rand(rng) + 1), rand(rng, (-4-e:precision(T)+7-e)))
        j % 5 == 0 && (r = T(rand(rng) + 1))
        old = H._collision_exact_probability(v, r, h)
        p = H._collision_probability(r, hypot(v...), h, v)
        @test isequal(old, p)
        yes += 1
        zero_depth += iszero(p)
        saturate += isone(p)
        ordinary += 0 < p < 1
    end
    println((; T, n, yes, zero_depth, ordinary, saturate))
end
@testset "Paired calls and reference" begin
    for T in (Float32, Float64)
        paired(T, :ordinary)
        paired(T, :saturated)
        paired(T, :partial)
        paired(T, :subrate; n = 4096, nrep = 7)
        paired(T, :midpoint; n = 4096, nrep = 7)
        exactstress(T)





    end
end
@show Sys.maxrss()
