include("oracle.jl")
function loop(f, n)
    s = 0.0
    for _ = 1:n
        s += Float64(f())
    end
    s
end
function benchmark(name, f, n)
    loop(f, 5)
    GC.gc(true)
    yield()
    GC.gc(true)
    yield()
    GC.gc(true)
    live = Base.gc_live_bytes()
    data = [@timed(loop(f, n)) for _ = 1:5]
    GC.gc(true)
    yield()
    GC.gc(true)
    yield()
    GC.gc(true)
    fresh = Base.gc_live_bytes()
    println(
        name,
        " n=",
        n,
        " passes=5 median ns/call=",
        round(sort([1e9 * d.time / n for d in data])[3], digits = 1),
        " bytes/call=",
        sort([d.bytes / n for d in data])[3],
        " live difference after three GCs (bytes)=",
        fresh - live,
        " compiler seconds=",
        sum(d.compile_time for d in data),
    )
end
function resources(::Type{T}) where {T}
    aa, bb, cc = Q(-5, 7), Q(3, 4), Q(2, 3)
    benchmark(
        "$T ordinary affine root",
        () -> H._round_inverse_root_sum(T, aa, bb, cc, "bench"),
        5000,
    )
    depth = T === Float32 ? 139 : 1068
    a, b, c = Q(1), Q(-1), Q(1) + pow2(-depth)
    benchmark(
        "$T cancellation affine root",
        () -> H._round_inverse_root_sum(T, a, b, c, "bench"),
        3000,
    )
    v, u = (-one(T), zero(T), zero(T)), ntuple(_ -> zero(T), 3)
    turn = ldexp(one(T), -100)
    direction = (cospi(2turn), sinpi(2turn), zero(T))
    benchmark(
        "$T exact oblique scatter",
        () -> H._neutral_exact_scatter(v, u, direction, turn, one(T), one(T))[1],
        750,
    )
    n = 32768
    gas = Xoshiro(186)
    p = ParticleSet{1,T}(n; q = 1, m = 1)
    p.weight .= one(T)
    for v in p.v
        v .= randn(gas, T, n)
    end
    work = map(similar, p.v)
    function scatter()
        collide_neutral_mcc!(p, T(0.5); nσ = 1, T_n = 1, rng = gas, work)
        return p.v[1][1]
    end
    benchmark("$T MCC 32768 supplied workspace", scatter, 10)
    arr = copy(p.weight)
    arr[1] = nextfloat(zero(T))
    benchmark("$T exact sum 32768 one subnormal", () -> Float64(H._exact_float_sum(arr)), 10)
    set_zero_subnormals(true)
    try
        benchmark("$T exact sum 32768, FTZ enabled", () -> Float64(H._exact_float_sum(arr)), 10)
    finally
        set_zero_subnormals(false)
    end
    return nothing
end
for T in (Float32, Float64)
    resources(T)
end
println("Peak process working set (bytes)=", Sys.maxrss())
@testset "Exponential scale remains outside exact rational" begin
    for T in (Float16, Float32, Float64)
        @test H._from_exact(T, Q(-3, 5), Int128(-2)^70) == -Inf # even power
        @test H._from_exact(T, Q(-3, 5), -Int128(2)^70) === -zero(T)
        @test H._sqrt_from_exact(T, Q(7, 3), Int128(2)^70, RoundToZero, true) === -floatmax(T)
    end
end
