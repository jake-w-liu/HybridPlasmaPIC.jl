using HybridPlasmaPIC, Test
import CUDA
CUDA.functional() || error("Physical NVIDIA device required")
CUDA.allowscalar(false)

dev(a::Array{T,D}) where {T,D} = CUDA.CuArray{T,D,CUDA.DeviceMemory}(a)
dev(ps::ParticleSet{D,T}) where {D,T} = ParticleSet{D,T}(
    map(dev, ps.x),
    map(dev, ps.v),
    dev(ps.weight),
    dev(ps.id),
    dev(ps.tag),
    ps.q,
    ps.m,
)
contents(ps, mid = ()) = map(Array, (ps.x..., ps.v..., ps.weight, ps.id, ps.tag, mid...))

# Solve the implicit magnetic midpoint equation with the exact inverse
# (I - [t]x + t t') / (1+t't). This avoids the two cross products of
# the native Boris implementation. All test coefficients are dyadic.
function velocity(v, e, b, h)
    w = v .+ h .* e
    t = h .* b
    s = sum(t .* t)
    a = 2sum(t .* w)
    return ntuple(3) do d
        j, k = mod1(d + 1, 3), mod1(d + 2, 3)
        ((1 - s) * w[d] + 2(w[j] * t[k] - w[k] * t[j]) + a * t[d]) / (1 + s) + h * e[d]
    end
end

function orbit(T, ::Val{D}, n) where {D}
    ps = ParticleSet{D,T}(n; q = -3, m = 2)
    row(c) = T[(mod(11p + 5c, 31) - 15) / 8 for p = 1:n]
    for (c, a) in enumerate((ps.x..., ps.v...))
        a .= row(c)
    end
    ea, ba = (T(0.5), T(-0.125), T(0.75)), (T(0.25), T(-1.5), T(0.5))
    eg, bg = ntuple(c -> row(6 + c), 3), ntuple(c -> row(10 + c), 3)
    dt = T(-0.125)
    Q = Rational{BigInt}
    h = Q(-3 // 4) * Q(dt)
    for gathered in (false, true)
        a = dev(ps)
        mid = map(similar, a.x)
        if gathered
            @test push_gathered!(a, map(dev, eg), map(dev, bg), dt; xmid = mid) === a
        else
            @test push_uniform!(a, ea, ba, dt) === a
        end
        x, v = map(Array, a.x), map(Array, a.v)
        middle = gathered ? map(Array, mid) : nothing
        worst = 0.0
        for p = 1:n
            e = gathered ? map(c -> c[p], eg) : ea
            b = gathered ? map(c -> c[p], bg) : ba
            start = map(c -> Q(c[p]), ps.v)
            expected = velocity(start, Q.(e), Q.(b), h)
            for c = 1:3
                worst = max(worst, abs(Float64(Q(v[c][p]) - expected[c])))
            end
            for d = 1:D
                @test x[d][p] == T(Q(ps.x[d][p]) + Q(dt) * Q(v[d][p]))
                if gathered
                    @test middle[d][p] == T(Q(ps.x[d][p]) + Q(dt) * Q(v[d][p]) / 2)
                end
            end
        end
        @test worst <= 12eps(T)
        @test Array(a.id) == ps.id && Array(a.tag) == ps.tag && Array(a.weight) == ps.weight
    end
end

@testset "Device Boris steps at launch boundaries $T $D" for T in (Float32, Float64), D = 1:3
    for n in (0, 1, 255, 256, 257, 513)
        orbit(T, Val(D), n)
    end
end

function image(x::T, a, b) where {T}
    Q = Rational{BigInt}
    y = T(Q(a) + mod(Q(x) - Q(a), Q(b) - Q(a)))
    return y == b ? a : y
end

@testset "Device periodic images $T $D" for T in (Float32, Float64), D = 1:3
    for (a, b) in (
        (0, 1.25),
        (-1.5, 0.75),
        (0.625, 1.125),
        (-4.5, -3.125),
        (-0.75, 0),
        (T(3.25), nextfloat(T(3.25))),
        (floatmin(T), 4floatmin(T)),
    )
        lo, hi = ntuple(d -> T(a) * T(2)^(d - 1), D), ntuple(d -> T(b) * T(2)^(d - 1), D)
        host = ParticleSet{D,T}(513)
        for d = 1:D
            l, h = lo[d], hi[d]
            choices = T[
                prevfloat(l),
                l,
                nextfloat(l),
                prevfloat(h),
                h,
                nextfloat(h),
                -floatmax(T),
                floatmax(T),
                -floatmin(T),
                floatmin(T),
                zero(T),
                nextfloat(zero(T)),
                prevfloat(zero(T)),
                -0.625,
                4.125,
                -3.75,
            ]
            for p in eachindex(host.weight)
                host.x[d][p] =
                    p <= length(choices) ? choices[p] :
                    ldexp(T((mod(p * 53 + d, 47) - 23) / 32), mod(17p, 223) - 111)
            end
        end
        ps = dev(host)
        @test apply_periodic!(ps, lo, hi) === ps
        for d = 1:D
            @test Array(ps.x[d]) == image.(host.x[d], lo[d], hi[d])
        end
        old = contents(ps)
        apply_periodic!(ps, lo, hi)
        @test contents(ps) == old
    end
end

@testset "Device motion rejects the whole batch $T" for T in (Float32, Float64)
    n = 257
    ps = dev(ParticleSet{2,T}(n))
    mid = ntuple(d -> dev(fill(T(d), n)), 2)
    z = ntuple(_ -> zero(T), 3)
    good = dev(ones(T, n))
    fields = (good, good, ps.weight)
    late(v) = dev(vcat(ones(T, n - 1), T(v)))
    old = contents(ps, mid)
    for v in (Inf, NaN, nextfloat(zero(T)), floatmax(T))
        @test_throws ArgumentError push_gathered!(ps, fields, (good, good, late(v)), 1; xmid = mid)
        @test isequal(contents(ps, mid), old)
    end
    @test_throws ArgumentError push_gathered!(ps, fields, (good, ps.v[3], good), 1; xmid = mid)
    @test_throws ArgumentError push_gathered!(ps, fields, fields, 1; xmid = (ps.weight, mid[2]))
    @test_throws ArgumentError push_gathered!(ps, fields, fields, 1; xmid = (mid[1], mid[1]))
    @test_throws ArgumentError push_gathered!(ps, fields, fields, 1; xmid = (mid[1], good))
    @test_throws ArgumentError push_gathered!(ps, fields, fields, 1; xmid = (mid[1], zeros(T, n)))
    @test_throws ArgumentError push_gathered!(ps, fields, (good, good, ones(T, n)), 1)
    @test_throws DimensionMismatch push_gathered!(ps, fields, fields, 1; xmid = (mid[1],))
    @test_throws DimensionMismatch push_gathered!(ps, fields, (good, dev(zeros(T, n - 1)), good), 1)
    @test_throws ArgumentError push_uniform!(ps, z, z, nextfloat(zero(T)))
    @test_throws ArgumentError push_uniform!(ps, z, (T(Inf), z[1], z[2]), T(0))
    @test_throws ArgumentError push_uniform!(ps, (floatmin(T), z[1], z[2]), z, 2floatmin(T))
    @test_throws ArgumentError apply_periodic!(ps, (0, 0), (1, 0))
    @test_throws ArgumentError apply_periodic!(ps, (zero(T), one(T)), (one(T), floatmax(T)))
    @test contents(ps, mid) == old
    copyto!(ps.x[2], late(NaN))
    old = contents(ps, mid)
    @test_throws ArgumentError apply_periodic!(ps, (0, 0), (1, 1))
    @test_throws ArgumentError push_gathered!(ps, fields, fields, 1; xmid = mid)
    @test isequal(contents(ps, mid), old)
    copyto!(ps.x[2], late(floatmax(T)))
    copyto!(ps.v[2], late(floatmax(T)))
    old = contents(ps, mid)
    ctx, stream = CUDA.context(), CUDA.stream()
    alt = CUDA.CuStream()
    CUDA.stream!(alt) do
        @test_throws ArgumentError push_uniform!(ps, z, z, 2)
        @test contents(ps, mid) == old
        @test CUDA.context() == ctx && CUDA.stream() === alt
        # A separately rounded displacement would overflow here.
        @test push_uniform!(ps, z, z, -2) === ps
        @test last(Array(ps.x[2])) == -floatmax(T)
        @test apply_periodic!(ps, (-1, -1), (1, 1)) === ps
        copyto!(ps.v[2], good)
        @test push_gathered!(ps, fields, fields, 0) === ps
        @test CUDA.context() == ctx && CUDA.stream() === alt
    end
    @test CUDA.context() == ctx && CUDA.stream() === stream
end

@testset "CUDA Boris conversion preserves the distinction between tiny and zero" begin
    a, limit = 2.0^75, Float64(2floatmin(Float32))
    E, B = (a, 0.0, 0.0), (0.0, 0.0, 0.0)
    field(x) = dev(Float32[x])
    e, b = map(field, E), map(field, B)
    for sign in (-1, 1)
        ps = dev(ParticleSet{1,Float32}(1; q = a))
        mid = (field(123),)
        opening = contents(ps, mid)
        for dt in (sign * 2.0^-151, sign * prevfloat(limit))
            @test_throws ArgumentError push_uniform!(ps, E, B, dt)
            @test_throws ArgumentError push_gathered!(ps, e, b, dt; xmid = mid)
            @test isequal(contents(ps, mid), opening)
        end
        for x in (sign * 2.0^-151, sign * 2.0^-149, sign * Float64(prevfloat(floatmin(Float32))))
            # A zero substituted for E would suppress a drift of at least 16.
            @test_throws ArgumentError push_uniform!(ps, (x, 0.0, 0.0), B, 2.0^40)
            @test_throws ArgumentError push_uniform!(ps, E, (0.0, x, 0.0), 0.0)
            @test isequal(contents(ps, mid), opening)
        end
        @test push_gathered!(ps, e, b, sign * 0.0; xmid = mid) === ps
        @test only(Array(mid[1])) == 0
        push_gathered!(ps, e, b, sign * limit; xmid = mid)
        @test only(Array(ps.v[1])) == sign * 2.0^25
        @test only(Array(mid[1])) == 2.0^-101
        @test only(Array(ps.x[1])) == 2.0^-100
        tiny = (sign * 2.0^-126, -0.0, 0.0)
        fresh = dev(ParticleSet{1,Float32}(1; q = a))
        push_uniform!(fresh, tiny, B, 2.0^40)
        @test only(Array(fresh.v[1])) == sign * 2.0^-11
        @test only(Array(fresh.x[1])) == sign * 2.0^29
        empty = dev(ParticleSet{1,Float32}(0))
        @test push_uniform!(empty, tiny, B, 0.0) === empty
        @test_throws ArgumentError push_uniform!(empty, (sign * 2.0^-149, 0.0, 0.0), B, 0.0)
    end
end

# Start at integer position and half a kick behind in velocity. The
# exact orbit crosses both horizontal seams of this translated box.
@testset "Gyromotion and winding $T" for T in (Float32, Float64)
    for sign in (-1, 1)
        errors = Float64[]
        for steps in (16, 32, 64)
            dt = T(2 / steps)
            ps = ParticleSet{3,T}(1; q = sign)
            ps.v[1][1] = cos(dt / 2)
            ps.v[2][1] = sign * sin(dt / 2)
            ps.v[3][1] = T(0.25)
            ps.x[1][1], ps.x[2][1], ps.x[3][1] = 3, -1.5, 0
            a = dev(ps)
            low, high = (T(2.5), T(-2), T(-1)), (T(3.5), T(-1), T(1))
            for _ = 1:steps
                push_uniform!(a, (0, 0, 0), (0, 0, 1), dt)
                apply_periodic!(a, low, high)
            end
            x = map(first, map(Array, a.x))
            v = map(first, map(Array, a.v))
            expected = (3 + sin(2.0), -1.5 + sign * (cos(2.0) - 1), 0.5)
            target = (cos(2 - dt / 2), -sign * sin(2 - dt / 2), 0.25)
            @test all(low .<= x) && all(x .< high)
            @test abs(sum(abs2, v) - 1.0625) <= 2steps * eps(T)
            push!(
                errors,
                max(
                    maximum(abs, rem.(x .- expected, high .- low, RoundNearest)),
                    maximum(abs, v .- target),
                ),
            )
        end
        order = log2.(errors[1:2] ./ errors[2:3])
        println((; T, sign, errors, order))
        @test all(x -> 1.95 < x < 2.05, order)
    end
end
