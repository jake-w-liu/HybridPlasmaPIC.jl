using Test, Random
include("frontier.jl")
include("kinetic.jl")
function check_limits(x, h, S, τ)
    band = axial_limits(x, h, S, τ)
    a, t, b = RowQ(x), RowQ(h), RowQ(S) * RowQ(τ)
    if band === nothing
        @test abs(a) <= b
        return nothing
    end
    g = power2q(band.pitch)
    dist(z) = abs(a - z * round(a / z))
    @test dist(g / 2) <= b < dist(g)
    @test band.Elo <= a <= band.Ehi
    @test band.Jlo <= 0 <= band.Jhi
    if band.witnessed
        for (e, j) in ((band.Elo, band.Jhi), (band.Ehi, band.Jlo))
            @test abs(e + t * j - a) <= b
            @test RowQ(Float32(e)) == e && RowQ(Float32(j)) == j
        end
    end
    return band
end
@testset "Exact axial bounds on arbitrary binary32 pairs" begin
    rng = Xoshiro(204)
    draw() = reinterpret(Float32, rand(rng, UInt32(0):UInt32(0x7f7fffff)))
    signed() = rand(rng, Bool) ? draw() : -draw()
    positive() = max(nextfloat(0.0f0), draw())
    for _ = 1:2048
        x, h, S, τ = signed(), positive(), positive(), draw()
        check_limits(x, h, S, τ)
        e, j = signed(), signed()
        a = fma(h, j, e)
        isfinite(a) || continue
        # Construct a bound that includes this independently supplied
        # represented pair. A cancellation may leave x exactly zero.
        b = abs(RowQ(a) - RowQ(h) * RowQ(j) - RowQ(e))
        tol = -floor32(-b)
        band = check_limits(a, h, 1.0f0, tol)
        band === nothing && continue
        @test band.Elo <= RowQ(e) <= band.Ehi
        @test band.Jlo <= RowQ(j) <= band.Jhi
    end
    for x in (0.0f0, nextfloat(0.0f0), 1.0f0, prevfloat(2.0f0), floatmax(Float32)),
        h in (nextfloat(0.0f0), 0.375f0, 1.0f0, floatmax(Float32)),
        τ in (0.0f0, x)

        check_limits(x, h, 1.0f0, τ)
    end
    @test_throws ArgumentError axial_limits(0.0f0, -1.0f0, 1.0f0, 0.0f0)
    @test_throws ArgumentError axial_limits(1.0f0, 0.0f0, 1.0f0, 0.0f0)
    @test_throws ArgumentError axial_limits(Inf32, 1.0f0, 1.0f0, 0.0f0)
end
@testset "Six-marker kinetic minimum against exhaustive enumeration" begin
    rng = Xoshiro(205)
    for _ = 1:32
        a = rand(rng, (-1.0f0, 1.0f0), 9)
        v = RowQ.(a) .+ RowQ.(rand(rng, -1000:1000, 9)) ./ (1 << 30)
        m = [1 << rand(rng, 18:32) for _ = 1:9]
        w = [1 << rand(rng, 0:15) for _ = 1:9]
        target = sum(RowQ(m[i] * w[i]) * (v[i]^2 - 1) / 2 for i = 4:9)
        ref = (; v0 = a, v1 = v, m, weight = w, DK = target)
        radius = RowQ(1) / (1 << 23)
        best = kinetic_limits(ref, radius)
        choices = map(4:9) do i
            c = nextfloat.(Float32(v[i]), -4:4)
            [RowQ(m[i] * w[i]) * (RowQ(z)^2 - 1) / 2 for z in c if abs(RowQ(z) - v[i]) <= radius]
        end
        totals = [sum(row) for row in Iterators.product(choices...)]
        @test best.states == length(totals)
        @test (best.lo, best.hi) == extrema(totals)
        @test best.error == minimum(k -> abs(k - target), totals)
    end
end
