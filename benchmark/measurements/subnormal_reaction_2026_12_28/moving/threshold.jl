include("startup.jl")
using Test, Random
const Q = Rational{BigInt}
mutable struct Probe{T} <: AbstractRNG
    uniforms::Int
    gate::T
end
for T in (Float32, Float64)
    @eval Random.randn(::Probe, ::Type{$T}) = zero($T)
    @eval Random.rand(r::Probe, ::Type{$T}) = draw(r, $T)
end
function draw(r::Probe, T)
    r.uniforms += 1
    r.uniforms == 1 ? r.gate : T(0.31)
end
function verify(T)
    r = Xoshiro(62137)
    p = ParticleSet{1,T}(1; q = -1, m = 1)
    p.weight[1] = 1
    i = ParticleSet{1,T}(0; q = 1, m = 3)
    q = nextfloat(zero(T))
    zeroes = hits = good = bad = 0
    for kind in (:regular, :tiny, :drift, :large), k in (1, 3, 7, 16, 123), j = 1:32
        rate = kind == :tiny ? one(T) : q * k
        v = ntuple(_ -> T(randn(r, T)), 3)
        u = ntuple(_ -> T(randn(r, T)), 3)
        if kind == :tiny
            v = map(a -> round(T, 8a) * q, v)
            u = map(a -> round(T, 8a) * q, u)
        elseif kind == :drift
            u = map(x -> x * T(eps(T) / 3), u)
        elseif kind == :large
            v = map(x -> ldexp(x, precision(T)), v)
        end
        rel2 = sum(abs2, map(-, map(Q, v), map(Q, u)))
        iszero(rel2) && continue
        h0 = T(BigFloat(q) / (2BigFloat(rate) * sqrt(BigFloat(rel2))))
        for h in (prevfloat(h0), h0, nextfloat(h0))
            expected = 4(Q(rate) * Q(h))^2 * rel2 > Q(q)^2
            expected ? (hits += 1) : (zeroes += 1)
            rng = Probe(0, zero(T))
            foreach((buf, x) -> (buf[1] = x), p.v, v)
            collide_neutral_mcc!(p, h; nσ = rate, T_n = zero(T), m_n = T(2), u_n = u, rng)
            if rng.uniforms == (expected ? 3 : 1)
                good += 1
            else
                bad += 1
                bad <= 3 && @show T kind rate h v u rng.uniforms expected
            end
        end
    end
    @show T good bad hits zeroes
    @test bad == 0 && hits > 500 && zeroes > 500
    # Relative energy exactly at threshold and one representable step to either side.
    events = 0
    for k = 1:120
        v = ntuple(_ -> T(randn(r, T)), 3)
        e = sum(x -> Q(x)^2, v) / 2
        for loss in (prevfloat(T(e)), T(e), nextfloat(T(e)))
            p = ParticleSet{1,T}(1; q = -1, m = 1)
            p.id[1] = 1
            p.weight[1] = 1
            i = ParticleSet{1,T}(0; q = 1, m = 3)
            foreach((buf, x) -> (buf[1] = x), p.v, v)
            rng = Probe(0, zero(T))
            shared = Ref(UInt64(2))
            born = ionize_mcc!(
                p,
                i,
                one(T);
                nσ_iz = T(256),
                E_iz = loss,
                rng,
                e_nextid = shared,
                i_nextid = shared,
            )
            @test born == (e > Q(loss))
            @test shared[] == 2 + 2born
            if born == 1
                expected = map(x -> T(BigFloat(x) * sqrt(BigFloat((e - Q(loss)) / e))), v)
                @test map(first, p.v) == expected
            else
                @test map(first, p.v) == v
            end
            events += born
        end
    end
    @show T events
end
@testset "single-reaction depth and threshold" begin
    for T in (Float32, Float64)
        verify(T)
    end
end
@show Sys.maxrss()
