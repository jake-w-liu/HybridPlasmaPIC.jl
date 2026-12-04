module TestCoulombNullRotation
using HybridPlasmaPIC, Random, Test

mutable struct ScriptedRNG <: AbstractRNG
    normal::Float64
    uniforms::Vector{Float64}
    draws::Int
    events::Vector{Symbol}
end
ScriptedRNG(normal = 0.0; uniforms = [0.125]) = ScriptedRNG(normal, uniforms, 0, Symbol[])
function Random.shuffle!(rng::ScriptedRNG, values::AbstractVector)
    push!(rng.events, :shuffle)
    return values
end
function scripted_normal(rng::ScriptedRNG, ::Type{T}) where {T<:AbstractFloat}
    push!(rng.events, :normal)
    return T(rng.normal)
end
function scripted_uniform(rng::ScriptedRNG, ::Type{T}) where {T<:AbstractFloat}
    push!(rng.events, :uniform)
    rng.draws += 1
    return T(rng.uniforms[mod1(rng.draws, length(rng.uniforms))])
end

# Exact type methods avoid intersections with Random's hardware-float methods.
for T in (Float16, Float32, Float64, BigFloat)
    @eval Random.randn(rng::ScriptedRNG, ::Type{$T}) = scripted_normal(rng, $T)
    @eval Random.rand(rng::ScriptedRNG, ::Type{$T}) = scripted_uniform(rng, $T)
end

function pair_indices(n)
    pairs = isodd(n) ? [(1, 2), (2, 3), (3, 1)] : Tuple{Int,Int}[]
    first = isodd(n) ? 4 : 1
    append!(pairs, [(i, i + 1) for i = first:2:n-1])
    return pairs
end

@testset "Exact Coulomb identity preserves original particle bits and draws" begin
    # A zero draw is an identity for every geometry (non-oblique axis 3 is g ∥ z;
    # the spatial dimension follows the axis), signed zero, pairing (n = 5 adds a
    # triplet) and weighting, for every precision (the identity returns before any
    # complete update).
    for T in (Float16, Float32, Float64, BigFloat),
        n in (4, 5),
        oblique in (false, true),
        axis in (1, 3),
        negative in (false, true),
        weighting in (:equal, :unequal, :zero_partner)

        ps = ParticleSet{axis,T}(n)
        foreach(x -> fill!(x, T(0.25)), ps.x)
        tiny = T === BigFloat ? ldexp(one(T), -3precision(T)) : nextfloat(zero(T))
        sign = negative ? -one(T) : one(T)
        for p = 1:n, c = 1:3
            component = mod1(c + axis - 1, 3)
            ps.v[component][p] = (oblique || c == 1) ? sign * T(c * (p - 1)) : -zero(T)
        end
        ps.v[axis][1] = sign * tiny
        weighting === :unequal && (ps.weight .= T.(1:n))
        weighting === :zero_partner && (ps.weight[1] = zero(T))
        before = deepcopy(ps)
        rng = ScriptedRNG(negative ? -0.0 : 0.0)
        work = map(similar, ps.v)
        indices = Vector{Int}(undef, n)
        @test collide_coulomb!(ps, T(0.001), T(0.01); rng, work, index_work = indices) === ps
        @test isequal(ps.v, before.v) && isequal(work, before.v) && isequal(ps.x, before.x)
        @test ps.weight == before.weight && ps.id == before.id && ps.tag == before.tag
        expected = Symbol[:shuffle]
        for (i, j) in pair_indices(n)
            append!(expected, [:normal, :uniform])
            ps.weight[i] != ps.weight[j] && append!(expected, [:uniform, :uniform])
        end
        @test rng.events == expected
    end
end

@testset "Null angle retains invalid draw failure and rollback" begin
    for (normal, uniforms) in ((NaN, [0.125]), (0.0, [NaN]), (0.0, [0.125, NaN]))
        ps = ParticleSet{1,Float64}(4)
        fill!(ps.x[1], 0.25)
        ps.v[1] .= (0.0, 1.0, 2.0, 3.0)
        before = deepcopy(ps)
        rng = ScriptedRNG(normal; uniforms)
        @test_throws ArgumentError collide_coulomb!(
            ps,
            0.001,
            0.01;
            rng,
            index_work = Vector{Int}(undef, 4),
        )
        @test isequal(ps.v, before.v)
        @test isequal(ps.x, before.x)
    end
end

@testset "Zero sine at pi is a swap, and small nonzero angles still rotate" begin
    ps = ParticleSet{1,Float64}(2)
    fill!(ps.x[1], 0.25)
    ps.v[1] .= (0.0, 1.0)
    # Large variance selects isotropic sampling; a uniform zero gives cosθ=-1.
    rng = ScriptedRNG(; uniforms = [0.0])
    collide_coulomb!(ps, 10.0, 1.0; rng, index_work = Vector{Int}(undef, 2))
    @test ps.v[1] == [1.0, 0.0]
    @test all(iszero, ps.v[2]) && all(iszero, ps.v[3])
    @test rng.events == [:shuffle, :uniform, :uniform]

    for normal in (eps(), -eps())
        ps.v[1] .= (0.0, 1.0)
        fill!(ps.v[2], 0.0)
        fill!(ps.v[3], 0.0)
        rng = ScriptedRNG(normal; uniforms = [0.0])
        collide_coulomb!(ps, 0.25, 1.0; rng, index_work = Vector{Int}(undef, 2))
        # With g=(-1,0,0), φ=0, the y kick vanishes and z kick has normal's sign.
        @test !iszero(ps.v[3][1]) && signbit(ps.v[3][1]) != signbit(normal)
        @test ps.v[3][2] == -ps.v[3][1]
        @test all(iszero, ps.v[2])
    end
end
end
