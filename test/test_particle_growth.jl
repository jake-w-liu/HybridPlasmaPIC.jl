module ParticleGrowthTests
using HybridPlasmaPIC, Test, Random

# Growth validation is generic in the float type; Float64 covers it.
const T = Float64

struct SelectedGrowthRNG <: AbstractRNG end
Random.rand(::SelectedGrowthRNG, ::Type{T}) where {T<:AbstractFloat} = zero(T)
Random.randn(::SelectedGrowthRNG, ::Type{Float32}) = 0.0f0
Random.randn(::SelectedGrowthRNG, ::Type{Float64}) = 0.0

struct GrowthVector{T} <: AbstractVector{T}
    data::Vector{T}
end
Base.size(a::GrowthVector) = size(a.data)
Base.getindex(a::GrowthVector, i::Int) = a.data[i]
Base.setindex!(a::GrowthVector, v, i::Int) = (a.data[i] = v)
Base.parent(a::GrowthVector) = a.data
Base.resize!(a::GrowthVector, n::Integer) = (resize!(a.data, n); a)
Base.append!(a::GrowthVector, b::AbstractVector) = (append!(a.data, b); a)

struct LengthOnlyVector{T} <: AbstractVector{T}
    n::Int
end
Base.size(a::LengthOnlyVector) = (a.n,)
Base.getindex(::LengthOnlyVector, ::Int) = error("capacity rejection must not read elements")

function species(D, N; q = one(T), m = one(T))
    ps = ParticleSet{D,T}(N; q, m)
    for d = 1:D
        ps.x[d] .= T(d) / T(4)
    end
    ps.v[1] .= T(2)
    return ps
end
components(ps) = (ps.x..., ps.v..., ps.weight, ps.id, ps.tag)
state(ps) = (map(copy, components(ps)), ps.q, ps.m)
function rebuild(ps::ParticleSet{D}, a) where {D}
    x, v = ntuple(d -> a[d], D), ntuple(c -> a[D+c], 3)
    return ParticleSet{D,T}(x, v, a[D+4], a[D+5], a[D+6], ps.q, ps.m)
end
# Replaces the x storage of a source population.
with_x(base, x) = ParticleSet{1,T}((x,), base.v, base.weight, base.id, base.tag, base.q, base.m)
capacity_vector(E) = LengthOnlyVector{E}(typemax(Int))
# Replace one component by a (nonresizable) view. Explicit abstract position and
# velocity storage types let every component slot hold the view.
function view_component(ps::ParticleSet{D}, index) where {D}
    old = components(ps)
    a = ntuple(k -> k == index ? view(copy(old[k]), :) : old[k], length(old))
    W, I, G = map(typeof, a[(D+4):(D+6)])
    P = ParticleSet{D,T,AbstractVector{T},AbstractVector{T},W,I,G}
    return P(a[1:D], a[(D+1):(D+3)], a[(D+4):(D+6)]..., ps.q, ps.m)
end
function rejected_unchanged(dest, src)
    before = state(dest), state(src)
    @test_throws ArgumentError append_particles!(dest, src)
    @test isequal((state(dest), state(src)), before)
end
ionize(e, i, dt; kw...) =
    ionize_mcc!(e, i, dt; nσ_iz = T(100), E_iz = T(0.5), rng = SelectedGrowthRNG(), kw...)

@testset "GROWTH-001 append validates the complete storage batch" begin
    for D = 1:3
        for k = 1:(D+6)
            rejected_unchanged(view_component(species(D, 2), k), species(D, 1))
        end
        # Every floating-point destination pair, including empty shared storage.
        for N in (0, 2), i = 1:(D+4), j = (i+1):(D+4)
            base = species(D, N)
            a = components(base)
            dest = rebuild(base, ntuple(k -> k == j ? a[i] : a[k], length(a)))
            rejected_unchanged(dest, species(D, 1))
        end
        # Every same-element-type component pairing across distinct populations.
        for i = 1:(D+4), j = 1:(D+4)
            dest, base = species(D, 2), species(D, 2)
            a = components(base)
            src = rebuild(base, ntuple(k -> k == j ? components(dest)[i] : a[k], length(a)))
            rejected_unchanged(dest, src)
        end
        for k = 1:(D+6), side in (:source, :destination)
            dest, src = species(D, 2), species(D, 1)
            a = components(side == :source ? src : dest)[k]
            resize!(a, length(a) + 1)
            fill!(a, zero(eltype(a)))
            rejected_unchanged(dest, src)
        end
        # Capacity overflow is rejected from lengths alone.
        src = ParticleSet{D,T}(
            ntuple(_ -> capacity_vector(T), D),
            ntuple(_ -> capacity_vector(T), 3),
            capacity_vector(T),
            capacity_vector(UInt64),
            capacity_vector(UInt32),
            one(T),
            one(T),
        )
        dest = species(D, 2)
        before = state(dest)
        @test_throws ArgumentError append_particles!(dest, src)
        @test isequal(state(dest), before)
    end
end

@testset "Growth sees backing arrays and mutable view indices" begin
    # Empty-source calls are unchanged no-ops, even with a shared empty view.
    for N in (0, 2)
        dest = species(1, N)
        x = (view(dest.x[1], 1:0),)
        src = ParticleSet{1,T}(x, (T[], T[], T[]), T[], UInt64[], UInt32[], one(T), one(T))
        before = state(dest), state(src)
        @test append_particles!(dest, src) === dest
        @test isequal((state(dest), state(src)), before)
    end
    dest, base = species(1, 2), species(1, 2)
    # A view indexed by the destination ids grows along with the destination.
    rejected_unchanged(dest, with_x(base, view(T[1, 2, 3, 4], dest.id)))
    # Wrappers expose a shared resizable parent: reject before growth.
    raw = T[1, 2, 3, 4]
    floats = map(GrowthVector, (raw, zeros(T, 4), zeros(T, 4), zeros(T, 4), ones(T, 4)))
    dest = rebuild(species(1, 2), (floats..., UInt64[1, 2, 3, 4], zeros(UInt32, 4)))
    rejected_unchanged(dest, with_x(base, view(raw, 1:2)))
end

@testset "Growth preserves independent, self and read-only-source appends" begin
    for D = 1:3, wrapped in (false, true)
        dest, src = species(D, 2), species(D, 1)
        wrapped && (dest = rebuild(dest, map(GrowthVector, components(dest))))
        before, source_before = state(dest), state(src)
        @test append_particles!(dest, src) === dest
        @test map(collect, components(dest)) == map(vcat, before[1], source_before[1])
        @test isequal(state(src), source_before)
        before = state(dest)
        @test append_particles!(dest, dest) === dest
        @test map(collect, components(dest)) == map(a -> vcat(a, a), before[1])

        # Sources may alias internally or be views; they are only read.
        base = species(D, 2)
        a = components(base)
        for src in (
            rebuild(base, ntuple(k -> k == D + 4 ? a[1] : a[k], length(a))),
            rebuild(base, map(c -> view(copy(c), :), a)),
        )
            dest = species(D, 0)
            before = state(src)
            @test append_particles!(dest, src) === dest
            @test isequal(state(dest), before)
            @test isequal(state(src), before)
        end
    end
end

@testset "Ionization validates both destinations before cooling or growth" begin
    for D = 1:3, side in (:electron, :ion), kind in (:view, :alias)
        electrons, ions = species(D, 1; q = -one(T)), species(D, 0; m = T(100))
        target = side == :electron ? electrons : ions
        a = components(target)
        invalid =
            kind == :view ? view_component(target, D + 6) :
            rebuild(target, ntuple(k -> k == D + 4 ? a[1] : a[k], length(a)))
        side == :electron ? (electrons = invalid) : (ions = invalid)
        e_nextid, i_nextid = Ref(UInt64(2)), Ref(UInt64(1))
        before = state(electrons), state(ions)
        @test_throws ArgumentError ionize(electrons, ions, one(T); e_nextid, i_nextid)
        @test isequal((state(electrons), state(ions)), before)
        @test (e_nextid[], i_nextid[]) == (UInt64(2), UInt64(1))
        @test ionize(electrons, ions, zero(T)) == 0
        @test isequal((state(electrons), state(ions)), before)
    end
    for D = 1:3
        electrons, ions = species(D, 1; q = -one(T)), species(D, 0; m = T(100))
        e_nextid, i_nextid = Ref(UInt64(2)), Ref(UInt64(1))
        @test ionize(electrons, ions, one(T); e_nextid, i_nextid) == 1
        @test (nparticles(electrons), nparticles(ions)) == (2, 1)
        @test electrons.v[1][1] ≈ sqrt(T(3))
        @test (electrons.id, ions.id) == (UInt64[1, 2], UInt64[1])
        @test (e_nextid[], i_nextid[]) == (UInt64(3), UInt64(2))
    end
end

@testset "Injection storage rejection preserves particle and bookkeeping state" begin
    z, o = zero(T), one(T)
    for k = 1:7
        ps = view_component(species(1, 2), k)
        before = state(ps)
        acc, nextid = Ref(0.25), Ref(UInt64(3))
        args = (SelectedGrowthRNG(), z, 1, o, o, z, (z, z), z, o, o)
        @test_throws ArgumentError inject_face_1d!(ps, args..., acc, nextid)
        @test isequal(state(ps), before)
        @test (acc[], nextid[]) == (0.25, UInt64(3))
    end
end
end
