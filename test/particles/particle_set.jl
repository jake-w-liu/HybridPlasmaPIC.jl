# Particle storage: construction, shared memory and growth.
using HybridPlasmaPIC, Test, Main.TestSupport
const H = HybridPlasmaPIC

components(ps) = (ps.x..., ps.v..., ps.weight, ps.id, ps.tag)
# A population with other arrays, given in the order of `components`.
function assemble(ps::ParticleSet{D,T}, a) where {D,T}
    x, v = ntuple(d -> a[d], D), ntuple(c -> a[D+c], 3)
    return ParticleSet{D,T}(x, v, a[D+4], a[D+5], a[D+6], ps.q, ps.m)
end
replaced(ps, k, a) = assemble(ps, Base.setindex(components(ps), a, k))

@testset "A new population has unit weights, consecutive numbers and no velocity" begin
    for T in (Float32, Float64), D = 1:3
        ps = ParticleSet{D,T}(2; q = -1, m = 3)
        @test (nparticles(ps), eltype(ps), length(ps.x)) == (2, T, D)
        @test ps.q === -one(T) && ps.m === T(3)
        @test all(a -> a isa Vector{T} && length(a) == 2, (ps.x..., ps.v..., ps.weight))
        @test all(a -> all(x -> x === zero(T), a), ps.x)
        @test ps.v == (zeros(2), zeros(2), zeros(2)) && ps.weight == ones(2)
        @test ps.id == UInt64[1, 2] && ps.tag == UInt32[0, 0]
    end
    for T in (Float32, Float64, BigFloat)
        # A pusher may run before a loader. This also checks reference
        # elements, for which uninitialized storage is always unassigned.
        fresh = ParticleSet{3,T}(100)
        @test all(a -> all(i -> isassigned(a, i), eachindex(a)), fresh.x)
        fresh.v[1] .= T(0.25)
        zero_field = ntuple(_ -> zero(T), 3)
        push_uniform!(fresh, zero_field, zero_field, T(0.5))
        @test fresh.x[1] == fill(T(0.125), 100)
        @test all(iszero, fresh.x[2]) && all(iszero, fresh.x[3])
    end
    ps = ParticleSet{1,Float64}(0)
    @test (nparticles(ps), ps.q, ps.m) == (0, 1, 1)
end

@testset "Construction rejects arrays of another size, axis or element type" begin
    good = ((zeros(2),), (zeros(2), zeros(2), zeros(2)), ones(2), UInt64[1, 2], UInt32[0, 0])
    build(k, a; D = 1) = ParticleSet{D,Float64}(Base.setindex(good, a, k)..., 1, 1)
    shifted(a) = view(a, Base.IdentityUnitRange(2:3))
    off = shifted(zeros(3))
    check_inputs(
        "D must be an Int" => () -> ParticleSet{Int8(1),Float64}(1),
        "D must be 1, 2, or 3" => () -> ParticleSet{4,Float64}(1),
        "N must be ≥ 0" => () -> ParticleSet{1,Float64}(-1),
        "N must fit in Int" => () -> ParticleSet{1,Float64}(big(2)^63),
        "all position arrays must have length 2" => () -> build(1, (zeros(3),)),
        "all velocity arrays must have length 2" => () -> build(2, (zeros(2), zeros(2), zeros(3))),
        "id length 1 must equal 2" => () -> build(4, UInt64[1]),
        "tag length 1 must equal 2" => () -> build(5, UInt32[1]),
        "array x1 must use one-based axes" => () -> build(1, (off,)),
        "array v1 must use one-based axes" => () -> build(2, (off, off, off)),
        "array weight must use one-based axes" => () -> build(3, off),
        "array id must use one-based axes" => () -> build(4, shifted(UInt64[1, 2, 3])),
        "array tag must use one-based axes" => () -> build(5, shifted(UInt32[1, 2, 3])),
        "position tuple length 2 must equal D=1" => () -> build(1, (zeros(2), zeros(2))),
        "velocity tuple length 2 must equal 3" => () -> build(2, (zeros(2), zeros(2))),
        "x[1] must be an AbstractVector{Float64}" => () -> build(1, (zeros(Float32, 2),)),
        "v[3] must be an AbstractVector{Float64}" => () -> build(2, (zeros(2), zeros(2), 1:2)),
        "weight must be an AbstractVector{Float64}" => () -> build(3, 1:2),
        "id must be an AbstractVector{UInt64}" => () -> build(4, 1:2),
        "tag must be an AbstractVector{UInt32}" => () -> build(5, 1:2),
        "compatible vector storage" => () -> build(1, (zeros(2), view(zeros(2), :)); D = 2),
    )
end

@testset "Shared memory is found through views, parents and index vectors" begin
    a, list, empty = zeros(4), [1, 2], Float64[]
    front, back, none = view(a, 1:2), view(a, 3:4), view(a, 1:0)
    # Two arrays, whether they may share elements, and whether they share an array that can
    # grow. Empty arrays share no elements, so there the second question decides both.
    for (x, y, overlap, common) in (
        (a, a, true, true),
        (a, copy(a), false, false),
        (a, front, true, true),
        (front, back, false, true),
        (front, view(copy(a), 1:2), false, false),
        (a, none, true, true),
        (empty, empty, true, true),
        (empty, Float64[], false, false),
        (view(zeros(4), list), list, true, true),
        (view(zeros(4), Int[]), list, false, false),
    )
        for (p, q) in ((x, y), (y, x))
            @test H._particle_arrays_mightalias(p, q) == overlap
            @test H._particle_backing_mightalias(p, q) == common
            @test H._particle_arrays_overlap((zeros(1), p, q)) == overlap
        end
    end
    # An empty view grows with its list of indices.
    list = Int[]
    indexed = view(zeros(4), list)
    @test H._particle_backing_mightalias(indexed, list)
    @test H._particle_backing_mightalias(list, indexed)
    @test !H._particle_arrays_overlap((a, copy(a), copy(a), empty, Float64[]))

    # Writes to different indices reach different elements unless an index repeats.
    every(range) = H._particle_batch_injective(view(a, range))
    @test H._particle_batch_injective(a) && every(1:2:3) && every([2])
    @test !every([1, 1]) && !every(StepRangeLen(1, 0, 2))
end

@testset "Growth needs independent, resizable and consistent components" begin
    ps = ParticleSet{2,Float64}(2)
    arrays = components(ps)
    # The first two elements of an array in the memory of `a`.
    like(a, b) = eltype(a) === eltype(b) ? a : view(reinterpret(eltype(b), a), 1:2)
    grow(ps, count = 1) = H._validate_particle_growth(ps, count, "growth")
    @test grow(ps) === nothing && !H._particle_components_mightalias(ps)
    for k in eachindex(arrays)
        for j = (k+1):length(arrays)
            shared = replaced(ps, j, like(arrays[k], arrays[j]))
            @test H._particle_components_mightalias(shared)
            @test_throws "growth particle components must not share backing storage" grow(shared)
        end
        @test H._mightalias_particle_storage(arrays[k], ps)
        other = ParticleSet{2,Float64}(2)
        @test !H._particle_sets_mightalias(ps, other)
        @test H._particle_sets_mightalias(ps, replaced(other, k, arrays[k]))
    end
    @test !H._mightalias_particle_storage(zeros(2), ps)

    # The arrays of one coordinate tuple have one type, so a view replaces the whole tuple.
    frozen(k) = map(a -> view(copy(a), :), arrays[k])
    for a in (
        (frozen(1:2)..., arrays[3:8]...),
        (arrays[1:2]..., frozen(3:5)..., arrays[6:8]...),
        (arrays[1:5]..., frozen(6:6)..., arrays[7:8]...),
        (arrays[1:6]..., frozen(7:7)..., arrays[8]),
        (arrays[1:7]..., frozen(8:8)...),
    )
        @test_throws "growth requires 3 particles, but destination" grow(assemble(ps, a))
        @test grow(assemble(ps, a), 0) === nothing
    end
    @test_throws "growth particle count exceeds Int capacity" grow(ps, typemax(Int) - 1)
    for (k, name) in ((2, "x2"), (5, "v3"), (7, "id"), (8, "tag"))
        uneven = ParticleSet{2,Float64}(2)
        push!(components(uneven)[k], 0)
        @test_throws "particle array $name must use one-based axes 1:2" grow(uneven)
    end
    # The weights set the number of particles, so only their axis can be wrong.
    weights(range) = view(zeros(3), Base.IdentityUnitRange(range))
    moved = replaced(ps, 6, weights(1:2))
    moved.weight = weights(2:3)
    @test_throws "particle array weight must use one-based axes 1:2" grow(moved)
end

@testset "Constant and atomic storage is not accepted for ordinary writes" begin
    ps = ParticleSet{1,Float64}(2)
    @test H._require_particle_ordinary_stores(ps, "push") === nothing
    constant = Base.Experimental.Const(ones(2))
    for weight in (constant, view(constant, :), AtomicMemory{Float64}(undef, 2))
        fixed = replaced(ps, 5, weight)
        @test_throws "push particles require storage supporting ordinary writes" begin
            H._require_particle_ordinary_stores(fixed, "push")
        end
    end
end
