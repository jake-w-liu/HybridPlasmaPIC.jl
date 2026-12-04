using HybridPlasmaPIC, Test

# Shared with test_gathered_field_storage.jl: x[d] = d, v[c] = 2c, zero fields
# and a midpoint buffer prefilled with 99.
function gms_fixture(::Type{T}, ::Val{D}, N) where {T,D}
    ps = ParticleSet{D,T}(N)
    for d = 1:D
        fill!(ps.x[d], T(d))
    end
    for c = 1:3
        fill!(ps.v[c], T(2c))
    end
    E = ntuple(_ -> zeros(T, N), 3)
    B = ntuple(_ -> zeros(T, N), 3)
    midpoint = ntuple(_ -> fill(T(99), N), D)
    return ps, E, B, midpoint
end

function gms_rejected_unchanged(ps, E, B, midpoint, dt)
    arrays = (ps.x..., ps.v..., ps.weight, ps.id, ps.tag, E..., B..., midpoint...)
    before = map(copy, arrays)
    @test_throws ArgumentError push_gathered!(ps, E, B, dt; xmid = midpoint)
    @test all(isequal(a, saved) for (a, saved) in zip(arrays, before))
end

@testset "Gathered midpoint aliases are rejected before publication" begin
    # Alias validation is generic in T and precedes the dt check. D = 3 covers
    # every xmid[d] index and the xmid[2]/xmid[1] pair; N = 0 takes the
    # empty-wrapper backing check.
    for N in (0, 4)
        ps, E, B, midpoint = gms_fixture(Float64, Val(3), N)
        # Weights and integer metadata included: a push must not overwrite them.
        for source in (ps.x..., ps.v..., ps.weight, ps.id, ps.tag, E..., B...), d = 1:3
            gms_rejected_unchanged(ps, E, B, Base.setindex(midpoint, source, d), 0.5)
        end
        for d = 1:3
            gms_rejected_unchanged(ps, E, B, Base.setindex(midpoint, view(ps.x[d], :), d), 0.5)
        end
        gms_rejected_unchanged(ps, E, B, Base.setindex(midpoint, midpoint[1], 2), 0.5)
        if N > 0
            # Offset views of one buffer overlap without being identical.
            backing = zeros(N + 1)
            field, output = view(backing, 1:N), view(backing, 2:N+1)
            @test field !== output && Base.mightalias(field, output)
            bad = Base.setindex(midpoint, output, 1)
            gms_rejected_unchanged(ps, (field, E[2], E[3]), B, bad, 0.5)
            bad = Base.setindex(Base.setindex(midpoint, field, 1), output, 2)
            gms_rejected_unchanged(ps, E, B, bad, 0.5)
        end
    end
end

@testset "Disjoint midpoint outputs preserve the gathered-push contract" begin
    for D = 1:3, N in (0, 4)
        ps, _, _, midpoint = gms_fixture(Float64, Val(D), N)
        shared = zeros(N)
        readonly = (shared, shared, shared)
        @test push_gathered!(ps, readonly, readonly, 0.5; xmid = midpoint) === ps
        for d = 1:D
            @test all(==(2d), ps.x[d])
            @test all(==(3d / 2), midpoint[d])
        end
        @test all(iszero, shared)
        @test all(isone, ps.weight)
        @test ps.id == UInt64.(1:N)
        @test all(iszero, ps.tag)
        N > 0 || continue
        # One parent allocation with provably disjoint element ranges: the
        # field and midpoint components are distinct views, not copies.
        ps, _, B, _ = gms_fixture(Float64, Val(D), N)
        storage = zeros((D + 1) * N)
        field = view(storage, 1:N)
        midpoint = ntuple(d -> view(storage, d*N+1:(d+1)*N), D)
        @test all(a -> !Base.mightalias(a, field), midpoint)
        @test push_gathered!(ps, (field, field, field), B, 0.5; xmid = midpoint) === ps
        for d = 1:D
            @test all(==(2d), ps.x[d])
            @test all(==(3d / 2), midpoint[d])
        end
        @test all(iszero, field)
    end
end

@testset "Gathered midpoint components must be vectors" begin
    ps, E, B, _ = gms_fixture(Float64, Val(1), 1)
    for bad in ((99.0,), (fill(99.0, 1, 1),))
        before = map(copy, (ps.x..., ps.v...))
        @test_throws ArgumentError push_gathered!(ps, E, B, 0.5; xmid = bad)
        @test isequal((ps.x..., ps.v...), before)
    end
end
