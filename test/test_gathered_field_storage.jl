using HybridPlasmaPIC, Test

# gms_fixture comes from test_gathered_midpoint_storage.jl.
function gfs_rejected_unchanged(ps, E, B, mid, dt, label, component)
    arrays =
        (ps.x..., ps.v..., ps.weight, ps.id, ps.tag, E..., B..., (mid === nothing ? () : mid)...)
    before = map(copy, arrays)
    error = try
        push_gathered!(ps, E, B, dt; xmid = mid)
        nothing
    catch caught
        caught
    end
    @test error isa ArgumentError
    @test error isa ArgumentError && occursin("$label[$component]", sprint(showerror, error))
    @test all(isequal(array, saved) for (array, saved) in zip(arrays, before))
end

@testset "Gathered field inputs cannot overlap written particle storage" begin
    # Generic in T; N = 0 takes the empty-wrapper backing check, N = 4 adds a
    # reversed view that overlaps without being an identity wrapper.
    for N in (0, 4)
        ps, E, B, midpoint = gms_fixture(Float64, Val(3), N)
        for mid in (nothing, midpoint), source in (ps.x..., ps.v...), c = 1:3
            wrapped = view(source, :)
            aliases = N > 0 ? (source, wrapped, view(source, N:-1:1)) : (source, wrapped)
            for alias in aliases
                gfs_rejected_unchanged(ps, Base.setindex(E, alias, c), B, mid, 0.5, "E", c)
                gfs_rejected_unchanged(ps, E, Base.setindex(B, alias, c), mid, 0.5, "B", c)
            end
        end
    end
end

@testset "Reversed gathered input has an independent fixed-field result" begin
    ps = ParticleSet{1,Float64}(3)
    fill!(ps.x[1], 0.0)
    ps.v[1] .= [1.0, 2.0, 3.0]
    E = (view(ps.v[1], 3:-1:1), zeros(3), zeros(3))
    B = ntuple(_ -> zeros(3), 3)
    reference = deepcopy(ps)
    push_gathered!(reference, map(copy, E), B, 0.5)
    @test reference.v[1] == [2.5, 3.0, 3.5]
    gfs_rejected_unchanged(ps, E, B, nothing, 0.5, "E", 1)
end

@testset "Read-only particle weights and disjoint views remain valid inputs" begin
    for N in (0, 4)
        for readonly in (:weight, :id, :tag)
            ps, _, _, mid = gms_fixture(Float64, Val(3), N)
            shared = getfield(ps, readonly)
            fields = (shared, shared, shared)
            reference, reference_mid = deepcopy(ps), map(copy, mid)
            frozen = map(copy, fields)
            push_gathered!(reference, frozen, frozen, 0.5; xmid = reference_mid)
            @test push_gathered!(ps, fields, fields, 0.5; xmid = mid) === ps
            @test isequal(
                (ps.x..., ps.v..., mid...),
                (reference.x..., reference.v..., reference_mid...),
            )
            @test all(isone, ps.weight)
            @test ps.id == UInt64.(1:N)
            @test all(iszero, ps.tag)
        end
        N > 0 || continue
        # Velocities and the E input are disjoint views of one parent buffer.
        h, _, _, mid = gms_fixture(Float64, Val(3), N)
        backing = zeros(4N)
        velocities = ntuple(c -> fill!(view(backing, (c-1)*N+1:c*N), c / 16), 3)
        ps = ParticleSet{3,Float64}(h.x, velocities, h.weight, h.id, h.tag, h.q, h.m)
        input = fill!(view(backing, 3N+1:4N), 1 / 32)
        @test all(v -> !Base.mightalias(input, v), ps.v)
        E, B = (input, input, input), ntuple(_ -> zeros(N), 3)
        reference, reference_mid = deepcopy(ps), map(copy, mid)
        push_gathered!(reference, map(copy, E), B, 0.5; xmid = reference_mid)
        @test push_gathered!(ps, E, B, 0.5; xmid = mid) === ps
        @test isequal(
            (ps.x..., ps.v..., mid...),
            (reference.x..., reference.v..., reference_mid...),
        )
        @test all(==(1 / 32), input)
    end
end
