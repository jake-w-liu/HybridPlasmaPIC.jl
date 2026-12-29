using Serialization, Test
let src = read(joinpath(@__DIR__, "probe.jl"), String)
    Base.include_string(@__MODULE__, first(split(src, "failures = Ref")), "probe.jl")
end
snapshot(st, ps) = deepcopy(H._checkpoint_state(st, ps))
function replay(T, d, δ)
    (; st, ps, w, target, r, z, t) = setup(T, d, δ)
    step!(st, ps, one(T))
    start = snapshot(st, ps)
    diagnostics = electrostatic_diagnostics(st, ps)
    @test st.last.events == !iszero(δ)
    @test st.nextid == (iszero(δ) ? 3 : 5)
    @test st.elastic.rng == r
    @test (st.rng == Xoshiro(612)) == iszero(δ)
    @test all(iszero, st.inner.E)
    @test iszero(st.elastic.last.bath_momentum[d])
    @test map(first, ps[1].v) == w
    @test diagnostics.neutral_remaining == 4 - !iszero(δ)
    mktempdir(@__DIR__) do path
        raw = joinpath(path, "raw.ser")
        archive = joinpath(path, "archive.ser")
        save_checkpoint(raw, st, ps)
        archive_run(archive, st, ps; rng_seed = 612)
        @test isequal(deserialize(raw), start)
        @test isequal(H.load_run(archive).state, start)
        step!(st, ps, T(1 / 8))
        later = snapshot(st, ps)
        for (reader, src) in ((load_checkpoint!, raw), (load_archive!, archive))
            fresh = setup(T, d, δ)
            reader(fresh.st, fresh.ps, src)
            @test isequal(start, snapshot(fresh.st, fresh.ps))
            @test isequal(diagnostics, electrostatic_diagnostics(fresh.st, fresh.ps))
            step!(fresh.st, fresh.ps, T(1 / 8))
            @test isequal(later, snapshot(fresh.st, fresh.ps))
        end
    end
    limited = setup(T, d, δ; hi = true)
    before = snapshot(limited.st, limited.ps)
    if iszero(δ)
        step!(limited.st, limited.ps, one(T))
        @test iszero(limited.st.last.events)
        @test limited.st.elastic.rng == r
        @test limited.st.rng == Xoshiro(612)
        @test limited.st.nextid == typemax(UInt64)
    else
        for _ = 1:2
            @test_throws "exhausted" step!(limited.st, limited.ps, one(T))
            @test isequal(before, snapshot(limited.st, limited.ps))
            @test !limited.st.busy[]
        end
    end
end
@testset "Independent continuation and rollback" begin
    for T in (Float32, Float64), d in (2, 3), δ in (-1, 0, 1)
        @testset "$T axis $d step $δ" begin
            replay(T, d, δ)
        end
    end
end
@show Int(Sys.maxrss())
