include("maxwell.jl")
@testset "Old and current thermal target histories" begin
    for T in (Float32, Float64)
        a = datum(T, 1)
        for kind in (:bath, :cell), hit in (true, false), source in ("old", "new")
            stem = joinpath(first(ARGS), source, "$T-$kind-1-$hit")
            old = source == "old"
            raw = deserialize(stem * ".raw")
            tag = raw.source_policy
            reference = make(T, kind, a, hit)
            load_checkpoint!(reference..., stem * ".raw")
            @test isequal(H._checkpoint_state(reference...), raw)
            @test reference[1].last.events == xor(old, hit)
            @test reference[1].resolved_thermal_drift != old
            if !old && hit
                @test map(last, reference[2][1].v) == a.target
                @test map(last, reference[2][2].v) == a.target
                @test reference[1].last.binding == Q(a.loss)
            end
            restored = make(T, kind, a, hit)
            load_archive!(restored..., stem * ".archive")
            @test isequal(H._checkpoint_state(restored...), raw)
            opposite = old ? "new" : "old"
            other = deserialize(joinpath(first(ARGS), opposite, "$T-$kind-1-$hit.raw"))
            @test other.source_policy !== tag
            broken = merge(raw, (source_policy = other.source_policy,))
            dest = make(T, kind, a, hit)
            step!(dest..., T(0.25))
            untouched = H._checkpoint_state(dest...)
            serialize(stem * ".broken", broken)
            @test_throws ArgumentError load_checkpoint!(dest..., stem * ".broken")
            @test isequal(H._checkpoint_state(dest...), untouched)
            for t in (zero(T), T(1 / 8), T(1 / 4))
                step!(reference..., t)
                step!(restored..., t)
                @test isequal(H._checkpoint_state(reference...), H._checkpoint_state(restored...))
            end
        end
    end
end
@show Sys.maxrss()
