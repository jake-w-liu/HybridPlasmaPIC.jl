include("comparison.jl")
@testset "Versioned replay for a legacy subnormal impact" begin
    previous = :finite_mass_jacobi_impact_post_drift
    current = :finite_mass_jacobi_exact_subnormal_rate_post_drift
    for (loader, suffix) in ((load_checkpoint!, "bin"), (load_archive!, "archive"))
        st, ps, h = build(:subnormal)
        before = joinpath(root, "subnormal." * suffix)
        loader(st, ps, before)
        snapshot = H._checkpoint_state(st, ps)
        @test snapshot.source_policy === previous
        @test snapshot.last.events == 0
        @test_throws "selected primaries differ" H._validate_checkpoint_state(
            (; snapshot..., source_policy = current),
            st,
        )
        step!(st, ps, 0)
        @test isequal(H._checkpoint_state(st, ps), snapshot)
        for k = 1:2
            raw = joinpath(root, "rewritten-" * string(k) * "." * suffix)
            suffix == "bin" ? save_checkpoint(raw, st, ps) : archive_run(raw, st, ps; rng_seed = 8)
            restored, es, _ = build(:subnormal)
            loader(restored, es, raw)
            @test isequal(H._checkpoint_state(restored, es), H._checkpoint_state(st, ps))
            k == 2 && break
            step!(restored, es, h)
            step!(st, ps, h)
            @test H._checkpoint_state(st, ps).source_policy === current
            @test isequal(H._checkpoint_state(restored, es), H._checkpoint_state(st, ps))
        end
        regular, es, h = build(:impact)
        step!(regular, es, h)
        ordinary = H._checkpoint_state(regular, es)
        @test ordinary.source_policy === previous
        @test_throws "expected a subnormal rate" H._validate_checkpoint_state(
            (; ordinary..., source_policy = current),
            regular,
        )
    end
end
