include("direct_support.jl")
using Serialization
include(joinpath(pwd(), "benchmark", "source_restart.jl"))
Base.Experimental.@compiler_options optimize = 0 compile = min infer = false
function example(T, kind)
    q = nextfloat(zero(T))
    zero_draw = Xoshiro(1, 0, 1, 0)
    if kind === :legacy
        y, z, rate, h =
            T === Float32 ? (1, 9, 9q, T(0.0061350847)) : (1, 2, 15q, T(0.014907119849998597))
        gas = (; nσ = rate, mass = 1, velocity = (0, 0, 0), rng = zero_draw)
        run = fresh(T, [(0, y, z)], gas)
    elseif kind === :roundeddifference
        h = T(4 / 5)
        gas = (;
            inventory = 16,
            cross_section = q,
            thermal_energy = 0,
            mass = 1,
            velocity = (0, eps(T) / 64, 0),
            rng = zero_draw,
        )
        run = fresh(T, [(0, 5 / 128, 0)], gas)
    elseif kind === :intermediate
        h = T(4 / 5)
        gas = (; nσ = q, mass = 1, velocity = (0, eps(T) / 4, 0), rng = zero_draw)
        run = fresh(T, [(0, 5 / 8, 0)], gas)
    elseif kind === :tagged
        h = one(T)
        gas = (; nσ = q, mass = 1, velocity = (0, -eps(T) / 8, 0), rng = zero_draw)
        run = fresh(T, [(0, 1 / 2, 0)], gas)
    elseif kind === :prescribed
        h = one(T) / 4
        gas = (; nσ = 64, mass = 2, velocity = (0, 0, 0), rng = Xoshiro(42))
        run = fresh(T, [(0, 1, 0), (0, 2, 0)], gas)
    else
        h = one(T) / 4
        gas = (;
            inventory = 64,
            cross_section = 1,
            thermal_energy = 5,
            mass = 2,
            velocity = (T(0.1), T(-0.2), T(0.3)),
            rng = Xoshiro(42),
        )
        run = fresh(T, [(0, 1, 0), (0, 2, 0)], gas; stock = 12, cross = 64, binding = T(0.001))
    end
    return run, h
end
function history(T, kind, mode)
    run, h = example(T, kind)
    step!(run..., h)
    record = H._checkpoint_state(run...)
    changed = record.last_elastic != H._zero_ionizing_es_elastic_exchange()
    root = joinpath(@__DIR__, "checkpoints")
    mkpath(root)
    base = joinpath(root, "$T-$kind")
    println("type=$T kind=$kind mode=$mode changed=$changed policy=$(record.source_policy)")
    if mode === :write
        @assert changed
        if kind === :intermediate
            @assert record.source_policy ===
                    :elastic_exact_subnormal_depth_then_ionization_post_drift
        elseif kind === :tagged
            @assert record.source_policy ===
                    :elastic_exact_relative_depth_then_ionization_post_drift
        end
        save_checkpoint(base, run...)
        archive_run(base * ".arc", run...; rng_seed = 9)
        serialize(base * ".diag", electrostatic_diagnostics(run...))
        step!(run..., T(1 / 8))
        save_checkpoint(base * ".next", run...)
        return nothing
    end
    @test changed == (kind ∉ (:legacy, :roundeddifference, :intermediate))
    if kind === :prescribed
        bad =
            (; record..., source_policy = :elastic_exact_subnormal_depth_then_ionization_post_drift)
        serialize(base * ".bad", bad)
        dest = first(example(T, kind))
        before = H._checkpoint_state(dest...)
        @test_throws "invalid elastic depth policy" load_checkpoint!(dest..., base * ".bad")
        @test same(before, H._checkpoint_state(dest...))
    end
    if kind === :intermediate
        saved = deserialize(base)
        altered = merge(
            saved,
            (; source_policy = :elastic_exact_relative_depth_then_ionization_post_drift),
        )
        dest = first(example(T, kind))
        before = H._checkpoint_state(dest...)
        @test_throws "possible collision" H._restore_checkpoint_state!(dest..., altered)
        @test same(before, H._checkpoint_state(dest...))
    end
    for (loader, p) in ((load_checkpoint!, base), (load_archive!, base * ".arc"))
        dest = first(example(T, kind))
        loader(dest..., p)
        @test same(deserialize(base), H._checkpoint_state(dest...))
        @test same(deserialize(base * ".diag"), electrostatic_diagnostics(dest...))
        step!(dest..., zero(T))
        @test same(deserialize(base), H._checkpoint_state(dest...))
        step!(dest..., T(1 / 8))
        @test same(deserialize(base * ".next"), H._checkpoint_state(dest...))
    end
    return nothing
end
