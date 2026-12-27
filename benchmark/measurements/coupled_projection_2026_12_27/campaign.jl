# Historical and new source arithmetic each have 32 distinct schema numbers.
using HybridPlasmaPIC, FFTW, Serialization, SHA, Test
const H = HybridPlasmaPIC
include("../../source_restart.jl")
Threads.nthreads() == 1 || error("Use one Julia thread")
FFTW.set_num_threads(1)

function profile(T, base, stable)
    fixed = base >= 28
    corrected = fixed ? base >= 32 : base >= 16
    code = fixed ? base - 28 - 4corrected : base - 12corrected
    layout = fixed ? code : code >= 12 ? code - 12 : (code - 4) ÷ 2
    pair = corrected ? :projected_euler_heun_icn_v1 : :projected_euler_heun_v1
    domain = layout < 2 ? :cic_tsc_continuous_v1 : :pcs_continuous_v1
    shape = layout >= 2 ? PCS() : corrected ? TSC() : CIC()
    plan = if fixed
        (; spectral_plan = :fixed_radix2_v1)
    elseif code >= 12
        (; extended_spectral_range = :integer_fft_v1)
    elseif isodd(code)
        (; extended_spectral_range = true)
    else
        (;)
    end
    x = isodd(layout) ? (1,) : 1
    policy = stable ? (; source_projection = :stable_v1) : (;)
    error_control = (;
        pair,
        metric = :component_max_v1,
        domain,
        atol = (; x, v = 1, E = 64, B = 1, clock = 1e-5),
        rtol = (x = 0, v = 0, E = 0, B = 0, clock = 0),
        h_min = 1 / 1024,
        h_max = 1 / 32,
        max_trials = 128,
        max_force_evals = 10_000,
        max_deposits = 100_000,
        max_fft_calls = 10_000,
        max_report_cells = 1_000_000,
        plan...,
        policy...,
    )
    ps = ParticleSet{1,T}(1; q = 1, m = 1)
    ps.weight[1] = zero(T)
    ps.x[1][1] = T(1 / 4)
    st = EMPIC(
        FourierGrid((4,), (one(T),)),
        [ps];
        shape,
        c = 1,
        species_dt = [1 / 8],
        event_budget = 64,
        error_control,
    )
    A = T === Float32 ? ldexp(T(1 + 70 / 256), 28) : ldexp(T(1 + 76 / 256), 57)
    st.E[1] .= T[0, A, 0, -A]
    return st, [ps]
end

function sample(T, base, stable, writer, dir)
    FFTW.forget_wisdom()
    schema = base + 32stable
    path = joinpath(dir, string(T, "_", schema))
    h = T(1 / 32)
    if writer
        st, species = profile(T, base, stable)
        init_empic!(st, species)
        @test maximum(abs, st.E[1]) == (stable ? 0 : 32)
        step_empic!(st, species, h)
        v = only(species).v[1][1]
        @test stable ? iszero(v) : abs(v) >= T(1 / 2)
        save_checkpoint(path, st, species)
        archive_run(path * ".archive", st, species; rng_seed = 0)
        diagnostics = electromagnetic_diagnostics(st, species)
        serialize(path * ".diagnostics", diagnostics)
        step_empic!(st, species, h)
        serialize(path * ".next", H._checkpoint_state(st, species))
        println((; T, schema, v, fft = diagnostics.cumulative_costs.fft_calls))
    else
        saved = deserialize(path)
        next = deserialize(path * ".next")
        for (load!, file) in ((load_checkpoint!, path), (load_archive!, path * ".archive"))
            run = profile(T, base, stable)
            load!(run..., file)
            @test same(saved, H._checkpoint_state(run...))
            @test same(deserialize(path * ".diagnostics"), electromagnetic_diagnostics(run...))
            step_empic!(run..., h)
            @test same(next, H._checkpoint_state(run...))
            other = profile(T, base, !stable)
            before = H._checkpoint_state(other...)
            @test_throws ArgumentError load!(other..., file)
            @test same(before, H._checkpoint_state(other...))
        end
        println((; T, schema, replayed = true))
    end
    @test deserialize(path).schema_version == schema
    flush(stdout)
end

function main(mode, dir)
    mode in ("historical", "new", "check") || error("Use historical|new|check DIR")
    source = joinpath(pkgdir(H), "src", "models", "empic_coupled_error_control.jl")
    println((; mode, julia = VERSION, controller = bytes2hex(open(sha256, source))))
    policies = mode == "check" ? (false, true) : (mode == "new",)
    @testset "Coupled projection histories" begin
        for stable in policies, T in (Float32, Float64), base = 4:35
            sample(T, base, stable, mode != "check", dir)
        end
    end
    println((; peak = Sys.maxrss()))
end
main(ARGS...)
