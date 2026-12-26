# Exercise every earlier coupled schema. Run write DIR with a pre-radix
# project and check DIR with the new reader, using the same dependencies.
using HybridPlasmaPIC, FFTW, Random, Serialization, SHA
Base.Experimental.@compiler_options optimize = 0 infer = false
const H = HybridPlasmaPIC
include("../../source_restart.jl")
Threads.nthreads() == 1 || error("Use one Julia thread")
FFTW.set_num_threads(1)

function line(schema)
    extra = schema >= 16
    number = extra ? schema - 12 : schema
    layout = number >= 12 ? number - 12 : (number - 4) ÷ 2
    pair = extra ? :projected_euler_heun_icn_v1 : :projected_euler_heun_v1
    domain = layout < 2 ? :cic_tsc_continuous_v1 : :pcs_continuous_v1
    x = isodd(layout) ? (1, 2) : 1
    shape = layout < 2 ? CIC() : PCS()
    plan = if number >= 12
        (; extended_spectral_range = :integer_fft_v1)
    elseif isodd(number)
        (; extended_spectral_range = true)
    else
        (;)
    end
    error_control = (;
        pair,
        metric = :component_max_v1,
        domain,
        atol = (; x, v = 1, E = 1, B = 1, clock = 1e-12),
        rtol = (x = 0, v = 0, E = 0, B = 0, clock = 0),
        h_min = 1 / 1024,
        h_max = 1 / 64,
        max_trials = 128,
        max_force_evals = 10_000,
        max_deposits = 100_000,
        max_fft_calls = 10_000,
        max_report_cells = 1_000_000,
        plan...,
    )
    rng = Xoshiro(33)
    species = [ParticleSet{1,Float64}(4; q, m) for (q, m) in ((-1, 1), (1, 4))]
    for p in species
        p.weight .= 1 / 4
        rand!(rng, p.x[1])
        for v in p.v[1:2]
            rand!(rng, v)
            v ./= 4
        end
    end
    model = isodd(layout) ? EMPIC : EMPIC1D
    options = (; c = 1, shape, species_dt = [1 / 32, 1 / 16], event_budget = 32, error_control)
    es = model(FourierGrid((8,), (1.0,)), species; options...)
    rand!(rng, model === EMPIC ? es.E[2] : es.Ey)
    return init_empic!(es, species), species
end

function main(mode, directory)
    mode in ("write", "check") || error("Use write DIR or check DIR")
    mode == "write" && mkdir(directory)
    source = joinpath(pkgdir(H), "src", "models", "empic_coupled_error_control.jl")
    println((; mode, julia = VERSION, source = bytes2hex(open(sha256, source))))
    for schema = 4:27
        FFTW.forget_wisdom()
        path = joinpath(directory, string(schema))
        if mode == "write"
            run = line(schema)
            step_empic!(run..., 1 / 64)
            save_checkpoint(path, run...)
            archive_run(path * ".archive", run...; rng_seed = 33, normalization = "c=1")
            serialize(path * ".diagnostics", electromagnetic_diagnostics(run...))
            step_empic!(run..., 1 / 64)
            serialize(path * ".next", H._checkpoint_state(run...))
        else
            build_run = () -> line(schema)
            for (restore!, file) in ((load_checkpoint!, path), (load_archive!, path * ".archive"))
                run = build_run()
                restore!(run..., file)
                same(deserialize(path), H._checkpoint_state(run...)) || error("Changed state")
                same(deserialize(path * ".diagnostics"), electromagnetic_diagnostics(run...)) ||
                    error("Changed diagnostics")
                step_empic!(run..., 1 / 64)
                same(deserialize(path * ".next"), H._checkpoint_state(run...)) ||
                    error("Changed continuation")
            end
        end
        s = deserialize(path)
        s.schema_version == schema || error("Unexpected schema")
        println((; schema, integrator = s.integrator, digest = bytes2hex(open(sha256, path))))
        flush(stdout)
    end
end

main(ARGS...)
