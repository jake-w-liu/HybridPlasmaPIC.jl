# In separate Julia processes, run "write DIR" and "check DIR" with one thread.
# A changed FFTW plan can change a rounded stage and legitimately prevent replay.
using HybridPlasmaPIC, FFTW, Random, Serialization, SHA
Base.Experimental.@compiler_options optimize = 0 infer = false
const H = HybridPlasmaPIC
include("../../source_restart.jl")
Threads.nthreads() == 1 || error("Use one Julia thread")
FFTW.set_num_threads(1)

function grid(T, n, measure)
    FFTW.forget_wisdom()
    if measure
        # Train FFTW only in this process. The solver still constructs its own
        # FourierGrid, so test the plans the grid actually received.
        buffer = zeros(Complex{T}, n)
        plan_fft!(buffer; flags = FFTW.MEASURE)
        plan_ifft!(buffer; flags = FFTW.MEASURE)
    end
    return FourierGrid((n,), (one(T),))
end

function fingerprint(g)
    rand!(Xoshiro(1), g.cbuf)
    forward = copy(g.plan * g.cbuf)
    back = g.iplan * g.cbuf
    return bytes2hex(sha256(collect(reinterpret(UInt8, [forward; back]))))[1:16]
end

function build(Model, g, h)
    T = typeof(h)
    rng = Xoshiro(30)
    rows = [ParticleSet{1,T}(16; q, m) for (q, m) in ((-1, 1), (1, 4))]
    for p in rows
        p.weight .= T(1 / 16)
        rand!(rng, p.x[1])
        for v in p.v[1:2]
            rand!(rng, v)
            v .= (v .- T(1 / 2)) ./ 4
        end
    end
    planar = Model === EMPIC1D
    shape = planar ? CIC() : PCS()
    error_control = (
        pair = planar ? :projected_euler_heun_v1 : :projected_euler_heun_icn_v1,
        metric = :component_max_v1,
        domain = planar ? :cic_tsc_continuous_v1 : :pcs_continuous_v1,
        atol = (x = 1, v = 1, E = 1, B = 1, clock = 32eps(T)),
        rtol = (x = 0, v = 0, E = 0, B = 0, clock = 0),
        h_min = h / 16,
        h_max = h,
        max_trials = 1024,
        max_force_evals = 100_000,
        max_deposits = 1_000_000,
        max_fft_calls = 100_000,
        max_report_cells = 2_000_000,
    )
    opts = (; c = 1, shape, species_dt = [2h, 3h], event_budget = 32, error_control)
    es = Model(g, rows; opts...)
    transverse = planar ? es.Ey : es.E[2]
    rand!(rng, transverse)
    transverse ./= 16
    init_empic!(es, rows)
    return es, rows
end

function write_case(path, model, g, h, signature)
    run = build(model, g, h)
    step_empic!(run..., h)
    save_checkpoint(path, run...)
    archive_run(path * ".archive", run...; rng_seed = 30, normalization = "epsilon0=c=1")
    state = deserialize(path)
    trial = only(state.coupled_phase.report.intervals)
    distinct = !isequal(trial.low.fields.rho_np1, trial.high.fields.rho_np1)
    step_empic!(run..., h)
    serialize(path * ".witness", (; signature, next = H._checkpoint_state(run...)))
    println((; case = basename(path), signature, distinct, schema = state.schema_version))
end

function read_case(path, model, g, h, signature, measure)
    expected = deserialize(path)
    witness = deserialize(path * ".witness")
    matching = signature == witness.signature
    results = map(((load_checkpoint!, path), (load_archive!, path * ".archive"))) do (load!, file)
        run = build(model, g, h)
        start = H._checkpoint_state(run...)
        try
            load!(run..., file)
        catch ex
            measure &&
                !matching &&
                ex isa ArgumentError &&
                occursin("coupled accepted trial differs from canonical", ex.msg) || rethrow()
            same(start, H._checkpoint_state(run...)) || error("Failed load changed destination")
            return :rejected
        end
        same(expected, H._checkpoint_state(run...)) || error("Different restored values")
        step_empic!(run..., h)
        same(witness.next, H._checkpoint_state(run...)) || error("Different continuation")
        return :continued
    end
    allequal(results) || error("Raw and archive readers disagreed")
    println((; case = basename(path), measure, signature, matching, results))
end

function main(mode, directory)
    mode in ("write", "check") || error("Use write DIR or check DIR")
    mode == "write" && mkdir(directory)
    println((;
        mode,
        julia = VERSION,
        cpu = Sys.cpu_info()[1].model,
        fftw = Base.pkgversion(FFTW),
        spectral = Base.pkgversion(H.SpectralOperators),
    ))
    for T in (Float32, Float64), n in (8, 12, 64, 100, 1024)
        h = T(1 / (8 * nextpow(2, n)))
        for measure in (false, true)
            measure && mode == "write" && continue
            g = grid(T, n, measure)
            signature = fingerprint(g)
            for model in (EMPIC1D, EMPIC)
                path = joinpath(directory, string(nameof(model), "-", T, "-", n))
                if mode == "write"
                    write_case(path, model, g, h, signature)
                else
                    read_case(path, model, g, h, signature, measure)
                end
                flush(stdout)
            end
        end
    end
end

main(ARGS...)
