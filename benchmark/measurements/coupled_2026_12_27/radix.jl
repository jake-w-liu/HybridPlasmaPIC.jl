# In fresh Julia processes run write DIR and check DIR. The latter trains
# FFTW immediately before constructing each native grid. Run cost separately.
using HybridPlasmaPIC, FFTW, Random, SHA, Serialization
Base.Experimental.@compiler_options optimize = 0 infer = false
const H = HybridPlasmaPIC
include("../../source_restart.jl")
Threads.nthreads() == 1 || error("Use one Julia thread")
FFTW.set_num_threads(1)

# Name, model or composition, grid, shape and expected schema.
const PROFILES = (
    (:line, EMPIC1D, (64,), CIC(), 28),
    (:generic, EMPIC, (8,), TSC(), 29),
    (:plane, EMPIC, (8, 4), PCS(), 30),
    (:box, EMPIC, (4, 2, 8), PCS(), 31),
    (:corrected_box, EMPIC, (4, 2, 8), CIC(), 32),
    (:corrected_plane, EMPIC, (8, 4), TSC(), 33),
    (:long, EMPIC1D, (1024,), PCS(), 34),
    (:corrected_line, EMPIC, (64,), PCS(), 35),
    (:radiation, RadiatingEMPICStepper, (8,), CIC(), 28),
    (:collisions, CollisionalEMPICStepper, (8,), TSC(), 29),
)

function grid(T, n, train)
    FFTW.forget_wisdom()
    if train
        scratch = zeros(Complex{T}, n)
        plan_fft!(scratch; flags = FFTW.MEASURE)
        plan_ifft!(scratch; flags = FFTW.MEASURE)
    end
    return FourierGrid(n, ntuple(d -> T(3 / 2^d), length(n)))
end

function probe(g)
    rand!(Xoshiro(1), g.cbuf)
    modes = copy(g.plan * g.cbuf)
    back = g.iplan * g.cbuf
    return bytes2hex(sha256(collect(reinterpret(UInt8, [vec(modes); vec(back)]))))[1:16]
end

function build(profile, g, h, fixed)
    _, model, _, shape, schema = profile
    T = typeof(h)
    pair = schema < 32 ? :projected_euler_heun_v1 : :projected_euler_heun_icn_v1
    domain = shape isa PCS ? :pcs_continuous_v1 : :cic_tsc_continuous_v1
    x = isodd(schema) ? (1, 2) : 1
    control = (;
        pair,
        metric = :component_max_v1,
        domain,
        atol = (; x, v = 1, E = 1, B = 1, clock = 32eps(T)),
        rtol = (x = 0, v = 0, E = 0, B = 0, clock = 0),
        h_min = h / 16,
        h_max = h,
        max_trials = 1024,
        max_force_evals = 100_000,
        max_deposits = 1_000_000,
        max_fft_calls = 100_000,
        max_report_cells = 2_000_000,
    )
    error_control = fixed ? (; control..., spectral_plan = :fixed_radix2_v1) : control
    rng = Xoshiro(30)
    rows = [ParticleSet{length(g.n),T}(16; q, m) for (q, m) in ((-1, 1), (1, 4))]
    for row in rows
        row.weight .= T(1 / 16)
        for (x, L) in zip(row.x, g.L)
            rand!(rng, x)
            x .*= L
        end
        for v in (model === EMPIC1D ? row.v[1:2] : row.v)
            rand!(rng, v)
            v .= (v .- T(1 / 2)) ./ 4
        end
    end
    relativistic = model === RadiatingEMPICStepper
    maker = model === EMPIC1D ? EMPIC1D : EMPIC
    opts = (; c = 1, shape, species_dt = [2h, 3h], event_budget = 32, error_control, relativistic)
    es = maker(g, rows; opts...)
    # Resolve the two branch positions even on the finest Float32 line.
    fill!(model === EMPIC1D ? es.Ex : es.E[1], T(4))
    transverse = model === EMPIC1D ? es.Ey : es.E[2]
    rand!(rng, transverse)
    transverse ./= 16
    if model === RadiatingEMPICStepper
        st = model(es, rows; dt = h, radiation_coefficients = (1 / 8, 1 / 16))
        return init!(st, rows), rows
    elseif model === CollisionalEMPICStepper
        st = model(
            es,
            rows;
            dt = h,
            collision_velocity_policy = :full_time_endpoint,
            coulomb_log = 1.5,
            epsilon0 = 1 / 4,
            weight_to_number = 1 / 4,
            u_floor = 1e-2,
            rng = Xoshiro(5),
        )
        return init!(st, rows), rows
    end
    return init_empic!(es, rows), rows
end

inner(st) = hasproperty(st, :inner) ? st.inner : st
function advance!(run, h)
    if hasproperty(first(run), :inner)
        step!(run..., h)
    else
        step_empic!(run..., h)
    end
end

function produce(path, profile, g, h)
    native = probe(g)
    run = build(profile, g, h, true)
    fixed = probe(inner(first(run)).g)
    advance!(run, h)
    save_checkpoint(path, run...)
    archive_run(path * ".archive", run...; rng_seed = 30, normalization = "c=1")
    state = inner(deserialize(path))
    schema = state.schema_version
    schema == last(profile) || error("Unexpected coupled schema")
    interval = only(state.coupled_phase.report.intervals)
    !isequal(interval.low.fields.rho_np1, interval.high.fields.rho_np1) ||
        error("Test requires distinct charge deposits")
    advance!(run, h)
    serialize(path * ".witness", (; native, fixed, next = H._checkpoint_state(run...)))
    println((;
        case = basename(path),
        schema,
        native,
        fixed,
        calls = state.coupled_phase.costs.fft_calls,
    ))
end

function check(path, profile, g, h)
    expected = deserialize(path)
    witness = deserialize(path * ".witness")
    native = probe(g)
    for (load!, file) in ((load_checkpoint!, path), (load_archive!, path * ".archive"))
        run = build(profile, g, h, true)
        probe(inner(first(run)).g) == witness.fixed || error("Fixed arithmetic changed")
        load!(run..., file)
        same(expected, H._checkpoint_state(run...)) || error("Different restored values")
        advance!(run, h)
        same(witness.next, H._checkpoint_state(run...)) || error("Different continuation")
    end
    println((; case = basename(path), native, changed = native != witness.native, continued = 2))
end

function costs(profile, g, h)
    function trial(fixed)
        built = @timed build(profile, g, h, fixed)
        call = @timed advance!(built.value, h)
        counters = first(built.value).collection.schedule.phase.costs
        return (;
            init_ms = 1000built.time,
            init_bytes = built.bytes,
            step_ms = 1000call.time,
            step_bytes = call.bytes,
            counters,
        )
    end
    native, fixed = trial(false), trial(true)
    native.counters == fixed.counters || error("Different cost counters")
    GC.gc()
    for k = 1:9, flag in (isodd(k) ? (false, true) : (true, false))
        run = trial(flag)
        run.counters == native.counters || error("Different cost counters")
        println((; profile = first(profile), T = typeof(h), k, fixed = flag, run...))
    end
end

function main(mode, directory = "")
    mode in ("write", "check", "cost") || error("Use write DIR, check DIR or cost")
    mode == "write" && mkdir(directory)
    if Sys.iswindows() && mode == "cost"
        thread = ccall((:GetCurrentThread, "kernel32"), Ptr{Cvoid}, ())
        previous = ccall(
            (:SetThreadAffinityMask, "kernel32"),
            UInt,
            (Ptr{Cvoid}, UInt),
            thread,
            UInt(1) << 5,
        )
        iszero(previous) && error("Could not select logical CPU 5")
    end
    println((; mode, julia = VERSION, cpu = Sys.cpu_info()[1].model, fftw = Base.pkgversion(FFTW)))
    for T in (Float32, Float64), profile in PROFILES
        name, _, n = profile
        mode == "cost" && !(name in (:line, :plane, :corrected_box, :long)) && continue
        g = grid(T, n, mode == "check")
        h = T(1 / (8 * maximum(n)))
        path = joinpath(directory, string(name, "-", T))
        if mode == "write"
            produce(path, profile, g, h)
        elseif mode == "check"
            check(path, profile, g, h)
        else
            costs(profile, g, h)
        end
        flush(stdout)
    end
end

if abspath(PROGRAM_FILE) == @__FILE__
    main(ARGS...)
end
