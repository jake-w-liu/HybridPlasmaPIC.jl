# PIC-005: complete coupled controller calls through integer spectral recovery.
#
#   julia --startup-file=no --threads=1 --project=. benchmark/empic_coupled_range.jl
# Add --history CHECKOUT to test both restart formats from fd3c0d99 instead.
#
# Multiply every weight and mass by s = 2^k. Charge per marker is unchanged, so
# rho, J, E and B scale by s while q E / m, and therefore every orbit, does not.
# Scaling the two absolute field tolerances by s keeps each accept decision.
# An ordinary run at k = 0 is thus a reference for the whole nonlinear call.
#
# Both runs round independently. Each of N intervals applies three projections,
# and initialization applies one. Each has a normwise target of 64 eps, so the
# gate is 64 (3N + 1) eps times the largest reference value, plus one subnormal
# spacing per projection. It was fixed before the first run.
using HybridPlasmaPIC

const H = HybridPlasmaPIC
const PROFILES = (
    planar = (model = EMPIC1D, n = (12,), shape = CIC()),
    line = (model = EMPIC, n = (5,), shape = CIC()),
    plane = (model = EMPIC, n = (6, 5), shape = CIC()),
    box = (model = EMPIC, n = (6, 5, 5), shape = CIC()),
    cubic = (model = EMPIC, n = (6, 5, 5), shape = PCS()),
)
# The outer exponents leave the native transform range. The middle one does not
# and checks the scaling argument on the ordinary path. The upper end of that
# range falls with the cell count, so small grids need a larger exponent. Their
# largest charge density is between 1/4 and 1 at k = 0.
function exponents(::Type{T}, n) where {T}
    lower, middle, upper = T === Float32 ? (-118, -30, 115) : (-1010, -500, 1010)
    native = exponent(last(H._em_density_transform_bounds(T, prod(n))))
    return (lower, middle, max(upper, native + 4))
end
const CALL = 1 / 32

function control(::Type{T}, s, shape, policy; population = false) where {T}
    tol = T(1 / 4)
    x = population ? (tol, tol / 2) : tol
    return (;
        pair = :projected_euler_heun_v1,
        metric = :component_max_v1,
        domain = shape isa PCS ? :pcs_continuous_v1 : :cic_tsc_continuous_v1,
        atol = (x = x, v = tol, E = tol * s, B = tol * s, clock = T(128) * eps(T)),
        rtol = (x = zero(T), v = zero(T), E = zero(T), B = zero(T), clock = zero(T)),
        h_min = T(1 / 4096),
        h_max = T(1 / 64),
        max_trials = 128,
        max_force_evals = 100_000,
        max_deposits = 1_000_000,
        max_fft_calls = 100_000,
        max_report_cells = 2_000_000,
        (policy === nothing ? (;) : (; extended_spectral_range = policy))...,
    )
end

function build(::Type{T}, profile, k, policy; initialize = true, population = false) where {T}
    (; model, n, shape) = profile
    D = length(n)
    s = ldexp(one(T), k)
    g = FourierGrid(n, T.(n))
    electrons = ParticleSet{D,T}(2; q = T(-2), m = T(3) * s)
    ions = ParticleSet{D,T}(1; q = one(T), m = T(5) * s)
    for d = 1:D
        electrons.x[d] .= T[7/32, 19/32] .* T(n[d])
        ions.x[d] .= T(21 / 32) * T(n[d])
    end
    electrons.weight .= s / 4
    ions.weight .= s
    for c = 1:2
        electrons.v[c] .= T[1/8, -3/32] ./ T(c)
        ions.v[c] .= T(-1 / 16) / T(c)
    end
    if model === EMPIC
        electrons.v[3] .= T(1 / 64)
    end
    species = [electrons, ions]
    state = model(
        g,
        species;
        c = one(T),
        shape,
        species_dt = T[1/2, 3/4],
        event_budget = 256,
        error_control = control(T, s, shape, policy; population),
    )
    electric, magnetic = model === EMPIC ? (state.E[2], state.B[3]) : (state.Ey, state.Bz)
    for I in CartesianIndices(g.n)
        phase = 2 * (I[1] - 1) / n[1]
        electric[I] = s * T(cospi(phase) / 16)
        magnetic[I] = s * T(sinpi(phase) / 32)
    end
    initialize && init_empic!(state, species)
    return state, species
end

sources(state::EMPIC) = (state.rho_np1, state.J...)
sources(state::EMPIC1D) = (state.rho_np1, state.Jx, state.Jy)
fields(state::EMPIC) = (state.E..., state.B...)
fields(state::EMPIC1D) = (state.Ex, state.Ey, state.Bz)
orbits(species) = Tuple(a for ps in species for a in (ps.x..., ps.v...))
bits(state, species) = map(copy, (fields(state)..., sources(state)..., orbits(species)...))

function outside_native_range(state)
    bounds = H._em_density_transform_bounds(eltype(state.rho_np1), length(state.rho_np1))
    return any(a -> any(x -> H._em_density_transform_lost_range(x, bounds), a), sources(state))
end

rational(x) = Rational{BigInt}(x)

# Compare a / s with the reference in exact arithmetic.
function scaled_error(arrays, reference, s)
    return maximum(zip(arrays, reference)) do (a, b)
        maximum(i -> abs(rational(a[i]) / s - rational(b[i])), eachindex(a, b); init = rational(0))
    end
end

function status_bytes(key)
    for line in eachline("/proc/self/status")
        startswith(line, key) && return 1024 * parse(Int, split(line)[2])
    end
    error("Missing $key in /proc/self/status")
end

function restart_matches(::Type{T}, profile, k, policy, state, species) where {T}
    return mktempdir() do directory
        path = joinpath(directory, "coupled")
        save_checkpoint(path, state, species)
        other, rows = build(T, profile, k, policy; initialize = false)
        load_checkpoint!(other, rows, path)
        step_empic!(state, species, T(CALL))
        step_empic!(other, rows, T(CALL))
        return isequal(bits(state, species), bits(other, rows))
    end
end

function child(precision, name, exponent, policy_name)
    T = precision == "Float32" ? Float32 : precision == "Float64" ? Float64 : error(precision)
    policy_name in ("integer", "banded") || error("Unknown spectral policy $policy_name")
    policy = policy_name == "integer" ? :integer_fft_v1 : true
    profile, k = getproperty(PROFILES, Symbol(name)), parse(Int, exponent)
    rehearsal = build(T, profile, k, policy)
    step_empic!(rehearsal..., T(CALL))
    state, species = build(T, profile, k, policy)
    GC.gc()
    warm = status_bytes("VmHWM:")
    sample = @timed step_empic!(state, species, T(CALL))
    peak = status_bytes("VmHWM:")
    iszero(sample.compile_time + sample.recompile_time) || error("Compilation in the sample")
    phase = state.collection.schedule.phase
    costs, intervals = phase.costs, length(phase.report.intervals)
    recovered = outside_native_range(state)
    replay = restart_matches(T, profile, k, policy, state, species)

    reference, rows = build(T, profile, 0, policy)
    step_empic!(reference, rows, T(CALL))
    same_path = length(reference.collection.schedule.phase.report.intervals) == intervals
    step_empic!(reference, rows, T(CALL))
    outside_native_range(reference) && error("The reference left the native range")
    s = rational(2)^k
    field_like(st) = (fields(st)..., sources(st)...)
    largest = maximum(a -> maximum(abs, a), (field_like(reference)..., orbits(rows)...))
    field_error = scaled_error(field_like(state), field_like(reference), s)
    orbit_error = scaled_error(orbits(species), orbits(rows), rational(1))
    projections = 3 * 2 * intervals + 1
    round_off = 64 * projections * rational(eps(T)) * rational(largest)
    gate = round_off + projections * rational(nextfloat(zero(T))) / s
    accurate = max(field_error, orbit_error) <= gate
    allocations = Base.gc_alloc_count(sample.gcstats)
    cost = (; sample.time, sample.bytes, allocations, warm, peak)
    errors = (; field = Float64(field_error), orbit = Float64(orbit_error), gate = Float64(gate))
    println((; T, name, k, policy, intervals, recovered, replay, same_path, costs))
    println((; T, name, k, policy, cost, errors, accurate))
    outer = exponents(T, profile.n)[[1, 3]]
    ok = replay && same_path && recovered == (k in outer)
    # The banded policy documents a cancellation limit, so only its replay and
    # admission are gated. Its measured error is retained for comparison.
    policy === true || (ok &= accurate)
    println("RESULT ", ok)
    return nothing
end

function main()
    root = dirname(@__DIR__)
    julia = `$(Base.julia_cmd()) --startup-file=no --threads=1 --project=$root`
    head = readchomp(`git -C $root rev-parse HEAD`)
    println((; julia = VERSION, cpu = Sys.CPU_NAME, head))
    failures = String[]
    for T in (Float32, Float64), (name, profile) in pairs(PROFILES)
        for (position, k) in enumerate(exponents(T, profile.n)),
            policy in (name === :box && position != 2 ? ("integer", "banded") : ("integer",))

            command = `$julia $(@__FILE__) --child $(string(T)) $(string(name)) $k $policy`
            output = read(ignorestatus(command), String)
            print(output)
            flush(stdout)
            occursin("RESULT true", output) || push!(failures, "$T $name 2^$k $policy")
        end
    end
    isempty(failures) || error("Coupled range failures: $failures")
    return nothing
end

const WRITER = "fd3c0d991cb4a3c1e44e512072a1cc0aa7eca720"
revision(root) = readchomp(`git -C $root rev-parse HEAD`)

# The older policies had two stencil domains, optional population tolerances
# and an optional banded FFTW recovery. Exercise the latter outside native range.
function historical(model, schema, writing)
    shape = schema >= 8 ? PCS() : CIC()
    population = schema in (6, 7, 10, 11)
    k, policy = isodd(schema) ? (-1010, true) : (0, nothing)
    profile = (; model, n = (5,), shape)
    make(initialize) = build(Float64, profile, k, policy; initialize, population)
    path = string(nameof(model), "-", schema)
    if writing
        run = make(true)
        step_empic!(run..., CALL)
        outside_native_range(first(run)) == isodd(schema) || error("Unexpected range at $path")
        save_checkpoint(path, run...)
        archive_run(path * ".archive", run...; rng_seed = 0)
        step_empic!(run..., CALL)
        save_checkpoint(path * ".next", run...)
        return
    end
    before, after = deserialize(path), deserialize(path * ".next")
    before.schema_version == after.schema_version == schema || error("Wrong schema at $path")
    load_archive(path * ".archive").meta.git_commit == WRITER || error("Wrong archive at $path")
    for (restore!, file) in ((load_checkpoint!, path), (load_archive!, path * ".archive"))
        run = make(false)
        restore!(run..., file)
        same(before, H._checkpoint_state(run...)) || error("$file changed at restart")
        step_empic!(run..., CALL)
        same(after, H._checkpoint_state(run...)) || error("$file changed the next step")
        println((; file, k, bytes = filesize(file), replay = true))
    end
end

function history(mode, root)
    writing = mode == "write"
    commit = revision(pkgdir(H))
    println((;
        commit,
        julia = VERSION,
        fftw = Base.pkgversion(H.FFTW),
        spectral = Base.pkgversion(H.SpectralOperators),
        threads = Threads.nthreads(),
    ))
    if writing
        root == commit == WRITER || error("Wrong historical writer")
        isempty(readdir()) || error("Write historical records only in an empty directory")
        for model in (EMPIC, EMPIC1D), schema = 4:11
            historical(model, schema, true)
        end
        return
    end
    revision(root) == WRITER || error("Supply the clean writer checkout at $WRITER")
    # Keep the 16 pairs of files and the uninterrupted reference steps.
    folder = mktempdir(mkpath("results"); prefix = "coupled-", cleanup = false)
    println("Records in ", abspath(folder))
    checkout = abspath(root)
    cd(folder) do
        run_writer(checkout, WRITER, @__FILE__)
        for model in (EMPIC, EMPIC1D), schema = 4:11
            historical(model, schema, false)
        end
    end
end

if length(ARGS) == 2 && ARGS[1] in ("--history", "write")
    using Serialization
    include("checkpoint_writer.jl")
    include("source_restart.jl")
    history(ARGS...)
elseif length(ARGS) == 5 && ARGS[1] == "--child"
    child(ARGS[2], ARGS[3], ARGS[4], ARGS[5])
elseif isempty(ARGS)
    main()
else
    error("Use benchmark/empic_coupled_range.jl [--history CHECKOUT]")
end
