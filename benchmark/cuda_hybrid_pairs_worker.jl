# Loaded by the paired experiment inside each isolated package environment.
CUDA.functional() && CUDA.cuFFT.functional() || error("physical CUDA and cuFFT are required")
CUDA.allowscalar(false)
const CU = parentmodule(CUDA.used_memory)
const LABEL = last(ARGS)

device(x::Array{T,D}) where {T,D} = CUDA.CuArray{T,D,CUDA.DeviceMemory}(x)
function resident(p::ParticleSet{D,T}) where {D,T}
    return ParticleSet{D,T}(
        map(device, p.x),
        map(device, p.v),
        device(p.weight),
        device(p.id),
        device(p.tag),
        p.q,
        p.m,
    )
end

# Active waves in Float64. The larger Float32 cases are exact translating
# equilibria, so the same 2e-10 and divergence gates apply at both precisions.
function heat_data(n, T, kind, law)
    D = length(n)
    shape = kind === :ngp ? NGP() : kind === :cic ? CIC() : TSC()
    p = ParticleSet{D,T}(2prod(n))
    for (j, I) in enumerate(CartesianIndices(n)), r = 1:2
        i = 2j - 2 + r
        for d = 1:D
            p.x[d][i] = T(I[d] - 1 + (2r - 3) / 8) + (I[d] == 1 && r == 1 ? T(n[d]) : zero(T))
        end
        p.v[1][i] = T(1 / 64)
        p.weight[i] = T(1 / 2)
        p.id[i] = i
        p.tag[i] = r
    end
    a = T === Float32 ? zero(T) : T(1 / 64)
    B = (
        fill(T(1 / 2), n),
        [a * T(sinpi(2 * (I[1] - 1) / n[1])) for I in CartesianIndices(n)],
        [a * T(cospi(2 * (I[1] - 1) / n[1])) for I in CartesianIndices(n)],
    )
    pe = [T(1 / 4) + a * T(sinpi(2 * (I[2] - 1) / n[2])) for I in CartesianIndices(n)]
    closure =
        law === :isotropic ? ConductingElectrons(T(5 / 3); κ = T(1 / 16)) :
        FieldAlignedConductingElectrons(
            T(5 / 3);
            κ_parallel = T(1 / 8),
            κ_perpendicular = T(1 / 64),
        )
    return (; n, L = T.(n), ions = [p], B, shape, pe, model = HybridModel(closure))
end

function initial_data(profile)
    CARTESIAN && return heat_data(PROFILES[profile]...)
    n, count, kind, mixed = PROFILES[profile]
    ions = [row(n, count)]
    if mixed
        push!(ions, row(n, count ÷ 4 + 1; q = 2, m = 5, density = 1 / 4))
        push!(ions, row(n, 0; q = 3))
    end
    B = (fill(0.5, n), [sinpi(2i / n) / 32 for i = 1:n], [cospi(2i / n) / 16 for i = 1:n])
    return (; n, ions, B, shape = kind == :cic ? CIC() : TSC())
end

function solver(profile)
    data = initial_data(profile)
    (; n, ions, B, shape) = data
    if CARTESIAN
        return init!(
            cuda_hybrid_stepper(
                n,
                data.L,
                data.model,
                map(resident, ions);
                dt = DT,
                B = map(device, B),
                pe = device(data.pe),
                shape,
            ),
        )
    end
    st = cuda_hybrid_stepper(
        (n,),
        (Float64(n),),
        HybridModel(THERMAL),
        map(resident, ions);
        dt = DT,
        B = map(device, B),
        shape,
    )
    return init!(st)
end

function run_steps(states, first_index, last_index, steps)
    for k = first_index:last_index
        st = states[k]
        for _ = 1:steps
            step!(st)
        end
    end
    return nothing
end

function operation(profile, states, op, directory)
    s = first(states)
    path = joinpath(directory, "raw")
    archive = joinpath(directory, "archive")
    if op == :step || op == :control
        run_steps(states, 1, 1, BATCH)
    elseif op == :identical || op == :double
        run_steps(states, 2, op == :identical ? 2 : 3, BATCH)
    elseif op == :setup
        solver(profile)
    elseif op == :save
        save_checkpoint(path, s)
    elseif op == :load
        load_checkpoint!(s, path)
    elseif op == :archive
        archive_run(archive, s; rng_seed = 0)
    elseif op == :resume
        load_archive!(s, archive)
    elseif op == :diagnose
        @assert cuda_hybrid_host_diagnostics(s).divergence_max <= 1e-10
    else
        error("unknown operation $op")
    end
    return nothing
end

function reset_pool()
    pool = CU.pool_create(CUDA.device())
    for attr in (CU.MEMPOOL_ATTR_USED_MEM_HIGH, CU.MEMPOOL_ATTR_RESERVED_MEM_HIGH)
        CU.attribute!(pool, attr, UInt64(0))
    end
    return pool
end

function pool_stats(pool)
    high(attr) = Int(CU.attribute(UInt64, pool, attr))
    return (;
        live = CUDA.used_memory(),
        used_high = high(CU.MEMPOOL_ATTR_USED_MEM_HIGH),
        reserved_high = high(CU.MEMPOOL_ATTR_RESERVED_MEM_HIGH),
        peak_rss = Int(Sys.maxrss()),
    )
end

function timed(profile, states, op, directory)
    CUDA.synchronize()
    pool = reset_pool()
    cpu = @timed CUDA.@timed operation(profile, states, op, directory)
    m = cpu.value
    return (;
        seconds = m.time,
        m.cpu_bytes,
        m.gpu_bytes,
        compile = cpu.compile_time,
        pool_stats(pool)...,
    )
end

function capture(st, directory)
    a = cuda_hybrid_host_snapshot(st)
    path = joinpath(directory, "end")
    fields = a.fields
    particles = map(a.species) do p
        (; p.x, p.v, p.id, p.tag, p.weight, p.q, p.m)
    end
    serialize(
        path,
        (;
            a.time,
            a.step,
            a.last_dt,
            a.velocity_offset,
            a.primed,
            a.schema,
            a.floor_count,
            opening = get(a, :opening, nothing),
            fields,
            species = particles,
        ),
    )
    return path
end

function serial_reference(profile, directory)
    data = initial_data(profile)
    (; n, ions, B, shape) = data
    st = if CARTESIAN
        HybridStepper(FourierGrid(n, data.L), data.model, shape, 0)
    else
        HybridStepper(FourierGrid((n,), (Float64(n),)), HybridModel(THERMAL), shape, 0)
    end
    CARTESIAN && copyto!(st.fields.pe, data.pe)
    foreach(copyto!, st.fields.B, B)
    init!(st, ions)
    for _ = 1:(1+PAIRS*BATCH+8*LONG_BATCH)
        step!(st, ions, DT; NB = 1)
    end
    f = st.fields
    # Export only the common physical fields. The CPU solver owns its
    # Laplacian and closure scratch separately from the restart state.
    fields = (; f.n, f.ninv, f.pe, f.B, f.E, f.J, f.ui, f.gradp)
    species = [(; p.x, p.v, p.id, p.tag, p.weight, p.q, p.m) for p in ions]
    path = joinpath(directory, "serial")
    serialize(
        path,
        (;
            fields,
            species,
            time = st.time[],
            step = st.step[],
            last_dt = st.last_dt[],
            velocity_offset = -DT / 2,
            primed = true,
            floor_count = f.floor_count[],
        ),
    )
    return (; path)
end

function record_series(states, directory)
    GC.gc(true)
    CUDA.synchronize()
    pool = reset_pool()
    initial = pool_stats(pool)
    rows = map(1:8) do _
        m = CUDA.@timed run_steps(states, 1, 1, LONG_BATCH)
        (; seconds = m.time, m.cpu_bytes, m.gpu_bytes, pool_stats(pool)...)
    end
    GC.gc(true)
    CUDA.synchronize()
    final = pool_stats(pool)
    s = only(states)
    particles = sum(length(p.weight) for p in s.species)
    throughput = 8 * LONG_BATCH * particles / sum(r.seconds for r in rows)
    return (; initial, rows, final, throughput, path = capture(s, directory))
end

function trace_step(st)
    result = CUDA.@profile external = false step!(st)
    trace = result.device
    transfers = Dict{Tuple{String,Int},Int}()
    copies, kernels = 0.0, 0.0
    for i in eachindex(trace.name)
        name = strip(trace.name[i])
        dt = trace.stop[i] - trace.start[i]
        if startswith(name, "[copy ")
            key = (String(name), Int(trace.size[i]))
            transfers[key] = get(transfers, key, 0) + 1
            copies += dt
        elseif !startswith(name, "[")
            kernels += dt
        end
    end
    !isempty(transfers) && kernels > 0 || error("incomplete CUPTI trace")
    @assert all(
        bytes <= 24 || occursin("device to device", kind) for (kind, bytes) in keys(transfers)
    )
    return (; transfers = sort!(collect(transfers); by = first), copies, kernels)
end

function execute(profile, previous, op, directory)
    states = previous
    if op in (:prepare, :warm_double, :warm_same, :restart)
        count = op in (:warm_double, :warm_same) ? 3 : 1
        states = [solver(profile) for _ = 1:count]
        run_steps(states, 1, count, 1)
        if op == :prepare
            timed(profile, states, :step, directory)
            for service in SERVICES
                timed(profile, states, service, directory)
            end
        elseif op in (:warm_same, :warm_double)
            timed(profile, states, :control, directory)
            timed(profile, states, op == :warm_same ? :identical : :double, directory)
        end
        answer = (; julia = VERSION, cuda = Base.pkgversion(CUDA), gpu = CUDA.name(CUDA.device()))
    elseif op == :boundary
        answer = (; path = capture(only(states), directory))
    elseif op == :long_run
        answer = try
            record_series(states, directory)
        catch err
            # Preserve the failed parent profile. Allow the remaining
            # profiles and an independent serial comparison to run.
            LABEL == "before" &&
                err isa ArgumentError &&
                occursin("needs unavailable native completion", err.msg) || rethrow()
            (; failed = err.msg, last_step = only(states).step)
        end
    elseif op == :serial
        answer = serial_reference(profile, directory)
    elseif op == :trace
        load_checkpoint!(only(states), joinpath(directory, "raw"))
        answer = trace_step(only(states))
    else
        answer = timed(profile, states, op, directory)
    end
    return states, (; worker = LABEL, answer...)
end

function worker(directory)
    states = nothing
    while !eof(stdin)
        profile, op = deserialize(stdin)
        states, reply = execute(profile, states, op, directory)
        serialize(stdout, reply)
        flush(stdout)
    end
end
