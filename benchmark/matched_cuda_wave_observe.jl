# Case 34 on one NVIDIA device. Capture just the memory copies, so that
# profiling hundreds of subcycled steps need not retain every kernel launch.
length(ARGS) == 4 && first(ARGS) == "observe" || error("Use observe PROBLEM CONFIG NEW_DIR")
include("../validation/34_production_parallel_dispersion/campaign_trial.jl")

import CUDA
CUDA.functional() && CUDA.cuFFT.functional() || error("NVIDIA GPU and cuFFT required")
CUDA.allowscalar(false)
const CP = CUDA.CUPTI
const CU = parentmodule(CUDA.used_memory)
upload(a::Vector{T}) where {T} = CUDA.CuArray{T,1,CUDA.DeviceMemory}(a)

function cold_cuda(problem, T, n, ppc, dt, subcycles)
    # Use the continuum eigenvector on the identical cell-centred quiet
    # start as _parallel_wave_state. Cast only at the storage boundary.
    g = FourierGrid((n,), (2pi,))
    p = ParticleSet{1,Float64}(n * ppc)
    load_lattice_1d!(p, 0.0, g.L[1])
    set_density_weight!(p, 1.0, g)
    k = 2pi * problem.mode / g.L[1]
    ratio = _parallel_wave_reference(k, 0.0, problem.branch).velocity_ratio
    for j in eachindex(p.weight)
        velocity = problem.amplitude * ratio * cis(k * p.x[1][j])
        p.v[2][j], p.v[3][j] = real(velocity), imag(velocity)
    end
    convert_leaf(v) = upload(T.(v))
    ions = ParticleSet{1,T}(
        map(convert_leaf, p.x),
        map(convert_leaf, p.v),
        convert_leaf(p.weight),
        upload(p.id),
        upload(p.tag),
        one(T),
        one(T),
    )
    b = [problem.amplitude * cis(k * (j - 1) * g.dx[1]) for j = 1:n]
    B = (upload(ones(T, n)), convert_leaf(real.(b)), convert_leaf(imag.(b)))
    st = cuda_hybrid_stepper(
        (n,),
        (T(2pi),),
        HybridModel(IsothermalElectrons(zero(T))),
        ions;
        shape = CIC(),
        dt = T(dt),
        NB = subcycles,
        B,
    )
    init!(st)
    CUDA.synchronize()
    return st, g
end

function cold_observations(problem, st, grid, stride)
    samples = ComplexF64[]
    density_error = 0.0
    for i = 0:problem.intervals
        if i > 0
            for _ = 1:stride
                step!(st)
            end
        end
        st.time == i * problem.cadence || error("Wrong physical sample time")
        # Record only the two magnetic components and density required by
        # the CPU measurement. Every download is included in the trace.
        y, z = map(d -> Float64.(Array(st.fields.B[d])), (2, 3))
        b(a) = mode_amplitude(a, grid, (problem.mode,))
        push!(samples, (b(y) + im * b(z)) / only(grid.n))
        density_error = max(density_error, maximum(x -> abs(x - 1.0), Array(st.fields.n)))
    end
    CUDA.synchronize()
    all(isfinite, samples) && isfinite(density_error) || error("Nonfinite observation")
    return (; samples, density_error)
end

function trace_totals(activity)
    counts = Dict{Tuple{Symbol,Int},Int}()
    CP.process(activity) do _, _, r
        r.kind == CP.CUPTI_ACTIVITY_KIND_MEMCPY || error("Unexpected CUPTI record")
        direction = if r.copyKind == UInt8(CP.CUPTI_ACTIVITY_MEMCPY_KIND_HTOD)
            :upload
        elseif r.copyKind == UInt8(CP.CUPTI_ACTIVITY_MEMCPY_KIND_DTOH)
            :download
        elseif r.copyKind == UInt8(CP.CUPTI_ACTIVITY_MEMCPY_KIND_DTOD)
            :internal
        else
            error("Unclassified memory transfer $(r.copyKind)")
        end
        key = (direction, Int(r.bytes))
        counts[key] = get(counts, key, 0) + 1
    end
    dropped = Ref{Csize_t}(0)
    CP.cuptiActivityGetNumDroppedRecords(C_NULL, UInt32(0), dropped)
    iszero(dropped[]) || error("CUPTI dropped records")
    for ((direction, bytes), calls) in sort!(collect(counts); by = first)
        println((; direction, bytes, calls))
    end
    total(d) = sum((b * c for ((kind, b), c) in counts if kind == d); init = 0)
    upload_bytes, download_bytes = total(:upload), total(:download)
    min(upload_bytes, download_bytes) > 0 || error("Missing transfer direction")
    println((;
        upload_bytes,
        download_bytes,
        internal_bytes = total(:internal),
        dropped = dropped[],
    ))
    return upload_bytes + download_bytes
end

function observe_device(problem, path, folder)
    args = TOML.parsefile(path)
    T = Dict("Float32" => Float32, "Float64" => Float64)[args["precision"]]
    n, ppc, dt, nb = (args[key] for key in ("cells", "particles_per_cell", "dt", "subcycles"))
    steps = _parallel_wave_steps(
        :hybrid,
        problem.mode,
        n,
        dt,
        problem.duration,
        ppc,
        0.0,
        problem.amplitude,
        nb,
    )
    stride, rem = divrem(steps, problem.intervals)
    iszero(rem) && stride * dt == problem.cadence || error("Unreachable sample")
    CUDA.deviceid(CUDA.device()) == 0 || error("Campaign requires CUDA device zero")
    pool = CU.pool_create(CUDA.device())
    CUDA.synchronize()
    for flag in (CU.MEMPOOL_ATTR_USED_MEM_HIGH, CU.MEMPOOL_ATTR_RESERVED_MEM_HIGH)
        CU.attribute!(pool, flag, UInt64(0))
    end
    activity = CP.ActivityConfig([CP.CUPTI_ACTIVITY_KIND_MEMCPY])
    setup, steady = CP.enable!(activity) do
        setup = @timed cold_cuda(problem, T, n, ppc, dt, nb)
        steady = @timed cold_observations(problem, setup.value..., stride)
        return setup, steady
    end
    used = Int(CU.attribute(UInt64, pool, CU.MEMPOOL_ATTR_USED_MEM_HIGH))
    reserved = Int(CU.attribute(UInt64, pool, CU.MEMPOOL_ATTR_RESERVED_MEM_HIGH))
    0 < used <= reserved || error("Missing memory pool high water")
    transfer = trace_totals(activity)
    history = steady.value
    open(joinpath(folder, "observations.csv"), "w") do io
        println(io, "sample,B_real,B_imag")
        for (i, sample) in enumerate(history.samples)
            println(io, "time$(i-1),$(real(sample)),$(imag(sample))")
        end
    end
    for part in (setup, steady)
        0 <= part.compile_time <= part.time || error("Overlapping compilation")
    end
    ns(t) = floor(Int, t * 1e9)
    measurement = Dict(
        "compile_ns" => ns(setup.compile_time + steady.compile_time),
        "setup_ns" => ns(setup.time - setup.compile_time),
        "steady_ns" => ns(steady.time - steady.compile_time),
        "host_peak_bytes" => Int(Sys.maxrss()),
        "host_device_bytes" => transfer,
        "device_peak_bytes" => reserved,
    )
    open(joinpath(folder, "measurement.toml"), "w") do io
        TOML.print(io, measurement; sorted = true)
    end
    println((;
        T,
        n,
        ppc,
        dt,
        nb,
        steps,
        used,
        reserved,
        history.density_error,
        julia = VERSION,
        cuda = Base.pkgversion(CUDA),
        gpu = CUDA.name(CUDA.device()),
    ))
end

observe_device(_campaign_wave_problem(ARGS[2]), ARGS[3], mkdir(ARGS[4]))
