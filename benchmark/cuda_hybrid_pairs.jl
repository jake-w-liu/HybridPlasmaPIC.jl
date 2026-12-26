# Run outside MPI using the same CUDA release in two instantiated projects.
# julia --startup-file=no benchmark/cuda_hybrid_pairs.jl BEFORE AFTER
# A parent without a CUDA context alternates workers on a single physical GPU.
using Serialization, Statistics

const PAIRS = 16
const SERVICES = (:setup, :diagnose, :save, :load, :archive, :resume)
const BATCH = 8
const LONG_BATCH = 64
# Set HPIC_CUDA_CARTESIAN_PAIRS=1 for the multidimensional heat workload.
# Both sets use the same controls, paired timings and long-run tolerances.
const CARTESIAN = get(ENV, "HPIC_CUDA_CARTESIAN_PAIRS", "0") == "1"
const PROFILES =
    CARTESIAN ?
    (
        ((8, 8), Float64, :cic, :tensor),
        ((8, 4, 4), Float64, :tsc, :isotropic),
        ((32, 32), Float32, :ngp, :isotropic),
        ((16, 8, 8), Float32, :cic, :tensor),
    ) :
    (
        (64, 256, :cic, false),
        (64, 256, :tsc, true),
        (4096, 65536, :cic, false),
        (4096, 65536, :tsc, true),
    )

if !isempty(ARGS) && first(ARGS) == "worker"
    using HybridPlasmaPIC
    import CUDA
    include("../test/device/support/cuda_hybrid.jl")
    include("cuda_hybrid_pairs_worker.jl")
    mktempdir(worker)
    exit()
end

function exchange(io, request)
    serialize(io, request)
    flush(io)
    return deserialize(io)
end

function query(io, profile, service, repetition)
    answer = exchange(io, (profile, service))
    record = haskey(answer, :path) ? Base.structdiff(answer, (; path = nothing)) : answer
    println((; profile, service, repetition, record...))
    flush(stdout)
    return answer
end

function compare_files(a, b, step; serial = false)
    old, new = deserialize(a), deserialize(b)
    @assert old.step == new.step == step
    serial || @assert old.schema == new.schema
    for k in (:time, :step, :primed, :last_dt, :velocity_offset, :floor_count)
        @assert isequal(getproperty(old, k), getproperty(new, k))
    end
    @assert length(old.species) == length(new.species)
    diff(x, y) = maximum(abs, x - y; init = 0.0)
    fields(f) = (f.n, f.ninv, f.pe, f.B..., f.E..., f.J..., f.ui..., f.gradp...)
    error = maximum(map(diff, fields(old.fields), fields(new.fields)))
    if !serial && CARTESIAN
        history(a) = (a.B..., a.pe, a.n, a.ui...)
        error = max(error, maximum(map(diff, history(old.opening), history(new.opening))))
    end
    for (p, q) in zip(old.species, new.species)
        @assert isequal((p.id, p.tag, p.weight, p.q, p.m), (q.id, q.tag, q.weight, q.q, q.m))
        error = max(error, maximum(map(diff, (p.x..., p.v...), (q.x..., q.v...))))
    end
    println((; saved_step = old.step, error))
    @assert error <= 2e-10
end

function measure_pair(left, right, profile, label, count)
    first_times, second_times = Float64[], Float64[]
    for k = 1:count
        a, b = if isodd(k)
            left(k), right(k)
        else
            later = right(k)
            left(k), later
        end
        push!(first_times, a.seconds)
        push!(second_times, b.seconds)
    end
    ratios = (median(second_times) / median(first_times), median(second_times ./ first_times))
    ok = if label == :double
        minimum(ratios) > 1.5
    elseif label == :identical
        minimum(ratios) >= 2 / 3 && maximum(ratios) <= 1.5
    elseif label == :step
        maximum(ratios) < 1
    else
        maximum(ratios) <= 1.5
    end
    println((;
        profile,
        label,
        count,
        before = median(first_times),
        after = median(second_times),
        ratios,
        ok,
    ))
    flush(stdout)
    return ok
end

function experiment(baseline, candidate)
    failures = Tuple{Int,Symbol}[]
    for profile in eachindex(PROFILES)
        println((; profile, settings = PROFILES[profile]))
        for io in (baseline, candidate)
            query(io, profile, :prepare, 0)
        end
        for control in (:identical, :double)
            query(baseline, profile, control == :double ? :warm_double : :warm_same, 0)
            passed = measure_pair(
                k -> query(baseline, profile, :control, k),
                k -> query(baseline, profile, control, k),
                profile,
                control,
                PAIRS,
            )
            passed || push!(failures, (profile, control))
        end
        for io in (baseline, candidate)
            query(io, profile, :restart, 0)
        end
        for operation in (:step, SERVICES...)
            passed = measure_pair(
                k -> query(baseline, profile, operation, k),
                k -> query(candidate, profile, operation, k),
                profile,
                operation,
                operation == :step ? PAIRS : PAIRS ÷ 2,
            )
            passed || push!(failures, (profile, operation))
        end
        for series in (:boundary, :long_run)
            a = query(baseline, profile, series, 0)
            b = query(candidate, profile, series, 0)
            steps = 1 + PAIRS * BATCH + (series == :long_run ? 8 * LONG_BATCH : 0)
            if haskey(a, :failed)
                push!(failures, (profile, :before_range))
            else
                compare_files(a.path, b.path, steps)
            end
            if series == :long_run
                cpu = query(candidate, profile, :serial, 0)
                compare_files(cpu.path, b.path, steps; serial = true)
            end
        end
        for io in (baseline, candidate)
            query(io, profile, :trace, 0)
        end
    end
    isempty(failures) || error("Failed paired screens $failures")
end

function launch(project, label)
    root = abspath(project)
    script = abspath(@__FILE__)
    cmd = `$(Base.julia_cmd()) --startup-file=no --threads=1 --project=$root $script worker $label`
    return open(cmd, "r+")
end

length(ARGS) == 2 || error("provide BEFORE and AFTER project paths")
baseline = launch(ARGS[1], "before")
candidate = launch(ARGS[2], "after")
try
    experiment(baseline, candidate)
finally
    for io in (baseline, candidate)
        if process_running(io)
            closewrite(io)
        end
        wait(io)
        close(io)
    end
end
