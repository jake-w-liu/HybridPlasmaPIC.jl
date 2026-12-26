# Two-process continuation of both historical controls and the new placement.
module CheckLeroy
import HybridPlasmaPIC as H
using LinearAlgebra, Serialization

const SPLIT = 51
const counter = Ref(0)
const action = Ref(:write)
const folder = Ref("")
const calls = Ref(0)

# Intercept only the local Case 25 deck. The package performs all steps,
# checkpoint writes and restores. Sample indices are held by the driver.
function step_leroy_shock!(sh, ps, dt; bc, NB, fixed_states, reinjection = :fixed_offset)
    counter[] += 1
    options = (; NB, fixed_states, reinjection)
    root = folder[]
    if action[] != :write && counter[] <= 20SPLIT
        if counter[] == 20SPLIT
            if action[] == :raw
                H.load_checkpoint!(sh, ps, bc, joinpath(root, "raw"); dt, options...)
            else
                H.load_archive!(sh, ps, bc, joinpath(root, "archive"); dt, options...)
            end
        end
        return sh
    end
    H.step_leroy_shock!(sh, ps, dt; bc, options...)
    calls[] += 1
    if action[] == :write && counter[] == 20SPLIT
        H.save_checkpoint(joinpath(root, "raw"), sh, ps, bc; dt, options...)
        H.archive_run(joinpath(root, "archive"), sh, ps, bc; dt, options..., rng_seed = 1001)
    end
    last = bc.V1 == 6 ? 96 : 102
    if counter[] == 20last
        final = joinpath(root, "final")
        if action[] == :write
            H.save_checkpoint(final, sh, ps, bc; dt, options...)
        else
            expected = deserialize(final)
            @assert isequal(values(expected.fields), H._shock_physical(sh))
            @assert isequal(expected.particles, H._checkpoint_particle_state(ps))
            @assert expected.rng == bc.rng
        end
    end
    return sh
end

include(joinpath(pkgdir(H), "validation", "25_leroy1982_perp_shock", "published.jl"))
@assert step_leroy_shock! !== H.step_leroy_shock!
@assert Threads.nthreads() == BLAS.get_num_threads() == 1

function reference(mach, fixed_states, reinjection)
    run = mach == 6 ? "table1" : "table4_MA_10"
    stem = "25_leroy1982_$(run)_histories"
    if reinjection == :fixed_offset
        source = joinpath(@__DIR__, "..", "..", "leroy_2026_12_27", "run-$fixed_states")
        lines = readlines(joinpath(source, stem * ".csv"))
        delimiter = ','
    else
        lines = readlines(joinpath(@__DIR__, "campaign", stem * ".tsv"))
        delimiter = '\t'
    end
    times = mach == 6 ? _LEROY_SAMPLES : _LEROY_MACH_SAMPLES
    history = NTuple{3,Float64}[]
    for t in times
        seed, time, rest... = split(lines[length(history)+2], delimiter)
        @assert parse(Int, seed) == 1 && parse(Float64, time) == t / 10
        push!(history, Tuple(parse.(Float64, rest)))
    end
    return history
end

function run(mode, path)
    mode in ("write", "read") || error("expected write or read")
    mode == "write" && mkdir(path)
    for (fixed_states, reinjection) in
        ((:none, :fixed_offset), (:both, :fixed_offset), (:both, :remaining_drift)),
        mach in (6, 10)

        folder[] = joinpath(path, "$(mach)_$(fixed_states)_$reinjection")
        mode == "write" && mkdir(folder[])
        expected = reference(mach, fixed_states, reinjection)
        for stage in (mode == "write" ? (:write,) : (:raw, :archive))
            action[], counter[], calls[] = stage, 0, 0
            start = stage == :write ? 20 : SPLIT + 1
            stop = mach == 6 ? 96 : 102
            eta_table = mach == 6 ? 1.2e-4 : 1e-4 * 10 / 6
            result = @timed _leroy_history(;
                MA = Float64(mach),
                eta_table,
                seed = 1,
                fixed_states,
                reinjection,
                samples = start:stop,
            )
            @assert counter[] == 20stop
            @assert calls[] == 20 * (stage == :write ? stop : stop - SPLIT)
            @assert isequal(result.value, expected[(start-19):end])
            bytes = map(name -> filesize(joinpath(folder[], name)), ("raw", "archive"))
            println((;
                stage,
                mach,
                fixed_states,
                reinjection,
                steps = calls[],
                observations = length(result.value),
                storage = bytes,
                result.time,
                result.bytes,
                peak = Int(Sys.maxrss()),
            ))
            flush(stdout)
        end
    end
end

run(ARGS...)
end
