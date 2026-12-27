# Write with the original project. Start a new Julia process to read with the repaired project.
using HybridPlasmaPIC, LinearAlgebra, Serialization, SHA, Statistics
const H = HybridPlasmaPIC
include(joinpath(pkgdir(H), "validation", "41_open_hall_shock", "shock.jl"))
include(joinpath(pkgdir(H), "test", "support", "TestSupport.jl"))

const SETTING = (cells = (128, 1), markers = 64, births = 64, steps = 100)
build() = _open_shock_model(:resistive, SETTING, 1)

function digest(st, ps)
    leaves = TestSupport.contents(H._checkpoint_state(st, [ps]))
    data = IOBuffer()
    serialize(data, leaves)
    return bytes2hex(sha256(take!(data)))
end

function sample(label, f, count = 7)
    f()
    GC.gc()
    ms, bytes = Float64[], Int[]
    for _ = 1:count
        run = @timed f()
        push!(ms, 1000 * run.time)
        push!(bytes, run.bytes)
    end
    println((; label, median_ms = median(ms), median_bytes = median(bytes), ms, bytes))
    flush(stdout)
end

# Shift both interval endpoints, preserving the uncertainty width and the last step.
function shifted(s)
    total = s.source.cumulative
    data = map(fieldnames(typeof(total))) do name
        v = getfield(total, name)
        name == :energy_residual ? v .+ 1 : v
    end
    cumulative = typeof(total)(data...)
    return (; s..., source = (; s.source..., cumulative))
end

function probe(directory, original)
    path = joinpath(directory, "shifted")
    serialize(path, shifted(deserialize(joinpath(directory, "raw"))))
    st, ps = build()
    before = digest(st, ps)
    if original
        load_checkpoint!(st, [ps], path)
        latest = Float64(first(st.last_report.energy_residual))
        total = Float64(first(st.cumulative.energy_residual))
        @assert first(st.cumulative.energy_residual) - first(st.last_report.energy_residual) == 1
        step!(st, 1 / 128)
        println((;
            shifted = :accepted,
            latest,
            total,
            continued = Float64(st.cumulative.energy_residual[1]),
        ))
    else
        try
            load_checkpoint!(st, [ps], path)
            error("the inconsistent history was accepted")
        catch err
            err isa ArgumentError && occursin("first step differs", err.msg) || rethrow()
        end
        @assert digest(st, ps) == before
        println((; shifted = :rejected, unchanged = true))
    end
end

function main(phase, root)
    @assert phase in ("write", "read")
    original = phase == "write"
    directory = mkdir(joinpath(root, phase))
    report = joinpath(root, "write", "digests")
    BLAS.set_num_threads(1)
    H.FFTW.set_num_threads(1)
    println((;
        julia = VERSION,
        threads = Threads.nthreads(),
        Sys.KERNEL,
        Sys.CPU_NAME,
        phase,
        SETTING,
    ))
    for file in ("src/models/open_hall_hybrid.jl", "src/io/open_hall_checkpoint.jl")
        code = replace(read(joinpath(pkgdir(H), file), String), "\r\n" => "\n")
        println((; file, sha256 = bytes2hex(sha256(code))))
    end
    flush(stdout)
    st, ps = build()
    step!(st, 1 / SETTING.steps)
    save_checkpoint(joinpath(directory, "raw"), st, [ps])
    archive_run(joinpath(directory, "archive"), st, [ps]; rng_seed = 1)
    saved = digest(st, ps)
    step!(st, 1 / 128)
    continued = digest(st, ps)
    println((; saved, continued, residual = Float64(st.cumulative.energy_residual[1])))
    if !original
        @assert readlines(report)[1:2] == [saved, continued]
        for version in ("write", "read"),
            (format, load!) in (("raw", load_checkpoint!), ("archive", load_archive!))

            restored, ions = build()
            load!(restored, [ions], joinpath(root, version, format))
            @assert digest(restored, ions) == saved
            step!(restored, 1 / 128)
            @assert digest(restored, ions) == continued
            println((; version, format, restored_and_continued = true))
        end
    end
    probe(directory, original)
    sample(:setup, build)
    sample(:step, () -> step!(st, 1 / SETTING.steps), 15)
    sample(:diagnostics, () -> open_hall_diagnostics(st))
    path = joinpath(directory, "temporary")
    dest, ions = build()
    for (format, save, load!) in
        ((:raw, save_checkpoint, load_checkpoint!), (:archive, archive_run, load_archive!))

        options = format == :archive ? (; rng_seed = 1) : (;)
        sample((format, :save), () -> save(path, st, [ps]; options...))
        sample((format, :load), () -> load!(dest, [ions], path))
        @assert digest(dest, ions) == digest(st, ps)
    end
    final = digest(st, ps)
    if original
        write(report, join([saved, continued, final], '\n') * "\n")
    else
        @assert final == last(readlines(report))
    end
    println((;
        final,
        markers = length(ps.weight),
        step = st.step[],
        peak_bytes = Int(Sys.maxrss()),
    ))
end

main(ARGS...)
