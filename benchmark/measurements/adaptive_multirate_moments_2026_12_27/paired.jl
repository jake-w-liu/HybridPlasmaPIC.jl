# Run in the original and candidate environments. See README.md.
using HybridPlasmaPIC, SHA, LinearAlgebra, Serialization
const H = HybridPlasmaPIC
const Q = Rational{BigInt}
const Z = Q(0)
const wavepath = joinpath(@__DIR__, "..", "adaptive_gauss_wave_2026_12_27")
include(joinpath(wavepath, "operators.jl"))

function stamp(mode)
    root = dirname(dirname(pathof(H)))
    sources = sort([
        joinpath(dir, file) for (dir, _, files) in walkdir(joinpath(root, "src")) for
        file in files if occursin(r"^adaptive_(maxwell|yee).*\.jl$", file)
    ])
    digest = bytes2hex(sha256(join(replace(read(f, String), "\r\n" => "\n") for f in sources)))
    println((;
        mode,
        digest,
        VERSION,
        cpu = Sys.CPU_NAME,
        threads = Threads.nthreads(),
        blas = BLAS.get_num_threads(),
    ))
    flush(stdout)
end

# The original public constructor has no metric keyword. Use the earlier
# slab benchmark's construction for the original split on this metric.
function build(t, metric, balanced, dt; options...)
    if balanced
        return AdaptiveMaxwellMultirate(t; dt, metric, split = :parent_moments, options...)
    end
    metric === :standard && return AdaptiveMaxwellMultirate(t; dt, options...)
    @assert isempty(options)
    f = AdaptiveMaxwellVacuum(t; metric)
    levels, h, fast, count = H._amr_maxwell_schedule(f, dt, 1024)
    return AdaptiveMaxwellMultirate(f, levels, h, fast, count, 1024, nothing, nothing)
end

function identity_digest(record)
    buffer = IOBuffer()
    serialize(buffer, record)
    return bytes2hex(sha256(take!(buffer)))
end

function observe(action, label, trial)
    r = @timed action()
    println((;
        trial,
        label,
        seconds = r.time,
        gc_seconds = r.gctime,
        bytes = r.bytes,
        compilation = r.compile_time,
        rss_B = Int(Sys.maxrss()),
    ))
    flush(stdout)
    return r.value
end

function trial!(t, dir, metric, balanced, trial)
    println((; metric, balanced, trial))
    e, b = exact(t, 1, 0)
    function make()
        return init!(build(t, metric, balanced, 1 / 128), e, b)
    end
    m = observe(make, :setup, trial)
    f = m._field
    observe(() -> step!(m), :first_step, trial)
    for i = 1:3
        observe(() -> step!(m), :warm_step, trial)
    end
    r = observe(() -> adaptive_maxwell_diagnostics(m), :diagnostics, trial)
    @assert r.electric_energy + r.magnetic_energy ==
            r.initial_energy + r.splitting_work + r.rounding_work
    println((;
        metric,
        balanced,
        trial,
        summary_hash = identity_digest(r),
        split = Float64(r.splitting_work),
        roundoff = Float64(r.rounding_work),
        field_error = errors(
            f,
            r.electric,
            r.magnetic,
            1,
            NamedTuple{(:e, :b)}(exact(t, 1, r.time)),
        ).norm,
        plan_bytes = Base.summarysize(m._levels),
    ))
    for (kind, save, load) in
        ((:raw, save_checkpoint, load_checkpoint!), (:archive, archive_run, load_archive!))
        other = make()
        name = joinpath(dir, string(kind))
        observe(() -> save(name, m), Symbol(kind, :_save), trial)
        observe(() -> load(other, name), Symbol(kind, :_load), trial)
        @assert isequal(r, adaptive_maxwell_diagnostics(other))
        println((; kind, file_bytes = filesize(name)))
    end
    if iszero(trial)
        # Independent assembly against the full primal curl pairing.
        E, B = Q.(e), Q.(b)
        Ae = H._amv_adjoint_curl(f, B)
        @assert dot(adaptive_yee_curl(t, E), H._ayh_apply(f._hodge.magnetic, B)) ==
                dot(E, H._ayh_apply(f._hodge.electric, Ae))
        @assert H._ayh_apply(f._hodge.electric, Ae) == H._amv_adjoint_curl_load(f, B)
        reference = balanced ? build(t, metric, false, m.dt) : m
        terms = balanced ? operators(reference) : nothing
        oracle = split_step(reference, E, B, terms; check = true)
        d = adaptive_maxwell_diagnostics(step!(init!(m, e, b)))
        @assert d.electric == oracle.electric && d.magnetic == oracle.magnetic
        @assert d.last_work == oracle.work
        if metric === :standard
            init!(m, zero(e), Float64.(f._hodge.magnetic.measures))
            result = adaptive_maxwell_diagnostics(step!(m))
            error = maximum(abs, result.electric)
            @assert iszero(error) == balanced
            println((; stationary_electric_error = error, adjoint = true, oracle = true))
        end
    end
    return nothing
end

function legacy(t, dir, mode)
    dt = 1 / 128
    for partitioned in (false, true), sourced in (false, true)
        e, b = exact(t, 1, 0)
        make() = AdaptiveMaxwellMultirate(t; dt, sourced, partitions = partitioned ? 3 : nothing)
        m = init!(make(), e, b)
        step!(m)
        for pending in (false, true)
            pending && advance_maxwell_subcycles!(m)
            path = joinpath(dir, "legacy-$partitioned-$sourced-$pending")
            if mode == "legacy-read"
                fresh = load_checkpoint!(make(), path)
                other = load_archive!(make(), path * ".run")
                for copy in (fresh, other)
                    @assert isequal(
                        adaptive_maxwell_diagnostics(copy),
                        adaptive_maxwell_diagnostics(m),
                    )
                    advance = pending ? advance_maxwell_subcycles! : step!
                    @assert isequal(
                        adaptive_maxwell_diagnostics(advance(copy)),
                        adaptive_maxwell_diagnostics(advance(deepcopy(m))),
                    )
                end
            else
                @assert mode == "legacy-write" && !ispath(path) && !ispath(path * ".run")
                save_checkpoint(path, m)
                archive_run(path * ".run", m)
            end
            println((;
                partitioned,
                sourced,
                pending,
                fingerprint = identity_digest(H._checkpoint_state(m)),
            ))
        end
    end
end

function main(mode, dir)
    stamp(mode)
    t = layout(4, :wave)
    mode in ("legacy-write", "legacy-read") && return legacy(t, dir, mode)
    if mode == "archive"
        e, b = exact(t, 1, 0)
        for trial = 0:5, policy in (:leaf, :parent_moments)
            make() = AdaptiveMaxwellMultirate(t; dt = 1 / 128, split = policy)
            model = init!(make(), e, b)
            for i = 1:4
                step!(model)
            end
            name = joinpath(dir, "warm-archive")
            archive_run(name, model)
            for collect_first in (false, true)
                fresh = make()
                collect_first && GC.gc()
                println((; policy, collect_first))
                observe(() -> load_archive!(fresh, name), :archive_load, trial)
                @assert isequal(
                    adaptive_maxwell_diagnostics(fresh),
                    adaptive_maxwell_diagnostics(model),
                )
            end
        end
        return nothing
    end
    @assert mode in ("old", "balanced")
    mktempdir() do out
        for metric in (:standard, :slab_moments), trial = 0:2
            GC.gc()
            trial!(t, out, metric, mode == "balanced", trial)
        end
    end
end
main(ARGS...)
