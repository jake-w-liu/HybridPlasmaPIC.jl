include("common.jl")
const writing = first(ARGS) == "write"
writing && mkpath(joinpath(@__DIR__, "histories"))
function same(x, y)
    typeof(x) === typeof(y) || return false
    x === y && return true
    x isa AbstractArray && return axes(x) == axes(y) && all(i -> same(x[i], y[i]), eachindex(x))
    (x isa Union{Number,Symbol,Type,AbstractString} || isbitstype(typeof(x))) &&
        return isequal(x, y)
    all(i -> same(getfield(x, i), getfield(y, i)), 1:nfields(x))
end
function trial(model, dep)
    case = polecase(model)
    kw = polelaunch(case, 0.025, zeros(2, 2))
    (; heat, samples, prob, target) = records(case, kw, dep)
    run(samples) = H._tah_rf_trace_feedback(case.mesh, heat, samples)
    hist = joinpath(@__DIR__, "histories", string(model, "-", dep))
    traj = H._tah_rf_run_trace(heat.ray, prob)
    @test length(traj.conversions) == Int(writing)
    @test all(w -> w.status === :end_of_span, traj.amplitude)
    pure = run(samples)
    @test first(last(pure)) > 0
    println((;
        model,
        dep,
        writing,
        conversions = length(traj.conversions),
        map = Float64.(last(pure)),
    ))
    flush(stdout)
    endpoint(n, pe) = plasma(case, [beams(case, 1, 1, n, 1.0)], pe; rf_heating = heat)
    init = first(endpoint(1.0, 1.0))
    n0, t0 = only(H._tah_rf_sample_feedback(heat, init.work.fields.n, init._committed.pe))
    n = target.n[1] / n0
    pe = n * target.T[1] / t0
    fresh() = endpoint(n, pe)
    raw, arc = hist * ".raw", hist * ".arc"
    if writing
        serialize(hist * ".map", pure)
        a = fresh()
        step!(a..., STEP)
        save_checkpoint(raw, a...)
        archive_run(arc, a...)
        d = toroidal_annulus_diagnostics(a...)
        @test iszero(d.accounting_defect)
        @test first(first(a).rf_feedback.power) > 0
        println((;
            model,
            dep,
            opening = first(a).rf_feedback.samples,
            dose = Float64.(first(a).rf_feedback.power),
            raw = filesize(raw),
            archive = filesize(arc),
        ))
    else
        old = deserialize(hist * ".map")
        @test first(old) != first(pure) && last(old) != last(pure)
        @test Base.ScopedValues.with(() -> run(samples), R._legacy_saddle_replay => true) == old
        replay(x) = H._tah_rf_replay_map(() -> run(samples), x, "map error", dep)
        @test replay(old) == first(old)
        @test_throws ArgumentError replay((first(pure), last(old)))
        @test_throws ArgumentError replay((first(old), last(pure)))
        @test !R._legacy_saddle_replay[]
        @test run(samples) == pure
        a, b = fresh(), fresh()
        saved = deserialize(raw)
        result = run(saved.rf_feedback.samples)
        @test first(result) != saved.rf_feedback.density
        @test last(result) != saved.rf_feedback.power
        ta = @timed load_checkpoint!(a..., raw)
        tb = @timed load_archive!(b..., arc)
        for st in (a, b)
            @test same(H._checkpoint_state(st...), saved)
            step!(st..., STEP)
            @test iszero(toroidal_annulus_diagnostics(st...).accounting_defect)
            next = first(st).rf_feedback
            @test (next.density, next.power) == run(next.samples)
            @test first(next.power) > 0
        end
        @test same(H._checkpoint_state(a...), H._checkpoint_state(b...))
        @test !R._legacy_saddle_replay[]
        println((;
            model,
            dep,
            old = Float64.(saved.rf_feedback.power),
            current = Float64.(last(result)),
            continued = Float64.(first(a).rf_feedback.power),
            raw_seconds = ta.time,
            raw_alloc = ta.bytes,
            archive_seconds = tb.time,
            archive_alloc = tb.bytes,
        ))
    end
    flush(stdout)
end
@testset "Cross-version annulus at false pole" begin
    for model in (:cld2x2, :cld3x3), dep in (:midpoint, :resolved)
        @testset "$model $dep" begin
            trial(model, dep)
        end
    end
end
