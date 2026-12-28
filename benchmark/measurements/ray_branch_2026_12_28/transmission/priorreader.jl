const phase = first(ARGS)
phase == "read" || pushfirst!(LOAD_PATH, abspath(phase * "-src"))
using HybridPlasmaPIC, LinearAlgebra, Test, Serialization
const H = HybridPlasmaPIC
const R = H.Raycon
const Q = Rational{BigInt}
println((;
    phase,
    VERSION,
    cpu = Sys.CPU_NAME,
    threads = Threads.nthreads(),
    blas = BLAS.get_num_threads(),
    source = pathof(H),
))
flush(stdout)
let s = read("test/raycon/annulus_feedback.jl", String)
    for key in ("function setup(", "function plasma(")
        include_string(@__MODULE__, key * first(split(last(split(s, key)), "@testset")))
    end
end
function trial(te, dep, source)
    p = R.cmod_parameters(; kphi = 1.0)
    p.t0[1] = te
    case = (; setup(DEUTERIUM)..., prob = p)
    target = R.plasma_profiles(p, 0.4)
    args = (;
        s = 0.67,
        theta = 4.3,
        sigma_span = 0.0106828 + 0.001,
        max_conversions = 1,
        deposition = dep,
    )
    heat = electrons(case; args...)
    run(samples) = H._tah_rf_trace_feedback(case.mesh, heat, samples)
    samples = [(target.n[1], target.T[1])]
    pure = run(samples)
    path = joinpath(source * "-state", "$(te)-$(dep)")
    if phase != "read"
        mkpath(dirname(path))
        serialize(path * ".map", pure)
        println((; te, dep, pure = Float64.(last(pure))))
    else
        old = deserialize(path * ".map")
        policy = source == "stable" ? R._legacy_branch_replay : R._legacy_transmission_replay
        legacy = Base.ScopedValues.with(() -> run(samples), policy => true)
        match = H._tah_rf_replay_map(() -> run(samples), old, "pure", dep)
        println((;
            source,
            te,
            dep,
            saved_policy = legacy == old,
            pure = Float64.(last(pure)),
            old = Float64.(last(old)),
            matched = match == first(old),
        ))
        @test legacy == old && match == first(old)
    end
    flush(stdout)
    active(n, pe) = plasma(case, [beams(case, 1, 1, n, 1.0)], pe; rf_heating = heat)
    init = first(active(1.0, 1.0))
    n0, t0 = only(H._tah_rf_sample_feedback(heat, init.work.fields.n, init._committed.pe))
    n = target.n[1] / n0
    pe = n * target.T[1] / t0
    fresh() = active(n, pe)
    raw, arc = path * ".raw", path * ".arc"
    if phase != "read"
        state = fresh()
        step!(state..., STEP)
        save_checkpoint(raw, state...)
        archive_run(arc, state...)
        d = toroidal_annulus_diagnostics(state...)
        @test iszero(d.accounting_defect)
        println((;
            te,
            dep,
            n,
            pe,
            saved = true,
            samples = first(state).rf_feedback.samples,
            power = Float64.(first(state).rf_feedback.power),
        ))
    else
        @test isfile(raw) && isfile(arc)
        a, b = fresh(), fresh()
        load_checkpoint!(a..., raw)
        load_archive!(b..., arc)
        saved = deserialize(raw)
        function same(x, y)
            typeof(x) === typeof(y) || return false
            x === y && return true
            x isa AbstractArray &&
                return axes(x) == axes(y) && all(i -> same(x[i], y[i]), eachindex(x))
            (x isa Union{Number,Symbol,Type,AbstractString} || isbitstype(typeof(x))) &&
                return isequal(x, y)
            all(i -> same(getfield(x, i), getfield(y, i)), 1:nfields(x))
        end
        for st in (a, b)
            @test same(H._checkpoint_state(st...), saved)
            step!(st..., STEP)
            @test iszero(toroidal_annulus_diagnostics(st...).accounting_defect)
            next = first(st).rf_feedback
            @test (next.density, next.power) == run(next.samples)
        end
        @test same(H._checkpoint_state(a...), H._checkpoint_state(b...))
        println((;
            source,
            te,
            dep,
            continued = true,
            saved_power = Float64.(saved.rf_feedback.power),
            next_power = Float64.(first(a).rf_feedback.power),
        ))
    end
end
@testset "Actual old and frozen source maps and restarts" begin
    for source in (phase == "read" ? ("stable", "frozen") : (phase,)),
        te in (3.0, 12.0),
        dep in (:midpoint, :resolved)

        try
            trial(te, dep, source)
        catch err
            Base.showerror(stdout, err, catch_backtrace())
            println()
            @test false
        end
        flush(stdout)
    end
end
