using HybridPlasmaPIC, Test, Serialization, LinearAlgebra, FFTW
BLAS.set_num_threads(1)
FFTW.set_num_threads(1)
@assert VERSION == v"1.13.5"
@assert Threads.nthreads() == BLAS.get_num_threads() == FFTW.get_num_threads() == 1
@assert realpath(pathof(HybridPlasmaPIC)) == realpath(joinpath(pwd(), "src", "HybridPlasmaPIC.jl"))
@show VERSION Threads.nthreads() BLAS.get_num_threads() FFTW.get_num_threads() pathof(
    HybridPlasmaPIC,
) Base.active_project()
flush(stdout)

include("setup.jl")
using LinearAlgebra
const WALLS = (
    particle_boundary = :mixed,
    wall_laws = (
        inner = (law = :restitution, coefficient = 1 / 2),
        outer = (law = :thermal, temperature = 1 / 32, seed = 9),
    ),
)
const CASES = (
    (Float64, :single, :midpoint, false),
    (Float32, :joint, :resolved, true),
    (Float64, :multi, :resolved, false),
    (Float32, :eonly, :midpoint, false),
    (Float64, :ionly, :midpoint, true),
)
const base = ARGS[1] == "before"
@assert ARGS[1] in ("before", "after")
const out = joinpath(ARGS[2], ARGS[1])
mkpath(out)
function initrun(T, fl, deposition, walls)
    parts = fl in (:joint, :multi) ? 2 : 1
    cfg = setup((parts == 1 ? [DEUTERIUM] : HALVES)...; T)
    cfg = (; cfg..., launch = (; cfg.launch..., s = 0.62, sigma_span = 1e-5))
    feedback = (; SURFACE..., blend_span = (0.1, 0.5))
    ef = electrons(cfg; feedback, deposition)
    launch = fl == :single || parts == 1 ? ions : fl == :joint ? joint : one_of
    ion_feedback = parts == 1 ? feedback : (; feedback..., ion_populations = PAIRS)
    i = launch(cfg; feedback = ion_feedback, deposition)
    pe = T(Q(cfg.base.T[1]) / i.ray.temperature)
    p = [beams(cfg, 1, 1, 1 / parts, pe) for _ = 1:parts]
    options = walls ? WALLS : (;)
    return plasma(
        cfg,
        p,
        pe;
        rf_heating = fl == :ionly ? nothing : ef,
        ion_rf_heating = fl == :eonly ? nothing : i,
        options...,
    )
end
function damage(s, what)
    damaged = deepcopy(s)
    has_e = hasproperty(damaged, :rf_feedback)
    if has_e
        n, t = only(damaged.rf_feedback.samples)
        damaged.rf_feedback.samples[1] =
            what == :pe ? (n, 64t) : what == :n ? (64n, t / 64) : (n, t)
    end
    if hasproperty(damaged, :ion_rf_phase)
        m = damaged.ion_rf_phase.moments
        if m isa Matrix
            if what == :pe
                m[1, 1] *= 64
            elseif what == :n
                m[2:2:end, 1] .*= 64
            else
                m[3:2:end, 1] .*= 64
            end
        else
            k = what == :n ? 1 : what == :pi ? 2 : 3
            m[1] = Base.setindex(m[1], 64m[1][k], k)
        end
    end
    damaged
end
function same(@nospecialize(a), @nospecialize(b))
    a === b && return true
    typeof(a) === typeof(b) || return false
    if a isa AbstractArray
        return axes(a) == axes(b) && all(i -> same(a[i], b[i]), eachindex(a, b))
    elseif isbitstype(typeof(a)) || a isa Union{Number,Symbol,Type,AbstractString}
        return isequal(a, b)
    end
    return all(j -> same(getfield(a, j), getfield(b, j)), 1:nfields(a))
end
function bounds(st)
    m = st.mesh
    heat = st.rf_heating === nothing ? st.ion_rf_heating : st.rf_heating
    # Independent volume estimate for the unshifted, elongated test case.
    function volume(I)
        i, j = Tuple(I)
        r = Float64(m.r_inner) + (i - 1) * Float64(m.dx[1])
        R = Float64(m.R0) + r * cospi(2 * (j - 1) / m.n[2])
        return (i in (1, m.n[1]) ? 0.5 : 1) *
               r *
               R *
               Float64(m.elongation) *
               (2pi)^2 *
               Float64(m.dx[1]) / m.n[2]
    end
    mmax =
        maximum(((I, w),) -> Float64(w) / volume(I), only(heat.projection)) *
        (1 + 32eps(typeof(m.R0)))
    W = sum(p -> Float64(p.q) * sum(Float64, p.weight), st.owners)
    K = Float64(st.last_report.before[1])
    P = Float64(st.last_report.before[3]) * (st.closure.γ - 1)
    n, pe, pii = if st.ion_rf_phase !== nothing
        moments = st.ion_rf_phase.moments
        moments isa Matrix ? (sum(moments[2:2:end]), moments[1], sum(moments[3:2:end])) :
        only(moments)[[1, 3, 2]]
    else
        d, t = only(st.rf_feedback.samples)
        n0 = d / heat.ray.units[1]
        (n0, n0 * t / heat.ray.temperature, NaN)
    end
    ratios = (
        n = 64Float64(n) / (mmax * W),
        pe = 64Float64(pe) / (mmax * P),
        pii = 64Float64(pii) / (mmax * 2K / 3),
    )
    @show ratios
    @test all(x -> isnan(x) || x > 1, ratios)
end
function witness(args)
    T, fl, deposition, walls = args
    @show args
    run = initrun(args...)
    step!(run..., T(STEP))
    st = first(run)
    bounds(st)
    file = joinpath(out, string(fl))
    archive_run(file * ".arc", run...)
    save_checkpoint(file * ".raw", run...)
    original = H.load_run(file * ".arc")
    saved = original.state
    @test same(saved, deserialize(file * ".raw"))
    dest = initrun(args...)
    step!(dest..., T(STEP))
    step!(dest..., T(STEP))
    before = H._checkpoint_state(dest...)
    serialize(file * ".two", before)
    faults = fl == :eonly ? (:pe, :n) : (:pe, :n, :pi)
    for what in faults
        changed = damage(saved, what)
        serialize(file * ".bad.raw", changed)
        H.save_run(file * ".bad.arc", changed, original.meta)
        for (f, ext) in ((load_checkpoint!, "raw"), (load_archive!, "arc"))
            result = try
                f(dest..., file * ".bad." * ext)
                "accepted"
            catch err
                err isa ArgumentError || rethrow()
                sprint(showerror, err)
            end
            println((; T, fl, deposition, walls, what, f, result, step = first(dest).step))
            flush(stdout)
            if base
                @test result == "accepted" && first(dest).step == 1
                @test same(changed, H._checkpoint_state(dest...))
                H._restore_checkpoint_state!(dest..., before)
            else
                @test occursin("opening", result)
                @test same(before, H._checkpoint_state(dest...))
            end
        end
    end
    for (f, ext) in ((load_checkpoint!, "raw"), (load_archive!, "arc"))
        f(dest..., file * "." * ext)
        @test same(saved, H._checkpoint_state(dest...))
        step!(dest..., T(STEP))
        @test same(before, H._checkpoint_state(dest...))
        @test iszero(toroidal_annulus_diagnostics(dest...).accounting_defect)
    end
    @show Sys.maxrss()
    flush(stdout)
end
@testset "Physical bounds on saved opening moments" begin
    for args in CASES
        @testset "$(args)" witness(args)
    end
end
function workload(args, trial)
    file = joinpath(out, string(args[2]) * "_" * string(trial))
    init = @timed initrun(args...)
    run = init.value
    dt = args[1](STEP)
    advancing = @timed step!(run..., dt)
    diag = @timed toroidal_annulus_diagnostics(run...)
    @test iszero(diag.value.accounting_defect)
    raw = @timed save_checkpoint(file * ".raw", run...)
    archive = @timed archive_run(file * ".arc", run...)
    dest = initrun(args...)
    read_raw = @timed load_checkpoint!(dest..., file * ".raw")
    @test same(H._checkpoint_state(dest...), H._checkpoint_state(run...))
    read_archive = @timed load_archive!(dest..., file * ".arc")
    @test same(H._checkpoint_state(dest...), H._checkpoint_state(run...))
    if !base
        for (method, sfx) in ((load_checkpoint!, ".raw"), (load_archive!, ".arc"))
            old = joinpath(ARGS[2], "before", string(args[2]))
            method(dest..., old * sfx)
            @test same(H._checkpoint_state(dest...), H._checkpoint_state(run...))
            step!(dest..., dt)
            @test same(H._checkpoint_state(dest...), deserialize(old * ".two"))
        end
    end
    costs = (; init, advancing, diag, raw, archive, read_raw, read_archive)
    for key in keys(costs)
        t = costs[key]
        println(
            "perf,",
            join(
                (
                    args[2],
                    trial,
                    key,
                    t.time,
                    t.bytes,
                    t.gctime,
                    Int(Sys.maxrss()),
                    filesize(file * ".raw"),
                    filesize(file * ".arc"),
                ),
                ",",
            ),
        )
    end
    flush(stdout)
end
@testset "Warm costs and exact replay" begin
    for trial = 0:4, args in (isodd(trial) ? reverse(CASES) : CASES)
        workload(args, trial)
    end
end
