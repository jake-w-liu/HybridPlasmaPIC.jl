using HybridPlasmaPIC, FFTW, LinearAlgebra, Serialization, Test, Statistics
const workspace, side = ARGS
@assert side in ("prior", "post")
f = joinpath(pwd(), "benchmark/ionizing_electrostatic.jl")
Base.include_string(@__MODULE__, first(split(read(f, String), "cost(sample) =")), f)
include(joinpath(pwd(), "benchmark/source_restart.jl"))
const H = HybridPlasmaPIC
function setup(moments)
    s = particles()
    g = FourierGrid((CELLS,), (1.0,))
    gas = [(inventory = (j % 11 + 1) / 1024, velocity = (1 / 32, 0.0, 0.0)) for j = 1:CELLS]
    options =
        moments ?
        (
            neutral_cell_baths = [(; row..., thermal_energy = 0.0) for row in gas],
            neutral_cell_bath_transport = :ballistic_moments,
        ) : (neutral_cells = gas, neutral_cell_transport = :ballistic_periodic)
    st = IonizingElectrostaticPIC(
        g,
        s;
        rng = Xoshiro(2),
        cross_section = 0.0,
        E_iz = 1.0,
        options...,
    )
    init!(st, s)
    (st, s)
end
cost(t) = (; ms = 1000t.time, bytes = t.bytes, gc = 1000t.gctime)
function acquire(moments)
    setup(moments)
    start = @timed setup(moments)
    st, s = start.value
    step!(st, s, STEP)
    electrostatic_diagnostics(st, s)
    path = joinpath(workspace, side, "warm")
    save_checkpoint(path, st, s)
    load_checkpoint!(setup(moments)..., path)
    archive_run(path * ".arc", st, s; rng_seed = 2)
    load_archive!(setup(moments)..., path * ".arc")
    GC.gc()
    println((;
        moments,
        setup = cost(start),
        begin_heap = Base.gc_live_bytes(),
        begin_peak = Sys.maxrss(),
    ))
    for j = 2:48
        step = @timed step!(st, s, STEP)
        if j ∉ (3, 6, 12, 24, 48)
            println((; moments, j, advance = cost(step)))
            continue
        end
        label = string(moments ? "bath_" : "stock_", j)
        path = joinpath(workspace, side, label)
        report = @timed electrostatic_diagnostics(st, s)
        saved = @timed save_checkpoint(path, st, s)
        archived = @timed archive_run(path * ".arc", st, s; rng_seed = 2)
        raw, arc = setup(moments), setup(moments)
        r = @timed load_checkpoint!(raw..., path)
        a = @timed load_archive!(arc..., path * ".arc")
        state = H._checkpoint_state(st, s)
        @test same(state, H._checkpoint_state(raw...))
        @test same(state, H._checkpoint_state(arc...))
        @test same(report.value, electrostatic_diagnostics(raw...))
        @test same(report.value, electrostatic_diagnostics(arc...))
        @test st.total.events == 0
        serialize(path * ".diag", report.value)
        step!(raw..., STEP)
        step!(arc..., STEP)
        subsequent = H._checkpoint_state(raw...)
        @test same(subsequent, H._checkpoint_state(arc...))
        save_checkpoint(path * ".next", raw...)
        if side == "post"
            baseline = joinpath(workspace, "prior", label)
            @test same(state, deserialize(baseline))
            @test same(report.value, deserialize(baseline * ".diag"))
            @test same(subsequent, deserialize(baseline * ".next"))
            for (loader, suffix) in ((load_checkpoint!, ""), (load_archive!, ".arc"))
                resumed = setup(moments)
                loader(resumed..., baseline * suffix)
                @test same(state, H._checkpoint_state(resumed...))
                @test same(report.value, electrostatic_diagnostics(resumed...))
                step!(resumed..., STEP)
                @test same(subsequent, H._checkpoint_state(resumed...))
            end
        end
        GC.gc()
        println(
            "SAMPLE ",
            (;
                moments,
                j,
                advance = cost(step),
                diagnostics = cost(report),
                save = cost(saved),
                raw_load = cost(r),
                archive = cost(archived),
                archive_load = cost(a),
                raw_bytes = filesize(path),
                archive_bytes = filesize(path * ".arc"),
                state_bytes = Base.summarysize(state),
                heap = Base.gc_live_bytes(),
                peak = Sys.maxrss(),
            ),
        )
        flush(stdout)
    end
end
@testset "Quiet 1/8-cell transport at model scale" for mode in (false, true)
    acquire(mode)
end
