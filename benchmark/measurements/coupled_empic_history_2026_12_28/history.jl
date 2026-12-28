# A complete coupled call, including calendar intervals, receipts and I/O.
using HybridPlasmaPIC, Test, Serialization, FFTW, LinearAlgebra, Random, Statistics
const H = HybridPlasmaPIC
BLAS.set_num_threads(1)
FFTW.set_num_threads(1)
@show VERSION pathof(H) Threads.nthreads() BLAS.get_num_threads() FFTW.get_num_threads()
@assert Threads.nthreads() == 1
const CASES = (
    line = ((128,), CIC()),
    plane = ((16, 8), CIC()),
    plane_tsc = ((16, 8), TSC()),
    plane_pcs = ((16, 8), PCS()),
    box = ((8, 4, 4), CIC()),
)
function build(n::NTuple{D}, shape, percell) where {D}
    L = ntuple(_ -> 1.0, D)
    h = 1 / (8maximum(n))
    count = percell * prod(n)
    rows = map(1:2) do s
        r = Xoshiro(29 + s)
        p = ParticleSet{D,Float64}(count; q = s == 1 ? -1 : 1, m = s == 1 ? 1 : 4)
        for x in p.x
            rand!(r, x)
        end
        for v in p.v
            randn!(r, v)
            v ./= 8
        end
        # Require a periodic crossing during the first interval.
        p.x[1][1] = 1 - h / 8
        p.v[1][1] = 1 / 4
        p.weight .= 1 / count
        p.id .= global_particle_id.(eachindex(p.id); species = s - 1)
        p
    end
    control = (
        pair = :projected_euler_heun_v1,
        metric = :component_max_v1,
        domain = shape isa PCS ? :pcs_continuous_v1 : :cic_tsc_continuous_v1,
        atol = (x = 1.0, v = 1.0, E = 1.0, B = 1.0, clock = 1e-12),
        rtol = (x = 0.0, v = 0.0, E = 0.0, B = 0.0, clock = 0.0),
        h_min = h / 16,
        h_max = h,
        max_trials = 1024,
        max_force_evals = 10^9,
        max_deposits = 10^9,
        max_fft_calls = 10^6,
        max_report_cells = 10^9,
    )
    st = EMPIC(
        FourierGrid(n, L),
        rows;
        c = 1.0,
        shape,
        species_dt = [h, 2h],
        event_budget = 1024,
        error_control = control,
    )
    phase = [2pi * (I[1] - 1) / n[1] for I in CartesianIndices(n)]
    st.E[2] .= sin.(phase) ./ 16
    st.B[3] .= sin.(phase) ./ 16
    init_empic!(st, rows)
    return st, rows, 2h
end

function endpoints(st, rows, d)
    state = (
        st.time[],
        st.step[],
        H._empic_event_fields(st),
        map(p -> (p.x, p.v, p.weight, p.id, p.tag), rows),
        d.last_error_control_report,
    )
    return deepcopy(state)
end

function checked(st, rows, dt)
    elapsed = @timed step_empic!(st, rows, dt)
    d = @timed electromagnetic_diagnostics(st, rows)
    report = d.value.last_error_control_report
    @test length(report.intervals) == 2
    @test sum(i -> i.costs.trials, report.intervals) == 2
    @test report.verification_costs.trials == 2
    prior = st.step[] == 1 ? 0 : 2
    @test report.admission_costs.trials == prior
    @test report.costs.trials == prior + 4
    @test all(i -> i.low.fields.rho_np1 != i.high.fields.rho_np1, report.intervals)
    @test sum(i -> i.dt, report.intervals) == dt
    @test report.costs.report_cells == H._ec_report_cells(report)
    return (;
        step = elapsed.time,
        allocations = elapsed.bytes,
        diagnostics = d.time,
        diagnostic_bytes = d.bytes,
        report = Base.summarysize(report),
        record = report.costs,
    ),
    d.value
end

function simulate(tag, percell, dir, mode)
    n, shape = CASES[tag]
    name = joinpath(dir, string(tag, "_", percell))
    raw = name * ".raw"
    arc = name * ".arc"
    data = name * ".ref"
    if mode == "write"
        st, rows, dt = build(n, shape, percell)
        checked(st, rows, dt)
        @test all(p -> p.x[1][1] < dt, rows)
        samples = map(1:5) do _
            stats, _ = checked(st, rows, dt)
            stats
        end
        state = endpoints(st, rows, electromagnetic_diagnostics(st, rows))
        @test st.step[] == 6 && st.time[] == 6dt
        saved = @timed save_checkpoint(raw, st, rows)
        archive = @timed archive_run(arc, st, rows; rng_seed = 17)
        _, d = checked(st, rows, dt)
        serialize(data, (state, endpoints(st, rows, d)))
        println((;
            tag,
            percell,
            markers = 2prod(n) * percell,
            dt,
            median_ms = 1000median(s -> s.step, samples),
            median_bytes = median(s -> s.allocations, samples),
            samples,
            files = (filesize(raw), filesize(arc)),
            save_ms = 1000 .* (saved.time, archive.time),
            save_bytes = (saved.bytes, archive.bytes),
            rss = Sys.maxrss(),
        ))
    elseif mode == "read"
        before, after = deserialize(data)
        for (kind, path, restore) in ((:raw, raw, load_checkpoint!), (:archive, arc, load_archive!))
            st, rows, dt = build(n, shape, percell)
            replay = @timed restore(st, rows, path)
            @test H._ec_identical(
                before,
                endpoints(st, rows, electromagnetic_diagnostics(st, rows)),
            )
            _, d = checked(st, rows, dt)
            @test H._ec_identical(after, endpoints(st, rows, d))
            println((;
                tag,
                percell,
                kind,
                restore_ms = 1000replay.time,
                restore_bytes = replay.bytes,
                rss = Sys.maxrss(),
            ))
        end
    else
        error("Use write or read")
    end
    flush(stdout)
end
# Use the same input files for every candidate. Time the four operations
# separately and check the full decoded record outside the timed calls.
function warm(tag, percell, dir)
    n, shape = CASES[tag]
    input = joinpath(dir, string(tag, "_", percell) * ".raw")
    original = deserialize(input)
    st, rows, _ = build(n, shape, percell)
    load_checkpoint!(st, rows, input)
    mktempdir() do scratch
        raw, arc = joinpath(scratch, "raw"), joinpath(scratch, "archive")
        function measure()
            a = @timed save_checkpoint(raw, st, rows)
            b = @timed archive_run(arc, st, rows; rng_seed = 17)
            @test H._ec_identical(original, deserialize(raw))
            @test H._ec_identical(original, load_archive(arc).state)
            c = @timed load_checkpoint!(st, rows, raw)
            @test H._ec_identical(original, H._checkpoint_state(st, rows))
            d = @timed load_archive!(st, rows, arc)
            @test H._ec_identical(original, H._checkpoint_state(st, rows))
            return (ms = map(x -> 1e3x.time, (a, b, c, d)), bytes = map(x -> x.bytes, (a, b, c, d)))
        end
        measure()
        GC.gc(true)
        samples = map(_ -> measure(), 1:3)
        med(f) = ntuple(i -> median(s -> f(s)[i], samples), 4)
        println((; tag, percell, ms = med(s -> s.ms), bytes = med(s -> s.bytes), samples))
        flush(stdout)
    end
end

mode, dir = ARGS[1:2]
mkpath(dir)
@testset "Coupled calendar $mode" begin
    names = length(ARGS) > 2 ? Symbol.(ARGS[3:end]) : keys(CASES)
    for tag in names, p in (2, 8)
        if mode == "warm"
            p == 8 && tag != :line && continue
            warm(tag, p, dir)
        else
            simulate(tag, p, dir, mode)
        end
        GC.gc(true)
    end
end
