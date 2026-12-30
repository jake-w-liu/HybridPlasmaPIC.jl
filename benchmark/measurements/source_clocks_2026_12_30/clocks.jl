# Run under Julia 1.13, e.g. julia --startup-file=no --threads=1 --project=. clocks.jl before
# The after run requires both semantic refusals and unchanged targets in both file formats.
using HybridPlasmaPIC, Random, Test, Serialization, LinearAlgebra, FFTW
const H = HybridPlasmaPIC
BLAS.set_num_threads(1)
FFTW.set_num_threads(1)
const BEFORE = only(ARGS) == "before"
only(ARGS) in ("before", "after") || error("use before or after")
const A = 3 / 32
const B = 3 / 128
const CAP = 1 / 8
const SMALL = 1 / 16
const TOL = (x = 0.5, v = 0.5, E = 0.5, B = 0.5, clock = 1e-13)
const CONTROL = (
    pair = :projected_euler_heun_v1,
    metric = :component_max_v1,
    domain = :cic_tsc_continuous_v1,
    atol = TOL,
    rtol = map(zero, TOL),
    h_min = 1 / 1024,
    h_max = 1 / 4,
    max_trials = 1000,
    max_force_evals = 10_000,
    max_deposits = 100_000,
    max_fft_calls = 100_000,
    max_report_cells = 1_000_000,
)
const MODES = (
    synchronous = (; n_sub = 3),
    dividing = (; n_sub = 3, species_stride = [1, 3]),
    persistent = (; species_dt = [1 / 16, 1 / 8], event_budget = 64),
    full = (; species_dt = [1 / 16, 1 / 8], event_budget = 64, error_control = CONTROL),
)
function build(name, dt = CAP, seed = 17)
    grid = FourierGrid((4,), (2.0,))
    particles = [ParticleSet{1,Float64}(8; q, m = 1) for q in (-1, 1)]
    for ps in particles
        ps.x[1] .= (1:2:15) ./ 8
        ps.weight .= 1 / 64
        ps.v[2] .= ps.q / 32
    end
    inner = EMPIC(grid, particles; c = 2, shape = CIC(), MODES[name]...)
    st = CollisionalEMPICStepper(
        inner,
        particles;
        dt,
        rng = Xoshiro(seed),
        coulomb_log = [0.0 1.0; 1.0 0.0],
        epsilon0 = 1,
        weight_to_number = 1,
        angle_law = :exact_mean,
        u_floor = 1,
        collision_velocity_policy = name == :full ? :full_time_endpoint : :integer_endpoint,
        split = :coulomb_field_coulomb,
    )
    return init!(st, particles), particles
end

words(rng) = rng === nothing ? nothing : ntuple(i -> getfield(rng, i), fieldcount(typeof(rng)))
function snapshot(run)
    s = deepcopy(H._checkpoint_state(run...))
    return merge(
        s,
        (rng = words(s.rng), source_rng_before = words(get(s, :source_rng_before, nothing))),
    )
end

function clock_trial(dir, name)
    calendar = name in (:persistent, :full)
    original = build(name)
    step!(original..., A)
    step!(original..., B)
    raw = joinpath(dir, "raw")
    archive = joinpath(dir, "archive")
    save_checkpoint(raw, original...)
    archive_run(archive, original...; rng_seed = 17)
    s = deserialize(raw)
    edited = if calendar
        # The total passes 2*SMALL but the known first request cannot pass SMALL.
        @test A + B <= 2SMALL && B <= SMALL < A
        @test electromagnetic_diagnostics(original...).source_time == Rational{BigInt}(A + B)
        merge(s, (dt = SMALL,))
    else
        t = nextfloat(A + B)
        @test s.source_time == A + B
        merge(s, (source_time = t, inner = merge(s.inner, (time = t,))))
    end
    badraw = joinpath(dir, "badraw")
    badarchive = joinpath(dir, "badarchive")
    serialize(badraw, edited)
    H.save_run(badarchive, edited, H.load_run(archive).meta)
    saved = snapshot(original)
    step!(original..., B)
    expected = snapshot(original)
    for (load!, valid, bad) in
        ((load_checkpoint!, raw, badraw), (load_archive!, archive, badarchive))
        target = build(name, calendar ? SMALL : CAP, 42)
        step!(target..., B)
        previous = snapshot(target)
        refused = false
        try
            load!(target..., bad)
        catch err
            err isa ArgumentError || rethrow()
            msg =
                calendar ? "earlier requests exceed the dt cap" :
                "clock cannot follow its first macro"
            occursin(msg, sprint(showerror, err)) || rethrow()
            refused = true
        end
        same = isequal(previous, snapshot(target))
        println((; name, mode = basename(valid), refused, preserved = same))
        @test refused == same == !BEFORE
        if !BEFORE
            # Rollback permits the next step from the unchanged RNG and clock.
            control = build(name, calendar ? SMALL : CAP, 42)
            step!(control..., B)
            step!(control..., B)
            step!(target..., B)
            @test isequal(snapshot(target), snapshot(control))
        end
        restored = build(name, CAP, 73)
        load!(restored..., valid)
        @test isequal(saved, snapshot(restored))
        step!(restored..., B)
        @test isequal(expected, snapshot(restored))
    end
end

println((; version = VERSION, mode = only(ARGS), threads = Threads.nthreads()))
@testset "Clock acceptance and continuation" begin
    mktempdir(@__DIR__) do dir
        for name in keys(MODES)
            @testset "$name" begin
                clock_trial(dir, name)
            end
        end
    end
end
