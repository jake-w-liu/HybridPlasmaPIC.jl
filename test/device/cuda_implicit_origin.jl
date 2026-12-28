using HybridPlasmaPIC, Test, Serialization
import CUDA

CUDA.functional() && CUDA.cuFFT.functional() ||
    error("The implicit Yee restart suite requires an NVIDIA GPU and cuFFT")
CUDA.allowscalar(false)

include("support/cuda_implicit_yee_em.jl")

function periodic(schema, mean)
    p = ParticleSet{1,Float64}(1; q = 1, m = 1)
    p.x[1][1], p.v[1][1], p.weight[1] = 1.25, 0.1, 0.25
    st = cuda_implicit_yee_em_stepper(
        (8,),
        (8.0,),
        resident(p);
        dt = 0.125,
        background_charge = -0.25 / 8,
        mean_electric_x = mean,
        kinematics = schema > 4 ? :relativistic : :nonrelativistic,
        variable_dt = iseven(schema),
        max_crossings = schema in (3, 4, 7, 8) ? 8 : 0,
    )
    return init!(st)
end

@testset "The initial periodic mean binds the first opening, schema $schema" for schema = 1:8
    state = periodic(schema, 0.25)
    saved = snapshot(step!(state))
    @test saved.schema == schema
    @test sum(saved.opening.fields.E[1]) / 8 ≈ 0.25
    @test sum(saved.fields.E[1]) / 8 != 0.25
    mktempdir() do dir
        raw, arc = joinpath(dir, "raw"), joinpath(dir, "arc")
        save_checkpoint(raw, state)
        archive_run(arc, state; rng_seed = 12)
        expected = snapshot(step!(state))
        for (restore!, path) in ((load_checkpoint!, raw), (load_archive!, arc))
            dest = periodic(schema, 0.25)
            restore!(dest, path)
            @test isequal(snapshot(dest), saved)
            @test isequal(snapshot(step!(dest)), expected)
        end

        # The motion and currents still replay, and every divergence
        # is unchanged. Only the initialization constraint separates them.
        bad = (; saved..., configuration = (; saved.configuration..., mean_electric_x = 0.0))
        serialize(raw, bad)
        save_run(arc, bad, load_run(arc).meta)
        other = periodic(schema, 0.0)
        before = snapshot(other)
        @test before.configuration == bad.configuration
        for (restore!, path) in ((load_checkpoint!, raw), (load_archive!, arc))
            @test_throws "initial Gauss field" restore!(other, path)
            @test isequal(snapshot(other), before)
        end
    end
end

@testset "The first periodic interval must admit its field coefficients" begin
    tiny = floatmin(Float64)
    for schema in (2, 4, 6, 8)
        st = periodic(schema, 0.25)
        seed = snapshot(st)
        # With dx = c = 1, the half electric factor would be subnormal.
        @test_throws "half electric factor" step!(st; dt = tiny)
        @test isequal(snapshot(st), seed)
        step!(st; dt = 0.0625)
        saved = snapshot(step!(st))
        @test saved.interval.time == 0.0625
        mktempdir() do dir
            raw, arc = joinpath(dir, "raw"), joinpath(dir, "arc")
            save_checkpoint(raw, st)
            archive_run(arc, st; rng_seed = 12)
            dest = periodic(schema, 0.25)
            load_checkpoint!(dest, raw)
            @test isequal(snapshot(dest), saved)
            # The last step still adds up and replays with its real dt.
            interval = (; saved.interval..., time = tiny)
            bad = (; saved..., interval, time = tiny + interval.dt)
            serialize(raw, bad)
            save_run(arc, bad, load_run(arc).meta)
            for (restore!, path) in ((load_checkpoint!, raw), (load_archive!, arc))
                @test_throws "half electric factor" restore!(dest, path)
                @test isequal(snapshot(dest), saved)
            end
            @test isequal(snapshot(step!(dest)), snapshot(step!(st)))
        end
    end

    # At half the cell width the same first duration is valid in vacuum.
    empty = resident(ParticleSet{1,Float64}(0; q = 1, m = 1))
    vacuum = cuda_implicit_yee_em_stepper((8,), (4.0,), empty; dt = 0.125, variable_dt = true)
    init!(vacuum)
    step!(vacuum; dt = tiny)
    a = snapshot(step!(vacuum))
    @test a.interval.time == tiny && a.time == 0.125 && a.step == 2
    mktempdir() do dir
        raw = joinpath(dir, "vacuum")
        save_checkpoint(raw, vacuum)
        init!(vacuum)
        load_checkpoint!(vacuum, raw)
        @test isequal(snapshot(vacuum), a)
    end
end

# At step three only the total of the two earlier durations remains.
# If both had admitted the required coefficients, monotonicity of
# addition would keep this total on the admitted side of the bound.
function earlier_interval(st, snap, valid, invalid)
    before = snap(st)
    @test_throws ArgumentError step!(st; dt = invalid)
    @test isequal(snap(st), before)
    step!(st; dt = valid)
    step!(st; dt = valid)
    saved = snap(step!(st))
    @test saved.interval.time == valid + valid
    opening = invalid + invalid
    interval = (; saved.interval..., time = opening)
    bad = (; saved..., interval, time = opening + interval.dt)
    @test bad.time > opening
    mktempdir() do dir
        raw, arc = joinpath(dir, "raw"), joinpath(dir, "arc")
        save_checkpoint(raw, st)
        archive_run(arc, st; rng_seed = 17)
        for (restore!, path) in ((load_checkpoint!, raw), (load_archive!, arc))
            restore!(st, path)
            @test isequal(snap(st), saved)
        end
        serialize(raw, bad)
        save_run(arc, bad, load_run(arc).meta)
        for (restore!, path) in ((load_checkpoint!, raw), (load_archive!, arc))
            @test_throws ArgumentError restore!(st, path)
            @test isequal(snap(st), saved)
        end
        @test step!(st) === st
    end
end

@testset "Earlier periodic intervals admit all coefficients" begin
    tiny = floatmin(Float64)
    for (mass, frequency, dt, valid, invalid) in (
        (1, nothing, 0.125, 2tiny, tiny),
        (256, nothing, 0.125, 256tiny, 128tiny),
        (1, 1.0, 0.125, 0x1p-510, 0x1p-512),
        (1, nothing, 0x1p500, 0x1p501, 0x1p514),
        (1, 256.0, 0x1p490, 0x1p494, 0x1p507),
    )
        ps = resident(ParticleSet{1,Float64}(0; q = 1, m = mass))
        st = cuda_implicit_yee_em_stepper(
            (8,),
            (8.0,),
            ps;
            dt,
            variable_dt = true,
            response_frequency = frequency,
        )
        earlier_interval(init!(st), snapshot, valid, invalid)
    end
end

@testset "Earlier PEC intervals admit fine coefficients" begin
    tiny = floatmin(Float64)
    solve = (atol = 1e-13, rtol = 1e-13, max_iterations = 8)
    for (method, rel, valid) in ((solve, false, 4tiny), (nothing, true, 1024tiny)), s in (1, 3)
        ps = resident(ParticleSet{1,Float64}(0; q = 1, m = 256))
        st = cuda_yee_pec_em_stepper(
            (8,),
            (16.0,),
            ps;
            dt = s / 8,
            subcycles = s,
            variable_dt = true,
            implicit = method,
            relativistic = rel,
        )
        earlier_interval(st, cuda_yee_em_host_snapshot, s * valid, s * valid / 2)
    end
end

@testset "The earlier PEC CFL also bounds very long histories" begin
    ps = resident(ParticleSet{1,Float64}(0; q = 1, m = 1))
    st = cuda_yee_pec_em_stepper(
        (8,),
        (8.0,),
        ps;
        dt = 0.75,
        variable_dt = true,
        implicit = (atol = 1e-13, rtol = 1e-13, max_iterations = 5),
    )
    for _ = 1:3
        step!(st)
    end
    saved = cuda_yee_em_host_snapshot(st)
    # The latest addition advances. Even adding 1.0 at every earlier
    # step would leave the clock below this claimed opening.
    prior, start = (1 << 51) + 1, 0x1.8p51
    @test prior < start < start + saved.interval.dt
    interval = (; saved.interval..., time = start, step = prior)
    bad = (; saved..., interval, time = start + interval.dt, step = prior + 1)
    mktempdir() do dir
        raw = joinpath(dir, "raw")
        serialize(raw, bad)
        @test_throws ArgumentError load_checkpoint!(st, raw)
        @test isequal(cuda_yee_em_host_snapshot(st), saved)
    end
end

@testset "Interior variable histories agree with coefficient replay" begin
    K = Base.get_extension(HybridPlasmaPIC, :HybridPlasmaPICCUDAExt)
    for frequency in (nothing, 0.0, 0.125)
        ps = resident(ParticleSet{1,Float64}(0; q = -1, m = 2))
        st = init!(
            cuda_implicit_yee_em_stepper(
                (8,),
                (8.0,),
                ps;
                dt = 0.125,
                variable_dt = true,
                response_frequency = frequency,
            ),
        )
        cfg, courant = st.configuration, st.reference_courant
        for h in (cfg.dt / 2, 0.1, cfg.dt, 0.2, 2 * cfg.dt, 4 * cfg.dt)
            for prior in (2, 5, 97, 1025)
                start = foldl(+, fill(h, prior); init = 0.0)
                interval = (; time = start, step = prior, dt = cfg.dt)
                @test K._ciy_interior_history(cfg, start, prior, courant) == (h <= 2 * cfg.dt)
                @test K._ciy_clock(cfg, start + cfg.dt, prior + 1, interval)
                @test K._ciy_clock(cfg, start + cfg.dt, prior + 1, interval, courant)
            end
        end
        for k = 1:5
            step!(st; dt = isodd(k) ? cfg.dt / 2 : cfg.dt)
        end
        @test snapshot(st).time == 7 / 16
    end
end

# No change to the latest fields, orbit or work. The altered count would
# require a previous duration below the coefficient floor, or a stalled clock.
function check_stalled_opening(st, snap, start, prior; admissible)
    saved = snap(st)
    interval = (; saved.interval..., time = start, step = prior)
    time = start + interval.dt
    @test start < time
    altered = (; saved..., time, interval, step = prior + 1)
    mktempdir() do dir
        raw, arc = joinpath(dir, "raw"), joinpath(dir, "arc")
        archive_run(arc, st; rng_seed = 18)
        serialize(raw, altered)
        save_run(arc, altered, load_run(arc).meta)
        for (restore!, path) in ((load_checkpoint!, raw), (load_archive!, arc))
            if admissible
                restore!(st, path)
                @test isequal(snap(st), altered)
                @test step!(st) === st
            else
                @test_throws ArgumentError restore!(st, path)
                @test isequal(snap(st), saved)
            end
        end
    end
end

@testset "Earlier coefficient floors still require a strictly advancing clock" begin
    n = 1 << 53
    empty() = resident(ParticleSet{1,Float64}(0; q = 1, m = 1))
    # The response is h^2 * floatmin(), so no earlier h < 1 is admissible.
    # After n steps the opening is at least n, and one more must advance.
    for (prior, start, valid) in
        ((n, Float64(n), true), (n + 1, nextfloat(Float64(n)), true), (n + 1, Float64(n), false))
        st = init!(
            cuda_implicit_yee_em_stepper(
                (8,),
                (8.0,),
                empty();
                dt = 2.0,
                variable_dt = true,
                response_frequency = 0x1p-510,
            ),
        )
        @test_throws ArgumentError step!(st; dt = prevfloat(1.0))
        step!(st; dt = 1.0)
        step!(st)
        check_stalled_opening(st, snapshot, start, prior; admissible = valid)
    end

    # With dx = 4 even h = 4floatmin() gives a subnormal magnetic factor.
    # After n steps at least n * 4floatmin() has elapsed. A further n
    # advances increase this by at least two exponent bands.
    h = 4floatmin()
    @test nextfloat(n * h, n) > 2n * h
    for implicit in (nothing, (atol = 1e-13, rtol = 1e-13, max_iterations = 5))
        st = cuda_yee_pec_em_stepper(
            (8,),
            (32.0,),
            empty();
            dt = 0.125,
            variable_dt = true,
            implicit,
        )
        @test_throws ArgumentError step!(st; dt = h)
        step!(st; dt = 2h)
        step!(st)
        check_stalled_opening(st, cuda_yee_em_host_snapshot, 2n * h, 2n; admissible = false)
    end
end
