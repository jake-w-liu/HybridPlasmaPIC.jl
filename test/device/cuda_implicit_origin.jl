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
