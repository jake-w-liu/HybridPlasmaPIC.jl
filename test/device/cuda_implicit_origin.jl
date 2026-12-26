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
