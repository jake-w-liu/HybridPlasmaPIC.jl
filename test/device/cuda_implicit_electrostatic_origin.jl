using HybridPlasmaPIC, Test, Serialization
import CUDA

CUDA.functional() || error("The implicit electrostatic restart suite requires an NVIDIA GPU")
CUDA.allowscalar(false)

include("support/cuda_implicit_yee_em.jl")

function electrostatic(mean)
    p = ParticleSet{1,Float64}(1; q = 1, m = 1)
    p.x[1][1], p.v[1][1], p.weight[1] = 1.25, 0.1, 0.25
    return init!(
        cuda_implicit_electrostatic_stepper(
            8,
            8.0,
            [resident(p)];
            dt = 0.125,
            background_charge = -0.25 / 8,
            mean_electric = mean,
        ),
    )
end

@testset "The first implicit electrostatic opening retains its initial mean" begin
    snap = cuda_implicit_electrostatic_host_snapshot
    state = electrostatic(0.25)
    seed = snap(state)
    saved = snap(step!(state))
    @test saved.schema == 1
    @test isequal(saved.opening.fields, seed.fields)
    @test sum(seed.fields.Ex) / 8 == 0.25
    @test sum(saved.fields.Ex) / 8 != 0.25
    @test maximum(abs, saved.opening.fields.rho) > 0
    mktempdir() do dir
        raw, arc = joinpath(dir, "raw"), joinpath(dir, "arc")
        save_checkpoint(raw, state)
        archive_run(arc, state; rng_seed = 12)
        expected = snap(step!(state))
        for (restore!, path) in ((load_checkpoint!, raw), (load_archive!, arc))
            dest = electrostatic(0.25)
            restore!(dest, path)
            @test isequal(snap(dest), saved)
            @test isequal(snap(step!(dest)), expected)
        end

        # Retain the entire nonlinear witness and change only the prescribed mean.
        bad = (; saved..., configuration = (; saved.configuration..., mean_electric = 0.0))
        serialize(raw, bad)
        save_run(arc, bad, load_run(arc).meta)
        other = electrostatic(0.0)
        control = electrostatic(0.0)
        before = snap(other)
        @test before.configuration == bad.configuration
        for (restore!, path) in ((load_checkpoint!, raw), (load_archive!, arc))
            @test_throws "implicit initial Gauss field" restore!(other, path)
            @test isequal(snap(other), before)
        end
        @test isequal(snap(step!(other)), snap(step!(control)))
    end
end
