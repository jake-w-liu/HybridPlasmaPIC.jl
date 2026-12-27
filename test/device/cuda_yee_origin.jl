using HybridPlasmaPIC, Test, Serialization
import CUDA

CUDA.functional() && CUDA.cuFFT.functional() ||
    error("The periodic Yee restart suite requires an NVIDIA GPU and cuFFT")
CUDA.allowscalar(false)

include("support/cuda_implicit_yee_em.jl")

function yee(schema, mean)
    p = ParticleSet{1,Float64}(1; q = 1, m = 1)
    p.x[1][1], p.v[1][1], p.weight[1] = 1.25, 0.1, 0.25
    code = schema - 1
    return init!(
        cuda_yee_em_stepper(
            (8,),
            (8.0,),
            resident(p);
            dt = 0.125,
            background_charge = -0.25 / 8,
            mean_electric_x = mean,
            shape = (CIC(), TSC(), PCS())[mod(code, 3)+1],
            subcycles = isodd(code ÷ 3) ? 2 : 1,
            relativistic = isodd(code ÷ 6),
            current_correction = mod(code, 24) >= 12 ? :longitudinal : :none,
            boris_certificate = schema > 24 ? :particle : :batch,
        ),
    )
end

@testset "Periodic Yee initial Gauss field, schema $schema" for schema in
                                                                Iterators.flatten((1:30, 37:42))
    snap = cuda_yee_em_host_snapshot
    state = yee(schema, 0.25)
    mktempdir() do dir
        raw, arc = joinpath(dir, "raw"), joinpath(dir, "arc")
        for k = 0:2
            saved = snap(state)
            @test (saved.step, saved.schema) == (k, schema)
            @test (sum(saved.previous.E[1]) / 8 ≈ 0.25) == (k <= 1)
            save_checkpoint(raw, state)
            archive_run(arc, state; rng_seed = 12)
            expected = snap(step!(state))
            for (restore!, path) in ((load_checkpoint!, raw), (load_archive!, arc))
                dest = yee(schema, 0.25)
                restore!(dest, path)
                @test isequal(snap(dest), saved)
                @test isequal(snap(step!(dest)), expected)
            end

            # The recorded opening is the seed only at steps zero and one.
            k > 1 && continue
            bad = (; saved..., configuration = (; saved.configuration..., mean_electric_x = 0.0))
            serialize(raw, bad)
            save_run(arc, bad, load_run(arc).meta)
            other = yee(schema, 0.0)
            before = snap(other)
            @test before.configuration == bad.configuration
            for (restore!, path) in ((load_checkpoint!, raw), (load_archive!, arc))
                @test_throws "initial Gauss replay" restore!(other, path)
                @test isequal(snap(other), before)
            end
            @test isequal(snap(step!(other)), snap(step!(yee(schema, 0.0))))
        end
    end
end

@testset "Both writers verify the live orbit before publication" begin
    for schema in (7, 10, 19, 22, 25, 28, 37, 40)
        state = step!(yee(schema, 0.25))
        snap = cuda_yee_em_host_snapshot
        expected = snap(state)
        mktempdir() do dir
            raw, arc = joinpath(dir, "raw"), joinpath(dir, "arc")
            save_checkpoint(raw, state)
            archive_run(arc, state; rng_seed = 12)
            originals = (read(raw), read(arc))
            for v in (only(state.species).v[2], only(state.opening_position.accepted))
                original = Array(v)
                copyto!(v, original .+ 0.125)
                @test_throws "endpoint replay" save_checkpoint(raw, state)
                @test_throws "endpoint replay" archive_run(arc, state; rng_seed = 12)
                @test (read(raw), read(arc)) == originals
                copyto!(v, original)
                @test isequal(snap(state), expected)
            end
            restored = yee(schema, 0.25)
            load_checkpoint!(restored, raw)
            @test isequal(snap(restored), expected)
            load_archive!(restored, arc)
            @test isequal(snap(step!(restored)), snap(step!(state)))
        end
    end
end
