module Cam
include("common.jl")
include(joinpath(pwd(), "test", "device", "cuda_camcl_limits.jl"))
@testset "Uniform guide replay on prime lines" begin
    for n in (53, 103, 127, 257, 317), cartesian in (false, true)
        p = ParticleSet{1,Float64}(n)
        p.x[1] .= 0:n-1
        p.weight .= 0x1p52
        B = (fill(0x1p52, n), zeros(n), zeros(n))
        model = HybridModel(IsothermalElectrons(0.0))
        st = init_camcl!(
            cuda_camcl_stepper(
                (n,),
                (Float64(n),),
                model,
                to_gpu(p);
                dt = 0x1p-55,
                NB = 2,
                cartesian,
                B = map(gpu, B),
            ),
        )
        for stage = 0:1
            d = cuda_camcl_host_diagnostics(st)
            s = cuda_camcl_host_snapshot(st)
            @test (d.divergence_l2, d.divergence_max) == (0.0, 0.0)
            @test d.energy.magnetic == n * 0x1p103
            @test all(==(0x1p52), s.core.fields.B[1])
            @test d.step == stage
            mktempdir() do dir
                path = joinpath(dir, "raw")
                save_checkpoint(path, st)
                load_checkpoint!(st, path)
                @test isequal(cuda_camcl_host_snapshot(st), s)
            end
            stage == 0 && step_camcl!(st)
        end
    end
end
end
