module CudaClosed
using HybridPlasmaPIC, Test, Serialization
import CUDA

CUDA.functional() && CUDA.cuFFT.functional() || error("No NVIDIA device")
CUDA.allowscalar(false)

include("../../../test/device/support/cuda_implicit_yee_em.jl")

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
            current_correction = schema > 12 ? :longitudinal : :none,
        ),
    )
end

@testset "Explicit CUDA closing Ey" for schema = 1:3
    st = yee(schema, 0.25)
    dst = yee(schema, 0.25)
    before = cuda_yee_em_host_snapshot(dst)
    mktempdir() do dir
        raw, arc = joinpath(dir, "raw"), joinpath(dir, "arc")
        a = cuda_yee_em_host_snapshot(step!(st))
        @test a.schema == schema
        archive_run(arc, st; rng_seed = 0)
        a.fields.E[2][1] += 0.25
        serialize(raw, a)
        save_run(arc, a, load_run(arc).meta)
        for (restore, file) in ((load_checkpoint!, raw), (load_archive!, arc))
            @test_throws "electric receipt differs" restore(dst, file)
            @test isequal(cuda_yee_em_host_snapshot(dst), before)
        end
    end
end

end
