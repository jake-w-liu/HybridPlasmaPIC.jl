using HybridPlasmaPIC, Test
import CUDA
include(joinpath(@__DIR__, "src/test/device/support/cuda_implicit_yee_em.jl"))
for mean in (0.0, 0x1p-45, -ldexp(1.0, -45), 0x1p-29, -ldexp(1.0, -29))
    p = resident(ParticleSet{1,Float64}(0; q = 1, m = 1))
    st = cuda_implicit_yee_em_stepper(
        (8,),
        (8.0,),
        p;
        dt = 1 / 8,
        background_charge = device(0x1p20 .* (-1.0) .^ (0:7)),
        mean_electric_x = mean,
    )
    result = try
        s = snapshot(init!(st))
        sum(BigFloat, s.fields.E[1]) / 8
    catch e
        e isa ArgumentError || rethrow()
        sprint(showerror, e)
    end
    println((; mean, result))
    flush(stdout)
end
