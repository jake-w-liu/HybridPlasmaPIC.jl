using HybridPlasmaPIC
import CUDA
CUDA.functional() && CUDA.cuFFT.functional() || error("Physical device required")
CUDA.allowscalar(false)
include(joinpath(pwd(), "test/device/support/cuda_implicit_yee_em.jl"))
println((version = VERSION, cuda = pkgversion(CUDA), device = CUDA.name(CUDA.device())))
function make(q, k)
    p = ParticleSet{1,Float64}(8; q, m = 1)
    p.x[1] .= 0:7
    p.weight .= 3 * exp2(Float64(k))
    return resident(p)
end
for q in (1, -1), fixed in (1.0, (-1.0) .^ (0:7))
    s = cuda_implicit_yee_em_stepper(
        (8,),
        (8.0,),
        [make(s, k) for s in (q, -q) for k in (200, 140, 80)];
        dt = 0.25,
        background_charge = fixed isa Vector ? device(fixed) : fixed,
    )
    try
        state = snapshot(init!(s))
        println((; q, fixed, rho = state.fields.rho, ex = state.fields.E[1]))
    catch e
        println((; q, fixed, err = sprint(showerror, e)))
    end
end
