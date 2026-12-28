# At NB=2 the predecessor of 4floatmin(T) has its quarter rounded up to
# floatmin(T). Any accepted first step must stay admissible as an opening.
using HybridPlasmaPIC, Test
import CUDA
CUDA.functional() && CUDA.cuFFT.functional() || error("Physical GPU required")
CUDA.allowscalar(false)
devclock(a::Array{T,D}) where {T,D} = CUDA.CuArray{T,D,CUDA.DeviceMemory}(a)
function steady(T, D, cartesian)
    n = ntuple(_ -> 4, D)
    p = ParticleSet{D,T}(prod(n))
    for (j, I) in enumerate(CartesianIndices(n)), d = 1:D
        p.x[d][j] = I[d] - 1
    end
    ions = ParticleSet{D,T}(
        map(devclock, p.x),
        map(devclock, p.v),
        devclock(p.weight),
        devclock(p.id),
        devclock(p.tag),
        p.q,
        p.m,
    )
    law = HybridModel(IsothermalElectrons(zero(T)))
    kw = cartesian ? (; cartesian = true) : (;)
    return init_camcl!(cuda_camcl_stepper(n, T.(n), law, [ions]; dt = T(1 / 8), NB = 2, kw...))
end
function clockcase(T, D, cartesian)
    threshold = 4floatmin(T)
    for h in (threshold, prevfloat(threshold))
        @test h / 2 / 2 >= floatmin(T)
        st = steady(T, D, cartesian)
        step_camcl!(st, h; NB = 2)
        one = cuda_camcl_host_snapshot(st)
        @test one.core.time == h
        step_camcl!(st, T(1 / 8); NB = 2)
        println((;
            T,
            D,
            cartesian,
            h,
            threshold,
            subhalf = h / 2 / 2,
            opened = st.receipt.opening_time,
        ))
        two = cuda_camcl_host_snapshot(st)
        @test two.core.step == 2
        @test two.receipt.opening_time == h
        mktempdir() do dir
            path = joinpath(dir, "receipt")
            save_checkpoint(path, st)
            restore = steady(T, D, cartesian)
            load_checkpoint!(restore, path)
            @test isequal(two, cuda_camcl_host_snapshot(restore))
        end
    end
end
@testset "CAM-CL opening-clock lower bound" begin
    @testset "$T D$D cartesian=$cartesian" for (T, D, cartesian) in (
        (Float64, 1, false),
        (Float64, 2, true),
        (Float32, 2, true),
    )
        clockcase(T, D, cartesian)
    end
end
