# Isolate a stationary mixed-speed population parallel to B. All fields and
# positions remain constant, every Boris increment is exactly zero.
using HybridPlasmaPIC, Test
import CUDA
CUDA.functional() && CUDA.cuFFT.functional() || error("Physical GPU required")
CUDA.allowscalar(false)
device(a::Array{T,D}) where {T,D} = CUDA.CuArray{T,D,CUDA.DeviceMemory}(a)
function mixed(kind, small)
    n = (8,)
    L = (8.0,)
    p = ParticleSet{1,Float64}(8)
    p.x[1] .= 0:7
    p.v[2] .= repeat([small, 1.0], 4)
    ion = ParticleSet{1,Float64}(
        map(device, p.x),
        map(device, p.v),
        device(p.weight),
        device(p.id),
        device(p.tag),
        p.q,
        p.m,
    )
    B = map(device, (zeros(8), ones(8), zeros(8)))
    m = HybridModel(IsothermalElectrons(0.0))
    h = 1 / 32
    if kind == :rk4
        st = init!(cuda_hybrid_stepper(n, L, m, [ion]; dt = h, B))
        step!(st)
    else
        kw = kind == :cartesian ? (; cartesian = true) : (;)
        st = init_camcl!(cuda_camcl_stepper(n, L, m, [ion]; dt = h, B, kw...))
        step_camcl!(st, h; NB = 2)
        @test cuda_camcl_host_snapshot(st).core.step == 1
    end
    @test map(Array, ion.x) == p.x
    @test map(Array, ion.v) == p.v
    @test map(Array, st.fields.B) == (zeros(8), ones(8), zeros(8))
    @test all(a -> all(iszero, Array(a)), st.fields.E)
    return true
end
@testset "Parallel steady state" begin
    for kind in (:rk4, :legacy, :cartesian), small in (1.0, 1 / 16)
        @test mixed(kind, small)
    end
end
