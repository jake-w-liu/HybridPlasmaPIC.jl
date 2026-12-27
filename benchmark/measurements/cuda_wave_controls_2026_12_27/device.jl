# Separate matched TSC experiment. Keep the original CIC --single run.
using HybridPlasmaPIC, Test
import CUDA
CUDA.functional() && CUDA.cuFFT.functional() || error("An NVIDIA GPU and cuFFT are required")
CUDA.allowscalar(false)
include("electrostatic.jl")

device(a::Vector{T}) where {T} = CUDA.CuArray{T,1,CUDA.DeviceMemory}(a)
function advance(ps::ParticleSet{D,T}, m) where {D,T}
    row = ParticleSet{D,T}(
        map(device, ps.x),
        map(device, ps.v),
        device(ps.weight),
        device(ps.id),
        device(ps.tag),
        ps.q,
        ps.m,
    )
    st = cuda_electrostatic_stepper(
        ntuple(_ -> m, D),
        ntuple(_ -> T(8), D),
        row;
        dt = T(1 / STEPS),
        shape = TSC(),
        background_charge = 1,
    )
    init!(st)
    for _ = 1:STEPS
        step!(st)
    end
    snapshot = cuda_electrostatic_host_snapshot(st)
    @test snapshot.step == STEPS && snapshot.time == 1
    return only(snapshot.species)
end

println((; julia = VERSION, cuda = pkgversion(CUDA), gpu = CUDA.name(CUDA.device())))
@testset "One TSC marker per cell on the diagonal wave" begin
    for D = 1:3, T in (Float32, Float64)
        errors = map(MESHES) do m
            reference = plane_solution(D, m, TSC())
            ps = advance(electrons(Val(D), m, T), m)
            e = compare_planes(ps, m, reference)
            println((; D, T, m, reference.span, e...))
            @test e.discrete < (T === Float32 ? 6e-5 : 1e-9)
            e
        end
        for quantity in (:position, :velocity)
            p = orders(getproperty.(errors, quantity))
            println((; D, T, quantity, p))
            @test all(1.7 .< p .< 2.2)
        end
        flush(stdout)
    end
end
