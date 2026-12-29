using HybridPlasmaPIC, Test, Serialization
import CUDA
CUDA.functional() && CUDA.cuFFT.functional() || error("NVIDIA GPU and cuFFT required")
CUDA.allowscalar(false)
@assert !haskey(ENV, "PMI_RANK") && VERSION >= v"1.13"
@show VERSION Base.pkgversion(CUDA) CUDA.name(CUDA.device()) pathof(HybridPlasmaPIC)
const Q = Rational{BigInt}
const h = Float32(65281 * 2.0^-22)
const w = 8.0f0
device(a::Vector{T}) where {T} = CUDA.CuArray{T,1,CUDA.DeviceMemory}(a)

function check(dims::NTuple{D,Int}) where {D}
    ps = ParticleSet{D,Float32}(5; q = 0, m = 1)
    for d = 1:D
        ps.x[d] .= (2.0f0^-70, 4, 4, 0, 0)
        ps.v[d] .= (257, 0, 2.0f0^-64, 257, -257)
    end
    rows = ParticleSet{D,Float32}(
        map(device, ps.x),
        map(device, ps.v),
        device(ps.weight),
        device(ps.id),
        device(ps.tag),
        ps.q,
        ps.m,
    )
    st = init!(cuda_electrostatic_stepper(dims, ntuple(_ -> w, D), rows; dt = h))
    step!(st)
    saved = cuda_electrostatic_host_snapshot(st)
    for d = 1:D
        x, δ = only(saved.species).x[d], only(saved.offsets)[d]
        println((; D, d, x, δ))
        for p = 1:5
            target = mod(Q(ps.x[d][p]) + Q(h) * Q(ps.v[d][p]), Q(w))
            rounded = Float32(BigFloat(target))
            @test x[p] == rounded
            @test δ[p] == Float64(target - Q(rounded))
        end
    end
    # 4 + 2^-22 is a tie rounding down. A one-bit change of the
    # Float64 tail moves the exact coordinate beyond the tie.
    bad = deepcopy(saved)
    only(bad.offsets)[1][2] = nextfloat(2.0^-22)
    mktempdir() do dir
        path = joinpath(dir, "damaged.raw")
        serialize(path, bad)
        @test_throws ArgumentError load_checkpoint!(st, path)
        @test isequal(cuda_electrostatic_host_snapshot(st), saved)
    end
end

@testset "Float32 drifts at a rounding boundary" begin
    for n in ((5,), (5, 3), (5, 3, 3))
        check(n)
    end
end
