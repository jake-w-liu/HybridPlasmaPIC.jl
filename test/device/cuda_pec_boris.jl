using HybridPlasmaPIC, Test
import CUDA

CUDA.functional() || error("The PEC Boris suite requires an NVIDIA GPU")
CUDA.allowscalar(false)

function cavity(x, vx, vy; q = 1.0, m = 0x1p-530, weight = 0.0, dt = 0.25, kwargs...)
    p = ParticleSet{1,Float64}(1; q, m)
    p.x[1][1], p.v[1][1], p.v[2][1], p.weight[1] = x, vx, vy, weight
    dev(a::Vector{T}) where {T} = CUDA.CuArray{T,1,CUDA.DeviceMemory}(a)
    ps = ParticleSet{1,Float64}(
        map(dev, p.x),
        map(dev, p.v),
        dev(p.weight),
        dev(p.id),
        dev(p.tag),
        p.q,
        p.m,
    )
    return cuda_yee_pec_em_stepper((8,), (8.0,), ps; dt, kwargs...)
end

@testset "PEC Boris checks both half rotations before publishing the flight" begin
    # With Bz = 1 the first kick gives vx = (1-t²)/(1+t²), t = q*dt/(4m).
    # At t = 2^526 the correctly rounded vx is -1, but t² overflows.
    B = (zeros(8), ones(8))
    opening = cavity(0.125, 1, 0; B, weight = 0x1p-470)
    # Odd Ey around x = 2 keeps the gathered electric field zero there.
    # Faraday creates a nonzero Bz for the closing rotation only.
    ey = zeros(9)
    ey[2], ey[4] = -1, 1
    closing = cavity(2, 0, 1; E = (ey, zeros(9)))
    # q*dt/(4m) rounds to zero despite the nonzero electric impulse.
    cold = cavity(0.125, 0, 0; q = floatmin(Float64), m = 1, dt = 0x1p-56, left_electric = 0x1p500)
    for (st, failure) in ((opening, "category 3"), (closing, "category 4"), (cold, "category 3"))
        seed = cuda_yee_em_host_snapshot(st)
        for _ = 1:2
            @test_throws failure step!(st)
            @test isequal(cuda_yee_em_host_snapshot(st), seed)
        end
    end

    # At t = 2^506 the rotation is representable. The reflected tracer
    # returns to its starting point before the closing kick.
    tracer = cavity(0.125, 1, 0; B, m = 0x1p-510)
    a = cuda_yee_em_host_snapshot(step!(tracer))
    @test a.ledger.contacts == (1, 0)
    @test only(a.species[1].x[1]) == 0.125
    @test only(a.species[1].v[1]) == -1
end
