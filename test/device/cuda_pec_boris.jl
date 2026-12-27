using HybridPlasmaPIC, Test
import CUDA

CUDA.functional() || error("The PEC Boris suite requires an NVIDIA GPU")
CUDA.allowscalar(false)

function cavity(
    x,
    vx,
    vy;
    q = 1.0,
    m = 0x1p-530,
    weight = 0.0,
    dt = 0.25,
    n = 8,
    L = 8.0,
    kwargs...,
)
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
    return cuda_yee_pec_em_stepper((n,), (L,), ps; dt, kwargs...)
end

@testset "A rounded coordinate preserves the side of a PEC cell plane" begin
    # The third plane lies halfway between two floats. Both divide to 3.
    lo, hi = prevfloat(0.9), 0.9
    Q = Rational{BigInt}
    @test Q(lo) < 3Q(0.3) < Q(hi)
    @test lo / 0.3 == hi / 0.3 == 3.0
    h = 0.125
    solve = (atol = 1e-13, rtol = 1e-13, max_iterations = 64)
    snapshot = cuda_yee_em_host_snapshot
    for implicit in (nothing, solve), relativistic in (false, true)
        for (x, dx) in ((lo, 0.3), (hi, 0.3), (0.75, 0.25))
            # The electron's own charge gives Ex = 1 on the left and 0 on
            # the right. An exactly representable plane belongs to the right.
            st = cavity(
                x,
                0,
                0;
                n = 4,
                L = 4dx,
                q = -1.0,
                m = 1.0,
                weight = 1.0,
                dt = h,
                left_electric = 1.0,
                implicit,
                relativistic,
            )
            @test snapshot(st).fields.E[1] == [1, 1, 1, 0]
            b = snapshot(step!(st))
            y, vx = only(b.species[1].x[1]), only(b.species[1].v[1])
            if Q(x) < 3Q(dx)
                @test y < x
                if implicit === nothing
                    drift = -h / 2
                    relativistic && (drift /= hypot(1, drift))
                    @test y ≈ x + h * drift atol = eps()
                else
                    # The entire orbit is on the left. Ampere's law reduces
                    # Ex by the distance travelled in cell units.
                    gamma = relativistic ? inv(sqrt(1 - vx^2)) : 1.0
                    @test gamma * vx ≈ -h * (1 - (x - y) / (2dx)) atol = 2e-13
                    @test y ≈ x + h * gamma * vx / (1 + gamma) atol = 2eps()
                end
            else
                @test y == x
                @test iszero(vx)
            end
        end
    end

    # A one-ulp displacement crosses the plane in exactly half a step.
    # The two pieces share one nodal weight, so count the duration only once.
    vx = (hi - lo) / h
    opts = (n = 4, L = 1.2, dt = h, m = 1.0, weight = 1.0)
    for (x, y, u, left_electric) in ((lo, hi, vx, 0.0), (hi, lo, -vx, -1.0))
        a = snapshot(step!(cavity(x, u, 0.5; opts..., left_electric)))
        @test only(a.species[1].x[1]) == y
        @test a.last_impulse[2] == [0, 0, 0, 0.5 * h / 0.3, 0]
        # The initial midpoint trial is within tolerance. Only the right
        # half of the path sees the nonzero field, equal to q.
        q = 0x1p-24
        b = snapshot(step!(cavity(x, u, 0; opts..., q, implicit = solve)))
        @test only(b.species[1].x[1]) == y
        @test b.ledger.nonlinear.iterations == 1
        @test b.ledger.nonlinear.velocity_residual == h * q^2 / 2
    end

    # Rounding the endpoint can take a drift just short of one cell
    # across two planes. The first extra piece is longer than the last.
    dx, h = 0.1, 0.0625
    x, y = 1.0, 1.1
    @test x / dx == 10 && y / dx == 11
    @test 10Q(dx) - Q(x) > Q(y) - 11Q(dx) > 0
    st = cavity(x, prevfloat(dx) / h, 0.5; n = 16, L = 1.6, dt = h, m = 1.0, weight = 1.0)
    d = snapshot(step!(st))
    @test only(d.species[1].x[1]) == y
    @test d.last_impulse[2][11] > d.last_impulse[2][12]
    @test sum(d.last_impulse[2]) ≈ 0.5 * h / dx rtol = 2eps()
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
