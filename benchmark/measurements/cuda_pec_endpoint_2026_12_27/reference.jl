using HybridPlasmaPIC, Test, LinearAlgebra, Random
import CUDA, MPI
CUDA.allowscalar(false)
@assert CUDA.functional() &&
        !MPI.Initialized() &&
        Threads.nthreads() == 1 &&
        BLAS.get_num_threads() == 1
println((VERSION, Base.pkgversion(CUDA), CUDA.name(CUDA.device())))
function testcase(seed, charge, rel)
    n = 8
    L = 6.0
    h = 3 / 32
    c = 2.0
    dx = BigFloat(L) / n
    rng = Xoshiro(seed)
    p = ParticleSet{1,Float64}(4; q = charge, m = 2.0)
    p.x[1] .= [0.01, 5.99, 1.49, 4.51]
    p.v[1] .= [-0.5, 0.5, 0.55, -0.55]
    p.v[2] .= 0.1randn(rng, 4)
    p.v[3] .= 0.1randn(rng, 4)
    p.weight .= (1 .+ rand(rng, 4)) / 8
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
    E = ntuple(_ -> [0.0; 0.1randn(rng, n - 1); 0.0], 2)
    B = ntuple(_ -> 0.1randn(rng, n), 2)
    st = cuda_yee_pec_em_stepper(
        (n,),
        (L,),
        ps;
        dt = 0.125,
        c,
        E,
        B,
        variable_dt = true,
        implicit = (atol = 1e-13, rtol = 1e-13, max_iterations = 64),
        relativistic = rel,
        left_electric = -0.1,
    )
    b = cuda_yee_em_host_snapshot(step!(st, h))
    a = b.previous_fields
    o = only(b.previous_motion)
    s = only(b.species)
    @test b.ledger.contacts == (1, 1)
    @test b.time == h
    avg(x, y) = (BigFloat.(x) + BigFloat.(y)) / 2
    e = map(avg, a.E, b.fields.E)
    m = map(avg, a.B, b.fields.B)
    I = (zeros(BigFloat, n), zeros(BigFloat, n + 1), zeros(BigFloat, n + 1))
    gamma(v) = rel ? inv(sqrt(1 - dot(v, v) / c^2)) : one(BigFloat)
    maxdef = zero(BigFloat)
    maxwall = zero(BigFloat)
    for i = 1:4
        x = BigFloat(o.x[i])
        v = BigFloat[d[i] for d in o.v]
        z = BigFloat[d[i] for d in s.v]
        hit = i <= 2
        hit && (z[1] = -z[1])
        g, k = gamma(v), gamma(z)
        u = (g * v + k * z) / (g + k)
        t = hit ? ((i == 1 ? 0 : L) - x) / u[1] : BigFloat(h)
        @test 0 < t <= h
        top = x + u[1] * t
        @test abs((top - (h - t) * u[1]) - s.x[1][i]) < 8eps(L)
        imp = zeros(BigFloat, 3)
        for (l, r, sign) in ((zero(t), t, 1), (t, BigFloat(h), -1))
            r > l || continue
            times = [t + (j * dx - top) / (sign * u[1]) for j = 1:n-1]
            ts = sort([l; filter(a -> l < a < r, times); r])
            for (start, stop) in zip(ts, ts[2:end])
                δ = stop - start
                xp = top + (sign * u[1]) * ((start + stop) / 2 - t)
                j = 1 + floor(Int, xp / dx)
                f = xp / dx - (j - 1)
                vel = [sign * u[1], u[2], u[3]]
                electric = [e[1][j]; [(1 - f) * e[d][j] + f * e[d][j+1] for d = 2:3]]
                magnetic = [0; m[1][j]; m[2][j]]
                force = electric + cross(vel, magnetic)
                force[1] *= sign
                imp .+= charge * δ * force
                scale = charge * p.weight[i] * δ / dx
                I[1][j] += scale * vel[1]
                for d = 2:3
                    I[d][j] += scale * (1 - f) * vel[d]
                    I[d][j+1] += scale * f * vel[d]
                end
            end
            if sign == 1 && hit
                incident = 2g * v[1] + imp[1]
                @test (i == 1 ? -1 : 1) * incident > 0
                maxwall = max(maxwall, abs(2p.weight[i] * incident - b.ledger.wall_impulse[i]))
            end
        end
        maxdef = max(maxdef, maximum(abs, k * z - g * v - imp / 2))
    end
    maxcurrent = maximum(maximum(abs, I[j] - b.last_impulse[j]) for j = 1:3)
    mx = maximum(abs, BigFloat.(b.fields.E[1]) - a.E[1] + I[1])
    for d = 1:2
        sign = d == 1 ? 1 : -1
        db = BigFloat.(b.fields.B[d]) - a.B[d]
        de = BigFloat.(b.fields.E[d+1]) - a.E[d+1] + I[d+1]
        mx = max(
            mx,
            maximum(abs, db - sign * h / dx * diff(e[4-d])),
            maximum(abs, de[2:end-1] + sign * h * c^2 / dx * diff(m[3-d])),
        )
    end
    @test maxwall < 5e-15
    @test maxcurrent < 5e-15
    @test maxdef < 2e-13
    @test mx < 2e-13
    work = dx * sum(dot(e[j], I[j]) for j = 1:3)
    @test abs(work - b.ledger.current_work) < 5e-15
    @test max(abs(b.ledger.field_work_defect), abs(b.ledger.particle_work_defect)) < 1e-12
    @test max(b.ledger.continuity_residual, b.ledger.gauss_residual) < 1e-14
    return Float64.([maxwall, maxcurrent, maxdef, mx])
end
@testset "Mixed incident and two-cell orbits with high-precision endpoint checks" begin
    result = [testcase(i, q, rel) for i = 31:38, q in (-1.0, 1.0), rel in (false, true)]
    println((
        max_wall_current_force_maxwell = reduce((x, y) -> max.(x, y), result),
        cases = length(result),
    ))
end
