# A separate spatial study, keeping the one-particle coarse failures in
# ../cuda_cartesian_proper_2026_12_27. Use two strata per active axis.
using HybridPlasmaPIC, Test, LinearAlgebra
import CUDA
CUDA.functional() && CUDA.cuFFT.functional() || error("Physical NVIDIA GPU and cuFFT required")
CUDA.allowscalar(false)
include("../cuda_cartesian_proper_2026_12_27/planes.jl")

dev(a::Vector{T}) where {T} = CUDA.CuArray{T,1,CUDA.DeviceMemory}(a)

# Translations along a diagonal plane are still exact symmetries within
# each stratum. Sum over its m planes and all 2^D strata. Each matrix
# column convolves the three-point stencil in every active direction.
function stratified_tsc(::Val{D}, parallel, m, steps, strata) where {D}
    h = 1 / steps
    U = direction(Float64, D, parallel)
    N = m * length(strata)
    G = [2sum(sinpi(2k * (i - j) / m) / (D * k * pi / 4) for k = 1:m÷2-1) / m for i = 1:m, j = 1:m]
    x = zeros(D, N)
    q = [A * cospi(2 * (j + sum(t)) / m) for t in strata for j = 0:m-1]
    W = zeros(m, N)
    a = zeros(N)
    rho, E = zeros(m), zeros(m)
    weights = zeros(2D + 1)
    function force!()
        fill!(W, 0)
        fill!(rho, 1.0)
        for p = 1:N
            base = mod1(p, m)
            off = strata[fld1(p, m)]
            fill!(weights, 0)
            weights[1] = 1
            for d = 1:D
                t = off[d] + x[d, p] * (m / 8)
                center = floor(Int, t + 0.5)
                base += center - 1
                f = t - center
                parts = ((0.5 - f)^2 / 2, 0.75 - f^2, (0.5 + f)^2 / 2)
                for j = 2d-1:-1:1
                    weights[j+2] += weights[j] * parts[3]
                    weights[j+1] += weights[j] * parts[2]
                    weights[j] *= parts[1]
                end
            end
            for j = 1:2D+1
                i = mod1(base + j - 1, m)
                W[i, p] = weights[j]
                rho[i] -= weights[j] / length(strata)
            end
        end
        mul!(E, G, rho)
        mul!(a, transpose(W), E, -1.0, 0.0)
    end
    force!()
    for _ = 1:steps
        q .+= h / 2 .* a
        for p = 1:N
            v = physical(U, q[p], D)
            for d = 1:D
                x[d, p] += h * v[d]
            end
        end
        force!()
        q .+= h / 2 .* a
    end
    return [x; transpose(q)]
end

function plasma(R, ::Val{D}, parallel, m, target) where {D}
    U = direction(Float64, D, parallel)
    n = ntuple(_ -> m, D)
    L = ntuple(_ -> R(8), D)
    offsets = CartesianIndices(ntuple(_ -> 2, D))
    strata = [ntuple(d -> (I[d] - 0.5) / 2, D) for I in vec(offsets)]
    count = prod(n)
    steps = 128
    ps = ParticleSet{D,R}(count * length(strata); q = -1)
    ps.weight .= R((8 / m)^D / length(strata))
    for (k, t) in enumerate(strata), (i, I) in enumerate(CartesianIndices(n))
        p = (k - 1) * count + i
        a = sum(Tuple(I)) - D
        v = physical(U, A * cospi(2 * (a + sum(t)) / m), D)
        for d = 1:3
            ps.v[d][p] = R(v[d])
            if d <= D
                ps.x[d][p] = R((I[d] - 1 + t[d]) * 8 / m)
            end
        end
    end
    row = ParticleSet{D,R}(
        map(dev, ps.x),
        map(dev, ps.v),
        dev(ps.weight),
        dev(ps.id),
        dev(ps.tag),
        ps.q,
        ps.m,
    )
    st = init!(
        cuda_electrostatic_stepper(
            n,
            L,
            row;
            dt = R(1 / steps),
            shape = TSC(),
            background_charge = 1,
            relativistic_c = 1,
            charge_sum = :signed_bins,
        ),
    )
    for _ = 1:steps
        step!(st)
    end
    s = cuda_electrostatic_host_snapshot(st)
    @test s.step == steps && s.time == 1
    r, u = only(s.species), only(s.proper)
    direct = stratified_tsc(Val(D), parallel, m, steps, strata)
    discrepancy = xerr = verr = uerr = 0.0
    for (k, t) in enumerate(strata), (i, I) in enumerate(CartesianIndices(n))
        p = (k - 1) * count + i
        a = sum(Tuple(I)) - D
        b = (k - 1) * m + mod1(a + 1, m)
        phase = (a + sum(t)) * (size(target, 2) / m)
        j = 1 + mod(Int(phase), size(target, 2))
        v, w = physical(U, target[end, j], D), physical(U, direct[end, b], D)
        for d = 1:3
            if d <= D
                delta = Float64(r.x[d][p]) - ps.x[d][p]
                dx, e = delta - target[d, j], delta - direct[d, b]
                xerr = max(xerr, abs(dx - 8round(dx / 8)))
                discrepancy = max(discrepancy, abs(e - 8round(e / 8)))
            end
            discrepancy = max(
                discrepancy,
                abs(r.v[d][p] - w[d]),
                abs(u[d][p] - U[d] - (d <= D ? direct[end, b] : 0.0)),
            )
            verr = max(verr, abs(r.v[d][p] - v[d]))
            uerr = max(uerr, abs(u[d][p] - U[d] - (d <= D ? target[end, j] : 0.0)))
        end
    end
    @test discrepancy / A < (R === Float32 ? 6e-5 : 1e-9)
    return (;
        position = xerr / A,
        velocity = verr / A,
        proper = uerr / A,
        discrepancy = discrepancy / A,
    )
end

println((; julia = VERSION, cuda = pkgversion(CUDA), device = CUDA.name(CUDA.device())))
@testset "Stratified relativistic sheets" begin
    for parallel in (false, true), D = 1:3
        coarse = trajectory(Float64, D, parallel, false, 256, 128)
        fine = trajectory(Float64, D, parallel, false, 512, 256)[:, 1:2:end]
        difference = maximum(abs, coarse - fine)
        println((; D, parallel, difference))
        @test difference < 1e-12
        for R in (Float32, Float64)
            errors = map((8, 16, 32)) do m
                data = plasma(R, Val(D), parallel, m, fine)
                println((; R, D, parallel, m, per_cell = 2^D, data...))
                data
            end
            for metric in (:position, :velocity, :proper)
                a, b, c = getproperty.(errors, metric)
                order = (log2(a / b), log2(b / c))
                println((; R, D, parallel, metric, order))
                @test all(1.7 .< order .< 2.2)
            end
            flush(stdout)
        end
    end
end
