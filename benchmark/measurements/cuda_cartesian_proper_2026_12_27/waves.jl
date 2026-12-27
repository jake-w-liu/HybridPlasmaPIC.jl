using HybridPlasmaPIC, Test
import CUDA
CUDA.functional() && CUDA.cuFFT.functional() || error("A physical NVIDIA GPU is required")
CUDA.allowscalar(false)
include("planes.jl")
dev(a::Vector{T}) where {T} = CUDA.CuArray{T,1,CUDA.DeviceMemory}(a)
function plasma(R, ::Val{D}, parallel, m, steps, discrete, target) where {D}
    U = direction(Float64, D, parallel)
    n = ntuple(_ -> m, D)
    L = ntuple(_ -> R(8), D)
    ps = ParticleSet{D,R}(prod(n); q = -1)
    ps.weight .= R((8 / m)^D)
    for (p, I) in enumerate(CartesianIndices(n))
        j = sum(Tuple(I)) - D
        v = physical(U, A * cospi(2 * (j + D / 2) / m), D)
        for d = 1:3
            ps.v[d][p] = R(v[d])
            if d <= D
                ps.x[d][p] = R((I[d] - 0.5) * 8 / m)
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
            shape = discrete ? CIC() : TSC(),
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
    r = only(s.species)
    u = only(s.proper)
    direct = discrete ? nothing : discrete_tsc(D, parallel, m, steps)
    discrepancy = 0.0
    xerr = verr = uerr = 0.0
    for (p, I) in enumerate(CartesianIndices(n))
        a = sum(Tuple(I)) - D
        j =
            discrete ? mod1(a + 1, m) :
            1 + mod((2a + D) * (size(target, 2) ÷ (2m)), size(target, 2))
        v = physical(U, target[end, j], D)
        if direct !== nothing
            b = mod1(a + 1, m)
            w = physical(U, direct[end, b], D)
            for d = 1:3
                if d <= D
                    e = (Float64(r.x[d][p]) - ps.x[d][p]) - direct[d, b]
                    discrepancy = max(discrepancy, abs(e - 8round(e / 8)))
                end
                discrepancy = max(
                    discrepancy,
                    abs(r.v[d][p] - w[d]),
                    abs(u[d][p] - U[d] - (d <= D ? direct[end, b] : 0.0)),
                )
            end
        end
        for d = 1:3
            if d <= D
                dx = (Float64(r.x[d][p]) - ps.x[d][p]) - target[d, j]
                xerr = max(xerr, abs(dx - 8round(dx / 8)))
            end
            verr = max(verr, abs(r.v[d][p] - v[d]))
            uerr = max(uerr, abs(u[d][p] - U[d] - (d <= D ? target[end, j] : 0.0)))
        end
    end
    if direct !== nothing
        @test discrepancy / A < (R === Float32 ? 6e-5 : 1e-9)
    end
    return (
        position = xerr / A,
        velocity = verr / A,
        proper = uerr / A,
        discrepancy = discrepancy / A,
    )
end

println((; julia = VERSION, cuda = pkgversion(CUDA), device = CUDA.name(CUDA.device())))
@testset "Finite amplitude cold sheets" begin
    @assert isempty(ARGS) || ARGS == ["--fine"]
    refined = !isempty(ARGS)
    for discrete in (true, false), parallel in (false, true), D = 1:3
        refined && discrete && continue
        M = refined ? 128 : 64
        coarse, fine = if discrete
            setprecision(BigFloat, 256) do
                map(k -> trajectory(BigFloat, D, parallel, true, k, 8), (256, 512))
            end
        else
            (
                trajectory(Float64, D, parallel, false, 256, M),
                trajectory(Float64, D, parallel, false, 512, 2M)[:, 1:2:end],
            )
        end
        difference = maximum(abs, coarse - fine)
        println((; D, parallel, discrete, difference))
        @test difference < 1e-12
        for R in (Float32, Float64)
            errors = map((1, 2, 4)) do k
                m, steps = discrete ? (8, 4k) : (M ÷ 8 * k, 128)
                data = plasma(R, Val(D), parallel, m, steps, discrete, fine)
                println((; R, D, parallel, discrete, m, steps, data...))
                data
            end
            for metric in (:position, :velocity, :proper)
                a, b, c = getproperty.(errors, metric)
                order = (log2(a / b), log2(b / c))
                println((; R, D, parallel, discrete, metric, order))
                @test all(1.7 .< order .< 2.2)
            end
            flush(stdout)
        end
    end
end
