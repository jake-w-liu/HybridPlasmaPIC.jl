# Run at repository root outside MPI in a project with HybridPlasmaPIC and CUDA.
using HybridPlasmaPIC, Test, Statistics
import CUDA
CUDA.functional() && CUDA.cuFFT.functional() || error("NVIDIA and cuFFT required")
CUDA.allowscalar(false)
include(joinpath(pwd(), "benchmark/support/cuda_calls.jl"))

const STEPS = (4, 8, 16, 32)
const SEEDS = 857:864
const CELLS = 65536
const TARGET = (exp(-1.0), exp(-3.0))
legendre(x) = (x, (3x^2 - 1) / 2, (35x^4 - 30x^2 + 3) / 8)

function moments(k, n)
    h = 12.0 / n
    z = (0.5:(n-0.5)) .* h
    t = z .^ 2 ./ (2k)
    values = legendre.((1 .- t) ./ (1 .+ t))
    weights = h * sqrt(2 / pi) .* exp.(-z .^ 2 ./ 2)
    return ntuple(d -> sum(weights .* getindex.(values, d))^k, 3)
end

function trial(n::NTuple{D}, T, shape, k, seed) where {D}
    p = ParticleSet{D,T}(2prod(n); q = 0, m = 1)
    for (i, I) in enumerate(CartesianIndices(n))
        for d = 1:D
            p.x[d][2i-1] = p.x[d][2i] = T(I[d] - 0.5)
        end
        p.v[3][2i-1], p.v[3][2i] = T(0.5), -T(0.5)
    end
    fill!(p.weight, 1)
    coulomb = (; gcoeff = 2.0, u_floor = 1 / 8, seed)
    run = init!(cuda_electrostatic_stepper(n, map(T, n), device(p); dt = 1 / (4k), shape, coulomb))
    for _ = 1:k
        step!(run)
    end
    result = cuda_electrostatic_host_snapshot(run)
    s = only(result.species)
    @test result.time == 0.25
    @test result.coulomb_source.phase.total_pair_events == k * prod(n)
    @test result.coulomb_source.phase.total_triplets == 0
    for d = 1:D
        @test all(floor.(s.x[d]) .== floor.(p.x[d]))
    end
    for a in s.v
        @test all(a[1:2:end] .== .-a[2:2:end])
    end
    velocity = map(a -> 2 .* Float64.(a[1:2:end]), s.v)
    @test maximum(abs, reduce(+, map(x -> x .^ 2, velocity)) .- 1) <= 128k * eps(T)
    return velocity[3]
end

function power(levels, errors)
    x = log.(collect(levels))
    return -sum((x .- mean(x)) .* log.(errors)) / sum(abs2, x .- mean(x))
end

function study(n, T, shape)
    @test prod(n) == CELLS
    errors = zeros(length(SEEDS), length(STEPS), 2)
    for (j, k) in enumerate(STEPS)
        m = moments(k, 16384)
        @test maximum(abs, m .- moments(k, 8192)) < 1e-12
        variance = ((1 + 2m[2]) / 3 - m[1]^2, 1 / 5 + 2m[2] / 7 + 18m[3] / 35 - m[2]^2)
        values = hcat([trial(n, T, shape, k, s) for s in SEEDS]...)
        for (ell, observable) in enumerate((values, (3 .* values .^ 2 .- 1) ./ 2))
            sample = vec(mean(observable; dims = 1))
            se = sqrt(variance[ell] / length(observable))
            residual = (mean(sample) - m[ell]) / se
            @test abs(residual) <= 5
            errors[:, j, ell] .= sample .- TARGET[ell]
            println((; n, T, k, ell, sample, reference = m[ell], se, residual))
            if k == 8
                blocks = (64, 256, 1024)
                rms = map(blocks) do size
                    draws = vec(mean(reshape(observable, size, :); dims = 1))
                    value = sqrt(mean(abs2, draws .- m[ell]))
                    @test abs(value / sqrt(variance[ell] / size) - 1) <= 0.20
                    value
                end
                slope = power(blocks, rms)
                @test 0.40 <= slope <= 0.60
                println((; n, T, ell, blocks, rms, slope))
            end
        end
        flush(stdout)
    end
    for ell = 1:2
        ids = collect(eachindex(SEEDS))
        fit(rows) = power(STEPS, abs.(vec(mean(errors[rows, :, ell]; dims = 1))))
        exponent = fit(ids)
        jack = [fit(setdiff(ids, [i])) for i in ids]
        uncertainty = std(jack; corrected = false) * sqrt(length(jack) - 1)
        println((; n, T, ell, exponent, uncertainty))
        @test 0.70 <= exponent <= 1.20
    end
end
println((; VERSION, cuda = pkgversion(CUDA), gpu = CUDA.name(CUDA.device())))
@testset "Scattering in isolated cells" begin
    study((256, 256), Float32, CIC())
    study((64, 32, 32), Float64, PCS())
end
