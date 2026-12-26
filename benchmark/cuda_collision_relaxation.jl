# Run with Julia 1.13+ in a CUDA-enabled checkout, outside MPI.
using HybridPlasmaPIC, Test
import CUDA
CUDA.functional() && CUDA.cuFFT.functional() || error("A physical GPU with cuFFT is required")
CUDA.allowscalar(false)
include(joinpath(@__DIR__, "..", "test", "device", "support", "cuda_collision_statistics.jl"))

# For a fixed relative speed and uniform azimuth, the Legendre addition
# theorem gives E[P_l(z_next) | z] = P_l(z) E[P_l(cos theta)].
# The initial relative vector points along +z. Its moments after k steps
# are the kth powers of the one-step integrals. Use the second and fourth
# to predict both sampling variances independently of the Monte Carlo run.
function expected_moments(steps, intervals = 16384)
    h = 12 / intervals
    values = map((1, 2, 4)) do order
        integral = sum(1:intervals) do i
            r = h * (i - 0.5)
            t = r^2 / (2steps)
            c = (1 - t) / (1 + t)
            p = order == 1 ? c : order == 2 ? (3c^2 - 1) / 2 : (35c^4 - 30c^2 + 3) / 8
            exp(-r^2 / 2) * p
        end
        (sqrt(2 / π) * h * integral)^steps
    end
    a, b, d = values
    return (a, b), ((1 + 2b) / 3 - a^2, (7 + 10b + 18d) / 35 - b^2)
end

function relaxation_trial(n, steps, seed)
    # Two equal markers per cell, q=-1/8, m=1, dx=2, u=1. The continuum
    # rate is 1/2. At speed 1/2, neither partner can travel the one unit
    # to a cell edge by t=1. Symmetric CIC deposits leave a uniform charge.
    centers = 2 .* (1:n) .- 1
    rows = [collision_rows(repeat(centers; inner = 2), repeat([0.5, -0.5], n), 1, 1)]
    coulomb = (; coulomb_log = 2π, epsilon0 = 1.0, weight_to_number = 4096.0, u_floor = 1 / 8, seed)
    stepper = init!(
        cuda_electrostatic_stepper((n,), (2.0n,), rows; dt = 1 / steps, shape = CIC(), coulomb),
    )
    for _ = 1:steps
        step!(stepper)
    end
    state = cuda_electrostatic_host_snapshot(stepper)
    ps = only(state.species)
    @test state.step == steps
    @test state.coulomb_source.phase.pair_events == n
    @test maximum(abs, ps.x[1] .- repeat(centers; inner = 2)) <= 0.5 + 8n * eps()
    field = maximum(abs, state.fields.Ex)
    pair(v) = v[1:2:end] .- v[2:2:end]
    impulse(v) = maximum(abs, v[1:2:end] .+ v[2:2:end])
    dx, dy, z = map(pair, ps.v)
    norm_error = maximum(abs, dx .^ 2 .+ dy .^ 2 .+ z .^ 2 .- 1)
    momentum = maximum(impulse, ps.v)
    @test field <= 1e-10
    @test momentum <= 1e-10
    @test norm_error <= 1e-10
    return ((sum(z) / n, (3sum(abs2, z) / n - 1) / 2), field, norm_error, momentum)
end

function relaxation(n, seeds, widths)
    println((;
        julia = VERSION,
        cuda = Base.pkgversion(CUDA),
        gpu = CUDA.name(CUDA.device()),
        n,
        seeds,
    ))
    predicted, observed = NTuple{2,Float64}[], NTuple{2,Float64}[]
    for steps in widths
        reference, variance = expected_moments(steps)
        doubled, doubled_variance = expected_moments(steps, 32768)
        @test maximum(abs, reference .- doubled) < 1e-10
        @test maximum(abs, variance .- doubled_variance) < 1e-10
        trials = map(seeds) do seed
            sample, field, norm_error, momentum = relaxation_trial(n, steps, seed)
            residual = (sample .- reference) ./ sqrt.(variance ./ n)
            @test maximum(abs, residual) <= 5
            println((; steps, seed, sample, residual, field, norm_error, momentum))
            return sample
        end
        mean = reduce((a, b) -> a .+ b, trials) ./ length(seeds)
        se = sqrt.(variance ./ (n * length(seeds)))
        @test maximum(abs, (mean .- reference) ./ se) <= 5
        push!(predicted, reference)
        push!(observed, mean)
        println((; steps, reference, mean, se))
        flush(stdout)
    end
    # As dt -> 0 these factors approach exp(-l(l+1)/2). Report fits of
    # both the independently integrated and noisy endpoints on the same grid.
    abscissa = log.(collect(widths))
    centered = abscissa .- sum(abscissa) / length(widths)
    for (mode, limit) in enumerate((exp(-1), exp(-3)))
        slope(data) =
            -sum(centered .* log.(abs.(getindex.(data, mode) .- limit))) / sum(abs2, centered)
        theory = slope(predicted)
        measured = slope(observed)
        println((; mode, limit, theory, measured))
        @test 0.8 < theory < 1.2
        @test 0.75 < measured < 1.25
    end
end

@testset "Physical CUDA Coulomb relaxation over a fixed interval" begin
    relaxation(32768, (COLLISION_SEED+20):(COLLISION_SEED+23), (4, 8, 16, 32, 64))
end
