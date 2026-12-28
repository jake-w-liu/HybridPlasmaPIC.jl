# Run from the checkout root. This first repeats the original six cases.
include(joinpath(@__DIR__, "charged_cells.jl"))

# Total longitudinal momentum P=3A+4B is deterministic in a cell,
# where A and B are the two mean velocities. With d=A-B,
# 49AB=P^2+Pd-12d^2. Recover Var(d) from the independent product moment.
function sampling(n::NTuple{D}, T) where {D}
    k = 8
    ref = REFS[findfirst(==(k), LEVELS)]
    sigma = map(PLANES) do sign
        P = dot(MASS, BEAM + ACC * (sign * EMAX * SPAN))
        j = sign + 2
        d = ref[1, j]
        sqrt((P^2 + P * d - 49ref[6, j]) / 12 - d^2)
    end
    residuals = zeros(CELLS, length(SEEDS))
    for (j, seed) in enumerate(SEEDS)
        st = build(n, T, k, seed)
        for _ = 1:k
            step!(st)
        end
        a, b, _ = cuda_electrostatic_host_snapshot(st).species
        u, w = Float64.(a.v[D]), Float64.(b.v[D])
        for (i, I) in enumerate(CartesianIndices(n))
            d = (u[3i-2] + u[3i-1] + u[3i]) / 3 - (w[2i-1] + w[2i]) / 2
            q = plane(I[D]) + 2
            residuals[i, j] = (d - ref[1, q]) / sigma[q]
        end
    end
    sizes = (64, 256, 1024)
    rms = map(sizes) do b
        draws = vec(mean(reshape(residuals, b, :); dims = 1))
        sqrt(mean(abs2, draws))
    end
    ratios = rms .* sqrt.(sizes)
    slope = power(sizes, collect(rms))
    println((; kind = :sampling, n, T, k, sigma, sizes, rms, ratios, slope))
    @test all(r -> 0.8 <= r <= 1.2, ratios)
    @test 0.4 <= slope <= 0.6
end
@testset "Analytic drift variance and block size" begin
    sampling((128, 128), Float32)
    sampling((32, 32, 16), Float64)
    # Independently test that the differentiated generator agrees with the
    # discrete law as the step tends to zero.
    a, b = predict(1024), predict(2048)
    residual = maximum(abs, 2b - a - CONTINUOUS)
    println((; kind = :generator_check, residual))
    @test residual < 1e-5
    # Apply the stricter previous isolated-pair criterion to the new runs.
    @test 0.70 <= power(LEVELS, abs.([drift(x - CONTINUOUS) for x in REFS])) <= 1.20
end
