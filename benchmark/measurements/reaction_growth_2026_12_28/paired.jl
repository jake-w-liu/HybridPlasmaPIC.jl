using HybridPlasmaPIC, FFTW, Test, LinearAlgebra
FFTW.set_num_threads(1)
@assert VERSION == v"1.13.5" && startswith(pathof(HybridPlasmaPIC), pwd())
@show VERSION pathof(HybridPlasmaPIC) Threads.nthreads() BLAS.get_num_threads() FFTW.get_num_threads()
function paired(n, count, rate, seed = 748; n_sub = 1, id_namespace = :shared)
    rows = [ParticleSet{1,Float64}(0; q, m) for (q, m) in ((-1, 1), (1, 4))]
    return PairedEMPICStepper(
        FourierGrid((n,), (1.0,)),
        rows;
        pair_capacity = count,
        pair_weight = 1 / count,
        pair_rate = rate,
        c = 1,
        seed,
        n_sub,
        id_namespace,
        shape = CIC(),
    )
end
avg(x) = sum(x) / length(x)
rms(x) = sqrt(sum(abs2, x) / length(x))
sd(x) = sqrt(sum(abs2, x .- avg(x)) / (length(x) - 1))
function fit(h, err)
    x = log.(h)
    y = log.(err)
    x = x .- avg(x)
    return sum(x .* y) / sum(abs2, x)
end
function jack(h, samples)
    slope(X) = fit(h, map(rms, eachcol(X)))
    K = size(samples, 1)
    slopes = [slope(samples[setdiff(1:K, j), :]) for j = 1:K]
    return slope(samples), sd(slopes) * (K - 1) / sqrt(K)
end
function test_time()
    ω2 = 5 / 4
    ω = sqrt(ω2)
    for rate in (2, 3), sub in (1, 2)
        steps = rate == 2 ? [2^j for j = 3:7] : [4^j for j = 1:4]
        h = 1 ./ steps
        exact = cos(ω * (1 - 1 / rate))
        eerr = Float64[]
        for (dt, N) in zip(h, steps)
            model =
                paired(1, 1, rate; n_sub = sub, id_namespace = sub == 1 ? :shared : :per_species)
            model.inner.E[2][1] = 1
            init!(model)
            for k = 1:N
                step!(model, dt)
                @test model.born == (k * rate >= N ? 1 : 0)
                @test all(iszero, model.inner.rho_np1)
                @test iszero(model.inner.J[1][1])
            end
            @test first(model.species[1].id) == 1
            @test first(model.species[2].id) == (sub == 1 ? 2 : 1)
            field = only(model.inner.E[2])
            J = only(model.inner.J[2])
            expected_J = ω * sin(ω * (1 - 1 / rate - dt / (2sub)))
            push!(eerr, abs(field - exact))
            println("time ", (; rate, sub, dt, field, exact, error = last(eerr), J, expected_J))
            if rate == 2 && N == 128
                @test abs(J - expected_J) < 2e-5
            end
        end
        exponent = fit(h, eerr)
        last3 = fit(h[end-2:end], eerr[end-2:end])
        println("orders ", (; rate, sub, exponent, last3))
        if rate == 2
            @test 1.85 <= exponent <= 2.15
            @test last(eerr) < 1e-5
        else
            @test 0.85 <= exponent <= 1.15
            @test 0.85 <= last3 <= 1.15
            @test last(eerr) < 0.005
        end
    end
    for (sign, bias) in ((-1, 1), (0, 1), (1, 0))
        dt = 1 / 128
        field = 1.0
        J = -bias * ω2 * dt / 2
        for _ = 1:64
            J += sign * ω2 * dt * field
            field -= dt * J
        end
        err = abs(field - cos(ω / 2))
        println("falsifier ", (; sign, bias, err))
        @test err > 1e-5
    end
end
function test_mesh()
    levels = [8, 16, 32, 64]
    dt = 1 / 32
    A = 1 - (2pi * dt)^2 / 2
    samples = zeros(32, length(levels))
    for (k, n) in enumerate(levels)
        model = paired(n, 1024, 32768)
        model.inner.E[2] .= cospi.(2 .* (0:n-1) ./ n)
        init!(model)
        step!(model, dt)
        x = model.species[1].x[1]
        field = 2 .* model.species[1].v[2] ./ dt
        lower = floor.(Int, n .* x)
        r = n .* x .- lower
        ref = A .* ((1 .- r) .* cospi.(2 .* lower ./ n) .+ r .* cospi.(2 .* (lower .+ 1) ./ n))
        err = field .- A .* cospi.(2 .* x)
        println("mesh ", (; n, err = rms(err), interpolation = maximum(abs, field .- ref)))
        @test maximum(abs, field .- ref) < 1e-12
        @test all(iszero, model.inner.rho_np1)
        samples[:, k] .= map(rms, eachcol(reshape(err, 32, 32)))
    end
    exponent, se = jack(1 ./ levels, samples)
    println("mesh order ", (; exponent, se))
    @test 1.85 <= exponent <= 2.15
    @test rms(samples[:, end]) < 0.0015
end
function test_noise()
    levels = [16, 64, 256]
    samples = zeros(64, 3)
    for (k, count) in enumerate(levels)
        for seed = 1001:1064
            model = paired(8, count, 32count, seed)
            init!(model)
            step!(model, 1 / 32)
            @test all(iszero, model.inner.rho_np1)
            samples[seed-1000, k] = avg(cospi.(2 .* model.species[1].x[1]))
        end
        expected = inv(sqrt(2count))
        data = samples[:, k]
        println(
            "noise ",
            (; count, σ = rms(data), expected, bias = avg(data), z = avg(data) * 8 / expected),
        )
        @test abs(rms(data) / expected - 1) < 0.40
        @test abs(avg(data) * 8 / expected) < 4.5
    end
    exponent, se = jack(1 ./ levels, samples)
    println("noise order ", (; exponent, se))
    @test 0.3 <= exponent <= 0.7
end
@testset "paired EMPIC independent study" begin
    @testset "time and held out J" test_time()
    @testset "mesh and interpolation" test_mesh()
    @testset "particle statistics" test_noise()
end
