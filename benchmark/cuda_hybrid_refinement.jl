# Physical mesh and marker refinements for the periodic CUDA Hall hybrid.
# Fix the physical domain and time. In the deterministic run use one
# half-cell-shifted marker per cell. The CIC gain is cos(k*dx/2), so
# the continuum solution is approached at order two (gate 1.8 to 2.2).
# In the random run draw P uniform positions in each cell. Nodal density
# is a sum of two independent cell means with variance 1/(6P). Test the
# independent density prediction, then fit the field and velocity noise
# exponents over the two endpoints. Use the intermediate levels to check
# monotonicity. Only the first 12 seeds enter the fit. Hold 4 in reserve.
using HybridPlasmaPIC, Test, Random
import CUDA
CUDA.functional() && CUDA.cuFFT.functional() || error("CUDA device and cuFFT required")
CUDA.allowscalar(false)
dev(a::Vector{T}) where {T} = CUDA.CuArray{T,1,CUDA.DeviceMemory}(a)
const A = 1 / 1024
const L = 8.0
const K = 2π / L
const FINAL = 1 / 4
const WHISTLER = (K^2 + sqrt(K^4 + 4K^2)) / 2
rms(x) = sqrt(sum(abs2, x) / length(x))

function run_case(n, count, h, omega, seed)
    dx = L / n
    ps = ParticleSet{1,Float64}(n * count)
    rng = Xoshiro(seed)
    x = ps.x[1]
    for i = 0:(n-1), j = 1:count
        r = iszero(seed) ? (j - 0.5) / count : rand(rng)
        m = i * count + j
        x[m] = dx * (i + r)
        v = A * (K / omega) * cis(K * x[m])
        ps.v[2][m], ps.v[3][m] = real(v), imag(v)
        ps.weight[m] = dx / count
    end
    p = ParticleSet{1,Float64}(
        map(dev, ps.x),
        map(dev, ps.v),
        dev(ps.weight),
        dev(ps.id),
        dev(ps.tag),
        ps.q,
        ps.m,
    )
    mode = cispi.(2 .* collect(0:(n-1)) ./ n)
    field = map(dev, (ones(n), A * real(mode), A * imag(mode)))
    model = HybridModel(IsothermalElectrons(0.0))
    st = init!(cuda_hybrid_stepper((n,), (L,), model, p; dt = h, NB = 2, shape = CIC(), B = field))
    initial = cuda_hybrid_host_snapshot(st)
    for _ = 1:Int(FINAL / h)
        step!(st)
    end
    s = cuda_hybrid_host_snapshot(st)
    @test s.time == FINAL && s.velocity_offset == -h / 2
    @test maximum(abs, s.fields.B[1] .- 1) <= 16eps()
    @test abs(sum(s.fields.n) * dx - L) < 1e-12
    v = only(s.species).v
    ions = complex.(v[2], v[3]) / (A * K / omega)
    u = complex.(s.fields.ui[2], s.fields.ui[3]) / (A * K / omega)
    b = complex.(s.fields.B[2], s.fields.B[3]) / A
    field_error = rms(b - cis(omega * FINAL) * mode)
    velocity_error = rms(ions - cis.(K * x .+ omega * (FINAL - h / 2)))
    density_error = rms(initial.fields.n .- 1)
    return (; b, u, field_error, velocity_error, density_error)
end

@testset "Mesh with a fixed time step" begin
    for omega in (WHISTLER, K^2 - WHISTLER)
        trials = map((8, 16, 32)) do n
            result = run_case(n, 1, 1 / 512, omega, 0)
            println((; n, omega, result.field_error, result.velocity_error, result.density_error))
            @test result.density_error == 0
            result
        end
        for key in (:field_error, :velocity_error)
            e = map(r -> getproperty(r, key), trials)
            orders = log2.((e[1] / e[2], e[2] / e[3]))
            println((; omega, key, orders))
            @test all(p -> 1.8 < p < 2.2, orders)
            @test e[end] < 0.01
        end
        # The observed field excludes a reversed Hall sign, absent Hall
        # term and opposite propagation even after allowing 5 times the
        # error permitted for the finest mesh.
        mode = cispi.(collect(0:31) ./ 16)
        for wrong in (omega - K^2, copysign(K, omega), -omega)
            @test rms(last(trials).b - cis(FINAL * wrong) * mode) > 0.05
        end
    end
end

@testset "Independent stratified samples and held-out seeds" begin
    reference = run_case(16, 512, 1 / 64, WHISTLER, 0)
    counts = (4, 16, 64, 256)
    results = map(counts) do count
        trials = map(1:16) do seed
            r = run_case(16, count, 1 / 64, WHISTLER, 701200 + seed)
            (
                density = r.density_error,
                field = rms(r.b - reference.b),
                velocity = rms(r.u - reference.u),
            )
        end
        for (seed, row) in enumerate(trials)
            println((; count, seed = 701200 + seed, row...))
        end
        trials
    end
    for key in (:density, :field, :velocity), seeds in (1:12, 13:16)
        values = map(results) do trials
            rms([getproperty(trials[i], key) for i in seeds])
        end
        order = log(first(values) / last(values)) / log(last(counts) / first(counts))
        println((; key, seeds, values, order))
        @test all(diff(collect(values)) .< 0)
        if first(seeds) == 1
            @test 0.35 < order < 0.65
        else
            @test 0.25 < order < 0.75
        end
        if key === :density
            ratio = values .* sqrt.(6 .* counts)
            println((; seeds, ratio))
            @test all(v -> 0.65 < v < 1.35, ratio)
        end
    end
end
