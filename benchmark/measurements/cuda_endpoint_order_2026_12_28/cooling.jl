# Independent angular relaxation with simultaneous drag.
using HybridPlasmaPIC, Test, Statistics
import CUDA
CUDA.functional() && CUDA.cuFFT.functional() || error("NVIDIA and cuFFT required")
CUDA.allowscalar(false)
include(joinpath(pwd(), "benchmark/support/cuda_calls.jl"))
@show VERSION Base.pkgversion(CUDA) CUDA.name(CUDA.device()) pathof(HybridPlasmaPIC)

const ORDERS = (:coulomb_then_bath, :bath_then_coulomb)
const SEEDS = 1103:1106
const GRIDS = ((8192,), (128, 64), (32, 16, 16))
const SPAN = 1 / 4
const DRAG = 1.0
const RATE = 1.0
const LEVELS = (4, 8, 16, 32)
const DECAY = exp(-DRAG * SPAN)
const INTEGRAL = RATE * expm1(3DRAG * SPAN) / (3DRAG)
const LIMIT = (exp(-2INTEGRAL), exp(-6INTEGRAL))

function reference(k, order, samples)
    h = SPAN / k
    dz = 12 / samples
    z = (0.5:(samples-0.5)) .* dz
    w = dz * sqrt(2 / pi) .* exp.(-z .^ 2 ./ 2)
    m = ones(3)
    for j = 1:k
        speed = exp(-DRAG * h * (order === :coulomb_then_bath ? j - 1 : j))
        @assert speed > 1 / 8
        variance = RATE * h / speed^3
        @assert 0 < variance < 1
        y = variance .* z .^ 2
        cosine = (1 .- y) ./ (1 .+ y)
        c2 = cosine .^ 2
        m[1] *= sum(w .* cosine)
        m[2] *= sum(w .* (3 .* c2 .- 1)) / 2
        m[3] *= sum(w .* (35 .* c2 .^ 2 .- 30 .* c2 .+ 3)) / 8
    end
    return m
end

function run_case(n::NTuple{D}, T, order, seed, k, temperature) where {D}
    ps = ParticleSet{D,T}(2prod(n); q = 0, m = 1)
    fill!(ps.weight, one(T))
    for (i, I) in enumerate(CartesianIndices(n))
        for d = 1:D
            ps.x[d][2i-1] = ps.x[d][2i] = T(I[d] - 0.5)
        end
        ps.v[3][2i-1], ps.v[3][2i] = T(0.5), -T(0.5)
    end
    bath = (; frequency = DRAG, temperature, seed = seed + 1000)
    coulomb = (; gcoeff = RATE, u_floor = 1 / 8, seed)
    run = init!(
        cuda_electrostatic_stepper(
            n,
            T.(n),
            device(ps);
            dt = SPAN / k,
            shape = NGP(),
            velocity_bath = bath,
            coulomb,
            source_order = order,
        ),
    )
    for _ = 1:k
        step!(run)
    end
    s = cuda_electrostatic_host_snapshot(run)
    @test s.time == SPAN && s.step == k
    @test all(a -> all(iszero, a), s.fields.E)
    @test s.bath_source.epoch == s.coulomb_source.phase.transfer.epoch
    p = only(s.species)
    if iszero(temperature)
        @test s.coulomb_source.phase.total_pair_events == k * prod(n)
        @test s.coulomb_source.phase.total_triplets == 0
        for d = 1:D
            @test all(floor.(p.x[d]) .== floor.(ps.x[d]))
        end
        @test all(a -> all(a[1:2:end] .== .-a[2:2:end]), p.v)
        velocity = map(a -> 2 .* Float64.(a[1:2:end]) ./ DECAY, p.v)
        @test maximum(abs, reduce(+, map(x -> x .^ 2, velocity)) .- 1) <= 128k * eps(T)
        return velocity[3]
    end
    return vcat(map(x -> Float64.(x), p.v)...)
end

function cool(n, T, order)
    for k in LEVELS
        m = reference(k, order, 16384)
        @test maximum(abs, m - reference(k, order, 8192)) < 1e-12
        var = ((1 + 2m[2]) / 3 - m[1]^2, 1 / 5 + 2m[2] / 7 + 18m[3] / 35 - m[2]^2)
        a = hcat([run_case(n, T, order, s, k, 0) for s in SEEDS]...)
        for (ell, values) in enumerate((a, (3 .* a .^ 2 .- 1) ./ 2))
            sample = vec(mean(values; dims = 1))
            se = sqrt(var[ell] / length(values))
            score = (mean(sample) - m[ell]) / se
            @test abs(score) <= 5
            println((; n, T, order, k, ell, sample, se, score, exact = m[ell], limit = LIMIT[ell]))
        end
        flush(stdout)
    end
end

# For a uniform thermostat on equal masses, the conditional squared
# speed sum is noncentral chi-square. Every elastic pair preserves this
# sum between baths, irrespective of its azimuth or cell membership.
function warm(n, T, order)
    temperature = 1 / 8
    variance = temperature * (1 - DECAY^2)
    particles = 2prod(n)
    expected = DECAY^2 / 4 + 3variance
    se = sqrt((6variance^2 + 4variance * DECAY^2 / 4) / (particles * length(SEEDS)))
    sample = map(SEEDS) do seed
        velocities = run_case(n, T, order, seed, 8, temperature)
        sum(abs2, velocities) / particles
    end
    score = (mean(sample) - expected) / se
    @test abs(score) <= 5
    println((; n, T, order, temperature, sample, expected, se, score))
end

@testset "Drag, heat and angular relaxation on one GPU" begin
    for n in GRIDS, T in (Float32, Float64), order in ORDERS
        @testset "$n $T $order" begin
            cool(n, T, order)
            warm(n, T, order)
        end
        GC.gc()
        CUDA.reclaim()
    end
end
