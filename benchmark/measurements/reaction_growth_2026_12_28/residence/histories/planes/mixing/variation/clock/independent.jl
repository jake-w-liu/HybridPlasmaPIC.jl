using HybridPlasmaPIC, Test, Random, FFTW, LinearAlgebra
FFTW.set_num_threads(1)
BLAS.set_num_threads(1)
const H = HybridPlasmaPIC
const Q = Rational{BigInt}
const rng = Xoshiro(74415)
const uncertain_count = Ref(0)
const calls = Ref(0)
@show VERSION Threads.nthreads() BLAS.get_num_threads() pathof(H)
@assert realpath(pwd()) == realpath(pkgdir(H))
function reference_round(x::Q)
    iszero(x) && return x
    setprecision(BigFloat, 128) do
        n, d = numerator(x), denominator(x)
        e = ndigits(abs(n); base = 2) - ndigits(d; base = 2)
        factor = e >= 0 ? Q(big(1) << e) : Q(1, big(1) << -e)
        factor > abs(x) && (factor /= 2)
        quantum = factor / (big(1) << 127)
        return trunc(BigInt, x / quantum) * quantum
    end
end
function independent(x, displacement)
    D = ndims(x)
    for d = 1:D
        k = floor(BigInt, displacement[d])
        f = displacement[d] - k
        shift(j) = ntuple(i -> i == d ? Int(mod(j, size(x, d))) : 0, D)
        x = (1 - f) .* circshift(x, shift(k)) .+ f .* circshift(x, shift(k + 1))
    end
    return x
end
function checkdrift(::Type{T}, shape::NTuple{D,Int}, v::NTuple{3,T}) where {T,D}
    g = FourierGrid(shape, ntuple(d -> T(1.2 + d / 7), D))
    init =
        [rand(rng, Bool) ? Q(ldexp(rand(rng, T), rand(rng, -24:24))) : Q(0) for i = 1:prod(shape)]
    init[1] += Q(1)
    row(m) = H._ionizing_es_cell_maxwell_state(
        T,
        (mass = m, energy = m * sum(abs2, map(Q, v)) / 2, momentum = map(a -> m * Q(a), v)),
    )
    stocks = copy(init)
    bath = row.(init)
    exact = reshape(copy(init), shape)
    t = zero(T)
    elapsed = Q(0)
    for k = 1:8
        dt = T((rand(rng) + 0.1) / 3)
        u = ntuple(d -> Q(v[d]) * Q(dt) * shape[d] / Q(g.L[d]), D)
        @test u == H._ionizing_es_cell_displacement(g, v, dt)
        stocks = H._ionizing_es_translate_cells(stocks, shape, u)
        bath = H._ionizing_es_translate_cell_maxwell(g, bath, dt)
        exact = independent(exact, u)
        elapsed += Q(dt)
        t += dt
        for moments in (false, true)
            uncertainty = moments ? (k + 1) * (Q(t) - Q(prevfloat(t))) : Q(0)
            est = moments ? Q(t) : elapsed
            shift = H._ionizing_es_cold_shift(g, v, est, uncertainty)
            shift === nothing && (uncertain_count[] += 1)
            s = moments ? map(b -> b.moments.mass, bath) : stocks
            before = deepcopy(s)
            @test H._ionizing_es_check_cold_mixing(shape, v, k, init, s; moments, shift) === nothing
            @test sum(init) == sum(s)
            @test isequal(s, before)
            bound = Q(big(k) * (moments ? 1 : D), big(1) << 127) * sum(init)
            @test sum(z -> max(z, 0), s .- vec(exact)) <= bound
            a = reshape(init, shape)
            b = reshape(s, shape)
            power = max(H._ionizing_es_cold_power(a), H._ionizing_es_cold_power(b))
            loss, dist = H._ionizing_es_cold_squares(a, b, shift, power)
            @test loss == sum(abs2, a) - sum(abs2, b)
            @test dist == (shift === nothing ? 0 : sum(abs2, b .- circshift(a, shift)))
            for d = 1:D
                by1 = ntuple(i -> Int(i == d), D)
                @test H._ionizing_es_cell_variation(b, d, power) == sum(abs, b .- circshift(b, by1))
            end
            calls[] += 1
        end
    end
end
@testset "dual arithmetic vs exact integer reference" begin
    for _ = 1:2000
        p = rand(rng, -800:800)
        n = big(rand(rng, Int64)) * (big(1) << rand(rng, 1:180)) + rand(rng, Int64)
        d = rand(rng, Bool) ? 1 : rand(rng, 1:16385)
        x = Q(n, d) * (p >= 0 ? Q(big(1) << p) : Q(big(1), big(1) << -p))
        @test (@inferred H._ionizing_es_round_down(x)) == reference_round(x)
    end
    for _ = 1:600
        a = [Q(randn(rng)) * Q(ldexp(1.0, rand(rng, -800:800))) for i = 1:rand(rng, 1:35)]
        rand(rng, Bool) && (a[end] /= 37)
        b = deepcopy(a)
        @test (@inferred H._ionizing_es_sum_weights(a)) == sum(a)
        @test isequal(a, b)
    end
end
@testset "moment and stock vs exact displacements" begin
    for T in (Float64, Float32),
        shape in ((4,), (4, 3), (3, 2, 4), (1, 1, 1), (3, 1, 2)),
        trial = 1:8

        v = ntuple(d -> trial == 1 ? T(2.0^62) : rand(rng, Bool) ? T(randn(rng)) : zero(T), 3)
        checkdrift(T, shape, v)
    end
end
@show calls[] uncertain_count[] Sys.maxrss()
