include(joinpath(@__DIR__, "..", "independent.jl"))

# Check both sides of the variance estimate against every known
# interval. Direct periodic sums use rational arithmetic throughout.
const cases = Ref(0)
const unclear = Ref(0)
function sweep(::Type{T}, shape::NTuple{D,Int}, v::NTuple{3,T}) where {T,D}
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
    variances = zeros(Q, D)
    t = zero(T)
    elapsed = Q(0)
    for k = 1:8
        dt = T((rand(rng) + 0.1) / 3)
        u = ntuple(d -> Q(v[d]) * Q(dt) * shape[d] / Q(g.L[d]), D)
        @test u == H._ionizing_es_cell_displacement(g, v, dt)
        for d = 1:D
            shape[d] == 1 && continue
            f = mod(u[d], 1)
            variances[d] += f * (1 - f)
        end
        stocks = H._ionizing_es_translate_cells(stocks, shape, u)
        bath = H._ionizing_es_translate_cell_maxwell(g, bath, dt)
        exact = independent(exact, u)
        elapsed += Q(dt)
        t += dt
        for moments in (false, true)
            uncertainty = moments ? (k + 1) * (Q(t) - Q(prevfloat(t))) : Q(0)
            est = moments ? Q(t) : elapsed
            motion = H._ionizing_es_cold_motion(g, v, est, uncertainty, k)
            shift = motion.shift
            shift === nothing && (unclear[] += 1)
            s = moments ? map(b -> b.moments.mass, bath) : stocks
            before = deepcopy(s)
            @test H._ionizing_es_check_cold_mixing(shape, v, k, init, s; moments, motion...) ===
                  nothing
            @test sum(init) == sum(s)
            @test isequal(s, before)
            x, z = reshape(init, shape), reshape(s, shape)
            least = most = Q(0)
            for d = 1:D
                lo, hi = motion.variance[d]
                @test lo <= variances[d] <= hi
                offsets = ntuple(i -> Int(i == d), D)
                jumps(a) = a .- circshift(a, offsets)
                p = H._ionizing_es_cold_power(z)
                @test H._ionizing_es_cell_jumps(z, d, p) ==
                      (sum(abs, jumps(z)), sum(abs2, jumps(z)))
                least += variances[d] * sum(abs2, jumps(exact))
                most += variances[d] * sum(abs2, jumps(x))
            end
            @test least <= sum(abs2, x) - sum(abs2, exact) <= most
            cases[] += 1
        end
    end
end
@testset "Fractional contrast and variable transport intervals" begin
    for T in (Float64, Float32),
        shape in ((4,), (4, 3), (3, 2, 4), (1, 1, 1), (3, 1, 2)),
        trial = 1:8

        v = ntuple(d -> trial == 1 ? T(2.0^62) : rand(rng, Bool) ? T(randn(rng)) : zero(T), 3)
        sweep(T, shape, v)
    end
end
@show cases[] unclear[] Sys.maxrss()
