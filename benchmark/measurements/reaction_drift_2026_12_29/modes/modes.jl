@assert VERSION >= v"1.13"
println((; VERSION, threads = Threads.nthreads()))
using HybridPlasmaPIC, Test, Random
@assert realpath(pkgdir(HybridPlasmaPIC)) == realpath(pwd())
const H = HybridPlasmaPIC
const Q = Rational{BigInt}
const rng = Xoshiro(254)
function reference(x, mask)
    sum(CartesianIndices(x)) do I
        sign = sum(d -> (mask[d] - 1) * (I[d] - 1), 1:ndims(x))
        isodd(sign) ? -x[I] : x[I]
    end
end
@testset "Parity class sums equal all direct alternating sums" begin
    cases = 0
    checks = 0
    for D = 1:3, n in Iterators.product(ntuple(_ -> (1, 2, 3, 4), D)...), trial = 1:5
        shape = map(k -> k == 1 ? 3 : k, n)
        backing = [Q(rand(rng, UInt64)) * Q(2)^rand(rng, -256:256) for _ in CartesianIndices(shape)]
        subset = map(k -> k == 1 ? (2:2) : (1:k), n)
        x = view(backing, subset...)
        p = H._ionizing_es_cold_power(x)
        before = deepcopy(backing)
        lo, hi, total, bins = H._ionizing_es_cold_stats(x, p)
        @test isequal(before, backing)
        @test (lo, hi, total) == (minimum(x), maximum(x), sum(x))
        @test size(bins) == map(k -> iseven(k) ? 2 : 1, n)
        for mask in CartesianIndices(bins)
            @test bins[mask] == reference(x, mask) * big(2)^p
            checks += 1
        end
        cases += 1
    end
    @show cases checks
end
@testset "One quantum at either side of the rounding bound" begin
    for p in (0, 3, 128, 513), sign in (-1, 1), side in (-1, 1)
        a = BigInt[0, sign*17]
        b = BigInt[0, side*23]
        margin = 3Q(2)^(-p)
        @test H._ionizing_es_check_cold_modes(a, b, p, margin) === nothing
        @test_throws "alternating" H._ionizing_es_check_cold_modes(a, b, p, margin - Q(2)^(-p - 2))
        b[2] += side
        @test_throws "alternating" H._ionizing_es_check_cold_modes(a, b, p, margin)
        @test H._ionizing_es_check_cold_modes(a, b, p, margin + Q(2)^(-p - 1)) === nothing
    end
end
@testset "Alternation only on a joint subset of axes, or cancelling across static slices" begin
    for n in ((8, 2), (8, 2, 2), (8, 4, 2)), stationary in (true, false), moments in (true, false)
        D = length(n)
        x = Q[1, 1, 1, 2, 1, 1, 4, 3]
        y = Q[11, 6, 4, 5, 6, 5, 7, 12] ./ 4
        b = y[[1, 2, 4, 3, 5, 6, 7, 8]]
        function lift(row)
            a = zeros(Q, n)
            for c in CartesianIndices(n)
                shift = mod(sum(Tuple(c)[2:end] .- 1), 2)
                a[c] = row[mod1(c[1] - shift, 8)]
            end
            return a
        end
        start, saved, edited = map(lift, (x, y, b))
        v = ntuple(d -> d == 1 ? 1.0 : stationary || d > D ? 0.0 : 16.0 / n[d], 3)
        shifts = ntuple(d -> d == 1 ? Q(1 // 2) : stationary ? Q(0) : Q(1), D)
        exact = H._ionizing_es_translate_cells(vec(start), n, shifts)
        exact = H._ionizing_es_translate_cells(exact, n, shifts)
        @test exact == vec(saved)
        g = FourierGrid(n, ntuple(_ -> 1.0, D))
        motion = H._ionizing_es_cold_motion(g, v, Q(1 // 8), 0, 2)
        validate(a) =
            H._ionizing_es_check_cold_mixing(n, v, 2, vec(start), vec(a); moments, motion...)
        @test validate(saved) === nothing
        for mask in CartesianIndices(ntuple(_ -> 2, D))
            if all(==(2), Tuple(mask))
                @test abs(reference(edited, mask) - reference(start, mask)) == prod(n[2:end]) // 2
            else
                @test reference(edited, mask) == reference(start, mask)
            end
        end
        @test_throws "alternating" validate(edited)
    end
end
@testset "A uniform slice of a moment bath retains the global rounding allowance" begin
    base = ones(Q, 4)
    # The global margin is 4 * 2^-127 for a single projection.
    m = 4Q(2)^-127
    alternating = Q[1, -1, 1, -1]
    validate(y) = H._ionizing_es_check_cold_mixing((4,), (1, 0, 0), 1, base, y; moments = true)
    @test validate(base .+ (m / 2) .* alternating) === nothing
    @test_throws "alternating" validate(base .+ m .* alternating)
end
