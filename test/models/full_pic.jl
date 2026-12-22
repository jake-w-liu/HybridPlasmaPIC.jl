# Building blocks of the electromagnetic particle models: the longitudinal part of fields and
# currents and the energy of the fields, with numbers from the whole range of a float.
using HybridPlasmaPIC, Random, Test, Main.TestSupport
const H = HybridPlasmaPIC
# The code of this file runs too rarely to be worth optimizing.
Base.Experimental.@compiler_options optimize = 0 compile = min infer = false
const Q = Rational{BigInt}
largest(parts) = maximum(part -> maximum(abs, part), parts)

# On four points every factor of a Fourier transform is a power of i, and nothing is rounded.
turn(k, n) = n == 4 ? (1, im, -1, -im)[mod(k, 4)+1] : cispi(2 * big(mod(k, n)) / n)
function transform(f, direction)
    factor(x, m) = prod(turn.(direction .* (Tuple(x) .- 1) .* (Tuple(m) .- 1), size(f)))
    cells = CartesianIndices(f)
    return [sum(f[x] * factor(x, m) for x in cells) for m in cells]
end
inverse(::Type{T}, modes) where {T} = T.(real.(transform(modes, 1)) ./ length(modes))

# The field nearest to F whose divergence is the source. No derivative sees the modes with
# k = 0. A field keeps them, a current keeps only its mean.
function projected(F, source, g; keep)
    modes, sources = map(f -> transform(Q.(f), -1), F), transform(Q.(source), -1)
    for m in CartesianIndices(sources)
        k = map((axis, j) -> Q(axis[j]), g.kvec, Tuple(m))
        if any(!iszero, k)
            excess = (sum(d -> k[d] * modes[d][m], eachindex(k)) + im * sources[m]) / sum(abs2, k)
            foreach(d -> modes[d][m] -= k[d] * excess, eachindex(k))
        elseif !keep && m != first(CartesianIndices(sources))
            foreach(f -> f[m] = 0, modes)
        end
    end
    return map(f -> inverse(eltype(g.dx), f), modes)
end

const GRIDS = [(Float64, (4,)), (Float64, (4, 4)), (Float64, (5,)), (Float32, (4,))]
@testset "The longitudinal parts of E and J are exact, $T on $n cells" for (T, n) in GRIDS
    rng, r = Xoshiro(5), exponent(floatmax(T)) - 8
    # Exponents of the amplitudes, of the length of the domain and of the time step.
    scales = [(0, 0, 0), (r, 0, 0), (-r, 0, 0), (0, r + 3, 0), (0, -r - 1, 0), (0, 0, -r - 1)]
    for (a, l, t) in scales, spread in (1, 0)
        field() = ldexp.(1 .+ spread .* randn(rng, T, n), a)
        g, dt = FourierGrid(n, ldexp.(T.((2, 3))[1:length(n)], l)), ldexp(one(T), t)
        F, before, after = (field(), field(), field()), field(), field()
        # Extreme amplitudes are transformed without rounding on four cells.
        tolerance = a == 0 ? 8eps(T) : n == (4,) ? 0 : eps(T)
        function near(result, F, source; keep)
            expected = projected(F, source, g; keep)
            return largest(map((x, y) -> x .- y, result, expected)) <= tolerance * largest(expected)
        end
        lost, none = (Q.(before) .- Q.(after)) ./ Q(dt), zero(before)
        E = H._spectral_divergence_project!(map(copy, F), before, g)
        @test near(E, F, before; keep = true)
        B = H._spectral_divergence_project!(map(copy, F), nothing, g)
        @test near(B, F, none; keep = true)
        J = H._empic_correct_current!(map(similar, F), F, before, after, g, dt)
        @test near(J, F, lost; keep = false)

        length(n) == 1 || continue
        es, mean, background = EMPIC1D(g, 1), first(F[1]), first(after)
        foreach(copyto!, (es.rho_n, es.rho_np1), (before, after))
        Jx = H._esirkepov_Jx!(es, mean, dt)
        @test near((Jx,), (fill(mean, n),), lost; keep = false)
        for (offset, source) in ((nothing, before), (background, Q(background) .- Q.(before)))
            Ex = H._em_1d_poisson!(similar(before), before, g, offset, nothing)
            @test near((Ex,), (none,), source; keep = true)
        end
    end
end

# Exponents of E, B, c and the length of the domain. Nothing stands for a field that vanishes.
# The squares of the fields and of c leave the range of a float, their product returns to it.
const ENERGIES = [
    (0, 0, 1, 0),
    (-700, -700, 1, 900),
    (700, 690, 1, -900),
    (0, -700, 700, 0),
    (0, nothing, 700, 0),
    (nothing, nothing, 700, 900),
    (509, 0, 1, 0),
]
fields(es::EMPIC) = es.E, es.B
fields(es::EMPIC1D) = (es.Ex, es.Ey), (es.Bz,)
squares(fields) = sum(f -> sum(abs2, Q.(f)), fields)

const FLOATS = (Float64, Float32)
const PRECISIONS = [(Model, T) for Model in (EMPIC1D, EMPIC) for T in FLOATS]
@testset "The field energy is the exact sum, rounded once, $case" for case in PRECISIONS
    Model, T = case
    rng, n = Xoshiro(6), Model === EMPIC1D ? (4,) : (4, 4)
    model(c, l) = Model(FourierGrid(n, ldexp.(T.((2, 3))[1:length(n)], l)), 1; c = ldexp(one(T), c))
    for exponents in ENERGIES
        e, b, c, l = map(x -> x === nothing || T === Float64 ? x : x ÷ 10, exponents)
        es = model(c, l)
        E, B = fields(es)
        for (parts, x) in ((E, e), (B, b)), f in parts
            x === nothing || (f .= ldexp.(randn(rng, T, n), x))
        end
        expected = T((squares(E) + Q(es.c)^2 * squares(B)) * prod(Q, es.g.dx) / 2)
        # Only ordinary numbers of type Float64 are added in ordinary arithmetic.
        rtol = T === Float64 && exponents == first(ENERGIES) ? 16eps() : 0
        @test em_field_energy(es) ≈ expected rtol = rtol
    end
    es = model(0, 0)
    for bad in (Inf, NaN)
        fields(es)[1][1][1] = bad
        @test isequal(em_field_energy(es), T(bad))
    end
end

@testset "A sum of squares is exact and its bounds hold" begin
    # 1 + 2^-24 is the middle between two numbers of type Float32. The last square decides.
    es = EMPIC1D(FourierGrid((4,), (8.0f0,)), 1)
    es.Ex .= [1, 2.0^-12, 2.0^-60, 0]
    @test em_field_energy(es) == nextfloat(1.0f0)

    rng = Xoshiro(8)
    for T in FLOATS
        tiny, huge = nextfloat(zero(T)), floatmax(T)
        lists = (T[tiny, huge, 0, -1], T[tiny, 3tiny, 0], T[0], ldexp.(randn(rng, T, 64), 90))
        for f in (lists..., randn(rng, T, 64), T[1, Inf])
            @test H._field_square_sum_exact((f, f)) == 2 * sum(abs2, Q.(f))
        end
    end
    # The sum of 2^22 squares of almost 2^106 no longer fits into 128 bits.
    many = fill(prevfloat(2.0), 2^22 + 2)
    @test H._field_square_sum_exact((many,)) == length(many) * Q(many[1])^2

    # A sum of n numbers has a relative error of less than n*eps.
    lower, upper = H._field_roundoff_bounds(1.0, Int128(1000))
    @test 1 - 1001eps() <= lower <= 1 - 1000eps() && 1 + 1000eps() <= upper <= 1 + 1001eps()
    @test H._field_roundoff_bounds(1.0, Int128(2)^52) === nothing
end

@testset "An alternating part and a uniform shift leave with one rounding, $T" for T in FLOATS
    tiny, huge = nextfloat(zero(T)), floatmax(T)
    for f in (T[1, 2, -3, 5], T[huge, -huge, huge, -huge], T[huge, -1, 0, 1], T[tiny, 0, 0, 0])
        modes = transform(Q.(f), -1)
        modes[3] = 0
        @test H._zero_nyquist_mode!(copy(f)) == inverse(T, modes)
    end
    @test H._zero_nyquist_mode!(T[1, 2, 4]) == [1, 2, 4]
    cells = T[0, 0.1, -1, huge, -huge]
    for shift in Q.((1 // 10, -1 // 10, Q(tiny) / 3, 3 * Q(huge) / 2, -3 * Q(huge) / 2))
        @test H._empic_complete_charge_shift!(copy(cells), shift) == T.(Q.(cells) .- shift)
    end
end

@testset "The kick for batches with small numbers agrees with the checked kick" begin
    rng = Xoshiro(4)
    for T in FLOATS
        v, fields, qm, dt, c = 2 .* rand(rng, T, 3) .- 1, randn(rng, T, 6), T(-1), T(1 / 8), T(2)
        native = H._boris_rel_native(v..., fields..., qm, dt, c)
        @test maximum(abs, native .- H._boris_rel(v..., fields..., qm, dt, c)) <= 8eps(T) * c
    end
end

@testset "Invalid input is rejected and stays visible" begin
    g, ps, ones3 = FourierGrid((4,), (2.0,)), ParticleSet{1,Float64}(2), ntuple(_ -> ones(4), 3)
    weigh(weights...; count = length(weights)) =
        () -> H._empic_weighted_derivative(ntuple(_ -> nothing, count), weights, :electric, 1)
    shift(cell, amount) = () -> H._empic_complete_charge_shift!([cell], amount)
    check_inputs(
        "projection grid axes differ" =>
            () -> H._spectral_divergence_project!(ones3, zeros(5), g),
        "uniform shift must be finite" => shift(1.0, Q(1, 0)),
        "requires finite input cells" => shift(NaN, Q(1)),
        "derivative weights are invalid" => weigh(),
        "derivative weights are invalid" => weigh(Q(1); count = 2),
        "derivative weights are invalid" => weigh(1.0),
        "derivative weights are invalid" => weigh(Q(1, 0)),
        "derivative weights are invalid" => weigh(Q(2), Q(-1)),
        "derivative weights are invalid" => weigh(Q(1 // 2)),
        "input values must be finite" => () -> H._em_field_exponents([Inf]),
        "requires dyadic inputs" => () -> H._em_dyadic_transform(fill(complex(Q(1 // 3)), 4), g),
        "leaves no normal input band" =>
            () -> H._em_normalized_derivative_parts(ones(4), g, 1, (1, 1), (-1050, 1050)),
        "midpoint buffer length" => () -> H._swap_positions_with_midpoints!(ps, (zeros(1),)),
        "current work length" =>
            () -> H._empic_add_species_current!(ones3, ps, zeros(1), ones(4), g, CIC(), false),
        "subluminal velocity domain" =>
            () -> H._boris_rel_native(0.0, 0.0, 0.0, 2.0^40, zeros(5)..., 1.0, 1.0, 1.0),
    )
    for bad in (NaN, Inf)
        F = map(copy, ones3)
        F[1][1] = bad
        J = H._empic_correct_current!(map(copy, F), F, ones(4), ones(4), g, 1.0)
        @test !any(isfinite, J[1])
        @test !any(isfinite, H._spectral_divergence_project!(F, ones(4), g)[1])
    end
end
