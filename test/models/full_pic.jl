# Building blocks of the electromagnetic particle models with numbers from the whole range of a
# float: the longitudinal part of fields and currents, the field equations, the kick of a
# population, its total charge and the energy of the fields.
using HybridPlasmaPIC, Random, Test, Main.TestSupport
# The code of this file runs too rarely to be worth optimizing.
Base.Experimental.@compiler_options optimize = 0 compile = min infer = false
include("support/four_cells.jl")
include("support/fourier_modes.jl")
const FLOATS = (Float64, Float32)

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
    return map(inverse, modes)
end

const GRIDS =
    [(Float64, (4,)), (Float64, (4, 4)), (Float64, (5,)), (Float64, (6,)), (Float32, (4,))]
@testset "The longitudinal parts of E and J are exact, $T on $n cells" for (T, n) in GRIDS
    rng, high, tiny = Xoshiro(5), exponent(floatmax(T)), nextfloat(zero(T))
    low = exponent(tiny) + 10
    # Exponents of the amplitudes, of the length of the domain and of the time step.
    scales = [
        (0, 0, 0),
        (high - 5, 0, 0),
        (low, 0, 0),
        (0, high - 5, 0),
        (0, 4 - high, 0),
        (0, 0, 4 - high),
        (low, high - 5, 0),
    ]
    # Only on four cells can the reference tell that a uniform field has no other modes. In all
    # other fields the first cell holds most of the amount. A random sum could be so small that
    # an extreme case stays in the range of an ordinary transform.
    most = [i == 1 for i in LinearIndices(n)]
    for (a, l, t) in scales, spread in (last(n) == 4 ? (1, 0) : (1,)), seed in (1, 0)
        field(peak = 8) = ldexp.(1 .+ spread .* (peak .* most .+ randn(rng, T, n)), a)
        g, dt = FourierGrid(n, ldexp.(T.((2, 3))[1:length(n)], l)), ldexp(one(T), t)
        F, before, after = seed .* (field(), field(), field()), field(), field(24)
        # An extreme result is rounded only once, after its modes have lost what is below an eighth
        # of the smallest number. With its 256 bits the reference cannot decide how to round a
        # result in the middle between two numbers.
        function near(result, F, source, extreme; keep)
            expected = projected(F, source, g; keep)
            ordinary = 8Q(eps(T)) * largest(expected)
            bound(x) = extreme ? Q(501, 1000) * Q(eps(x)) + Q(tiny) / 4 : ordinary
            return all(map((f, exact) -> all(abs.(f .- exact) .<= bound.(f)), result, expected))
        end
        lost, none = (Q.(before) .- Q.(after)) ./ Q(dt), zero(before)
        E = H._spectral_divergence_project!(map(copy, F), before, g)
        @test near(E, F, before, a != 0 || seed == 0 && l != 0; keep = true)
        B = H._spectral_divergence_project!(map(copy, F), nothing, g)
        @test near(B, F, none, a != 0; keep = true)
        # The second current has only one component, and the charge does not change.
        for (raw, final, source) in ((F, after, lost), ((none, F[2], none), before, none))
            J = H._empic_correct_current!(map(similar, F), raw, before, final, g, dt)
            @test near(J, raw, source, a != 0 || seed == 0 && (l, t) != (0, 0); keep = false)
        end

        length(n) == 1 || continue
        es, mean = EMPIC1D(g, 1), first(F[1])
        foreach(copyto!, (es.rho_n, es.rho_np1), (before, after))
        Jx, drift = H._esirkepov_Jx!(es, mean, dt), fill(mean, n)
        @test near((Jx,), (drift,), lost, a != 0 || seed == 0 && (l, t) != (0, 0); keep = false)
        # The total charge does not change if the cells only exchange their contents. A mean
        # current could be so large that rounding removes all other modes.
        reverse!(copyto!(es.rho_np1, before))
        H._esirkepov_Jx!(es, zero(mean), dt)
        @test charge_conservation_residual(es, dt) <= 16max(eps(T), tiny / largest((es.Jx,)))
        # The caller may prescribe the mean and the alternating part, which no charge determines.
        parts = first(F[1], 2 - isodd(only(n)))
        kept = [parts[mod1(i, length(parts))] for i = 1:only(n)]
        for (negate, source, null_modes, extra) in
            ((false, before, nothing, none), (true, -before, Q.(parts), kept))
            Ex = H._em_1d_poisson!(similar(before), before, g; negate, null_modes)
            @test near((Ex,), (extra,), source, (a, l) != (0, 0); keep = true)
        end
    end
end

centre!(es::EMPIC, before) = H._empic_center_magnetic!(es, es.g, before)
centre!(es::EMPIC1D, before) = H._empic1d_center_magnetic!(es, es.g, before, zero(before))
advance!(es::EMPIC, parts, before, dt) =
    H._empic_update_fields!(es, es.g, es.c^2, parts, before, dt)
advance!(es::EMPIC1D, parts, before, dt) =
    H._empic1d_update_fields!(es, es.g, 4, es.c^2, parts, before, dt)
centred(es::EMPIC) = es.Bc
centred(es::EMPIC1D) = (zero(es.Bzc), zero(es.Bzc), es.Bzc)
stored(es::EMPIC) = es.E, es.B, es.J, (es.rho_n, es.rho_np1)
stored(es::EMPIC1D) = (es.Ex, es.Ey), (es.Bz,), (es.Jx, es.Jy), (es.rho_n, es.rho_np1)

# A product of these numbers often leaves their range, or loses the last bits near its lower
# end, although the result does not.
const CASES = ((EMPIC1D, Float64, (4,)), (EMPIC1D, Float32, (4,)), (EMPIC, Float64, (4, 4, 4)))
@testset "The field equations hold for numbers of every size, $case" for case in CASES
    Model, T, n = case
    rng, planar, count = Xoshiro(10), length(n) == 1, 0
    low, high = exponent(floatmin(T)), exponent(floatmax(T))
    number(x) = ldexp(rand(rng, (-1, 1)) * (1 + rand(rng, T)), x + rand(rng, -2:0))
    # An ordinary result differs from the exact one by a few roundings of the largest term. Below
    # the range of the ordinary numbers, and if a part leaves the range, it is rounded once.
    function near(new, exact, size)
        isfinite(new) || return new == T(exact)
        return abs(Q(new) - exact) <= 64Q(eps(T)) * size + Q(nextfloat(zero(T))) / 2
    end
    all_near(new, exact, size) = all(map((a, b, c) -> all(near.(a, b, c)), new, exact, size))
    while count < (planar ? 300 : 40)
        # The exponents of the length, of the time step and of E. The terms of an equation have
        # about the same size if c is near L/dt, B near E*dt/L, J near E/dt and the charge near
        # E/L. On one axis E has two sizes for the even and the odd cells, which do not affect
        # each other. Otherwise its first component differs from the others.
        l, t, e = rand(rng, low:high), rand(rng, low:high), rand(rng, low:high, 2)
        parts = (e, reverse(e) .+ t .- l, e .- t, reverse(e) .- l)
        all(x -> low + 8 <= x <= high - 10, (l, t, l - t)) || continue
        all(x -> low - 40 <= x <= high - 10, reduce(vcat, parts)) || continue
        count += 1
        g = FourierGrid(n, map(_ -> abs(number(l)), n))
        es, dt, before = Model(g, 1; c = abs(number(l - t))), abs(number(t)), abs(number(t))
        for (F, x) in zip(stored(es), parts), (c, f) in enumerate(F), i in eachindex(f)
            f[i] = number(x[planar ? mod1(i, 2) : min(c, 2)])
        end
        exact(F) = map(f -> Q.(f), F)
        E, B, J, c = exact(electric(es)), exact(magnetic(es)), exact(current(es)), Q(es.c)
        # A bound of each component of a curl, in which the two other components take part, and on
        # one axis only the two neighbours.
        reach(F) =
            ntuple(3) do d
                f, k = abs.(F[mod1(d + 1, 3)]) .+ abs.(F[mod1(d + 2, 3)]), sum(k -> Q(k[2]), g.kvec)
                return k .* (planar ? circshift(f, 1) .+ circshift(f, -1) : fill(maximum(f), n))
            end
        sizes(F, change) = map((f, moved) -> abs.(f) .+ moved, F, change)

        half, whole = Q(before) / 2, (Q(before) + Q(dt)) / 2
        derivatives = centre!(es, before)
        @test all_near(centred(es), B .- half .* curl(E, g), sizes(B, half .* reach(E)))
        advance!(es, derivatives, before, dt)
        @test all_near(magnetic(es), B .- whole .* curl(E, g), sizes(B, whole .* reach(E)))
        B = exact(magnetic(es))
        change = Q(dt) .* (c^2 .* curl(B, g) .- J)
        moved = map((r, j) -> Q(dt) .* (c^2 .* r .+ abs.(j)), reach(B), J)
        @test all_near(electric(es), E .+ change, sizes(E, moved))

        delta = Q.(es.rho_np1) .- Q.(es.rho_n)
        visible = delta .- hidden(delta) .+ sum(delta) / length(delta)
        flow = Q(dt) .* sum(d -> slope(J[d], d, g), eachindex(n))
        scale = iszero(visible) ? one(Q) : largest((visible,))
        residual = largest((visible .+ flow,)) / scale
        size = largest((delta,)) + Q(dt) * largest(reach(J))
        @test near(charge_conservation_residual(es, dt), residual, (1 + residual) * size / scale)
    end
    # Only the sum E - dt*J is in the range, not dt*J.
    full, huge = Model(FourierGrid(n, T.(n)), 1), floatmax(T)
    foreach(f -> fill!(f, huge), (stored(full)[1]..., stored(full)[3]...))
    advance!(full, centre!(full, one(T)), one(T), T(3 / 2))
    @test all(f -> all(==(-huge / 2), f), stored(full)[1])
end

@testset "A derivative keeps the numbers of every size" begin
    # On four cells a value affects only its two neighbours, which do not feel the other values.
    # The transform refuses numbers close to the smallest one next to the largest ones.
    es, huge = EMPIC1D(FourierGrid((4,), (2.0f0,)), 1), floatmax(Float32) / 8
    @test all(-139:exponent(huge)) do x
        es.Ey .= [huge, ldexp(1.0f0, x), -huge, 0]
        centre!(es, 2.0f0)
        expected = -slope(Q.(es.Ey), 1, es.g)
        all(abs.(es.Bzc .- expected) .<= 4eps(Float32) .* abs.(expected) .+ nextfloat(0.0f0))
    end
    # A mean over two stages contains the parts of both, each with its own scale.
    stages = map(scale -> (; electric = [[(ones(4), Q(scale))]]), (4, 8))
    parts = H._empic_weighted_derivative(stages, (Q(1 // 4), Q(3 // 4)), :electric, 1)
    @test parts == [(ones(4), 1), (ones(4), 6)]
end

@testset "A population moves like its single particles, $Model" for Model in (EMPIC1D, EMPIC)
    rng, g, D = Xoshiro(12), cells(Model), Model === EMPIC1D ? 1 : 2
    ps = ParticleSet{D,Float64}(4; q = -1)
    factor = H._validated_boris_factor(ps)
    for _ = 1:200
        # The exponents of the time step and of the velocity. The fields turn the particle by an
        # angle near one and change its velocity by about as much as it has, if their numbers
        # exist. A component can be much smaller than the others.
        t, v = rand(rng, -1015:1015), rand(rng, -1060:1015)
        e = clamp(v - t, -1060, 1015)
        dt, c = ldexp(1.0, t), ldexp(4.0, max(v, e + t))
        numbers(x) = ldexp.(2 .* rand(rng, 4) .- 1, x - rand(rng, (0, 300)))
        velocity, E, B = map(x -> ntuple(_ -> numbers(x), 3), (v, e, -t))
        if Model === EMPIC1D
            foreach(f -> fill!(f, 0), (E[3], B[1], B[2]))
        end
        fields = Model === EMPIC1D ? (E[1], E[2], B[3]) : (E, B)
        samples = [map(f -> f[p], (velocity..., E..., B...)) for p = 1:4]
        kicks = (s -> boris_kick(s..., -1.0, dt), s -> H._boris_rel(s..., factor, dt, c))
        for (relativistic, kick) in zip((false, true), kicks)
            foreach(copyto!, ps.v, velocity)
            H._push_velocities!(Model(g, 1; c, relativistic), ps, fields..., dt)
            @test collect(zip(ps.v...)) == kick.(samples)
            # The planar model has its own half step back in time. It makes a few roundings of the
            # largest term, like the formula for all components.
            Model === EMPIC1D || continue
            planar = map(copy, velocity)
            H._prime_empic1d!(planar, fields..., factor, dt, 4, relativistic, c)
            for p = 1:4
                single = map(F -> map(f -> f[p:p], F), (velocity, E, B))
                term = largest((single[1]..., dt .* single[2][1], dt .* single[2][2]))
                H._prime_leapfrog!(single..., factor, dt, 1, relativistic, c)
                defect = largest(map((a, b) -> a[p:p] .- b, planar, single[1]))
                @test defect <= 16eps() * term + nextfloat(0.0)
            end
        end
    end
    # The sum of a position and its change can be in the range although the change is not.
    unit, mid = 2.0^1023, ntuple(_ -> zeros(4), D)
    foreach(x -> fill!(x, unit / 2), ps.x)
    foreach((v, moves) -> fill!(v, moves ? -unit : 0), ps.v, (true, D == 2, false))
    H._drift_record_mid!(ps, (D == 1 ? (only(mid), 2.0, unit) : (mid, 2.0, (unit, unit)))...)
    @test all(x -> all(==(-3 * (unit / 2)), x), ps.x) && all(x -> all(==(unit / 2), x), mid)
end

# The cells hold small differences of large charges. Each of them is rounded once.
@testset "The total charge is that of the particles, mobile = $mobile" for mobile in (false, true)
    rng, g = Xoshiro(11), cells(EMPIC1D)
    electrons, ions = map((-1, 1)) do q
        ps = ParticleSet{1,Float64}(256; q)
        ps.x[1] .= mod.((0:255) ./ 128 .+ 1e-3 .* randn(rng, 256), 2)
        ps.weight .= (1 .+ 1e-3 .* randn(rng, 256)) ./ 128
        return ps
    end
    es = EMPIC1D(g, 1; mobile, mi = 1)
    init_empic!(es, electrons, (mobile ? (ions,) : ())...)
    positive = mobile ? sum(Q, ions.weight) : Q(2)
    defect = sum(Q, es.rho_n) / 2 - positive + sum(Q, electrons.weight)
    @test abs(defect) <= eps() / 4 * sum(abs, es.rho_n) <= 0.01eps()
end

@testset "The difference of the background and the electrons is rounded once" begin
    unit, g, ps = 2.0^1023, cells(EMPIC1D), ParticleSet{1,Float64}(1; q = -1)
    es = EMPIC1D(g, 1; n0 = unit)
    # The density of the electrons is 5/2*unit, which exceeds the range.
    ps.x[1][1], ps.weight[1] = g.dx[1], 5 / 4 * unit
    init_empic!(es, ps)
    @test es.rho_n == unit .* [1, -3 / 2, 1, 1]
end

# Exponents of E, B, c and the length of the domain. Nothing stands for a field that vanishes.
# The squares of the fields and of c leave the range of a float, their product returns to it. In
# the second row only the product of two cell sides leaves it.
const ENERGIES = [
    (0, 0, 1, 0),
    (400, 390, 1, -600),
    (-700, -700, 1, 900),
    (700, 690, 1, -900),
    (0, -700, 700, 0),
    (0, nothing, 700, 0),
    (nothing, nothing, 700, 900),
    (509, 0, 1, 0),
    (-30, -530, 500, 0),
    (-100, 500, -600, 0),
    (nothing, -300, -300, 900),
    (-700, nothing, 1, 900),
]
squares(fields) = sum(f -> sum(abs2, Q.(f)), fields)

const PRECISIONS = [(Model, T) for Model in (EMPIC1D, EMPIC) for T in FLOATS]
@testset "The field energy is the exact sum, rounded once, $case" for case in PRECISIONS
    Model, T = case
    # In the first rows, one or two, no number leaves the range.
    rng, (n, ordinary) = Xoshiro(6), Model === EMPIC1D ? ((4,), 2) : ((4, 4), 1)
    model(c, l) = Model(FourierGrid(n, ldexp.(T.((2, 3))[1:length(n)], l)), 1; c = ldexp(one(T), c))
    for exponents in ENERGIES
        e, b, c, l = map(x -> x === nothing || T === Float64 ? x : x ÷ 10, exponents)
        es = model(c, l)
        E, B = stored(es)
        for (parts, x) in ((E, e), (B, b)), f in parts
            x === nothing || (f .= ldexp.(abs.(randn(rng, T, n)), x))
        end
        expected = T((squares(E) + Q(es.c)^2 * squares(B)) * prod(Q, es.g.dx) / 2)
        # Only ordinary numbers of type Float64 are added in ordinary arithmetic.
        rtol = T === Float64 && exponents in first(ENERGIES, ordinary) ? 16eps() : 0
        @test em_field_energy(es) ≈ expected rtol = rtol
    end
    es = model(0, 0)
    for bad in (Inf, NaN)
        stored(es)[1][1][1] = bad
        @test isequal(em_field_energy(es), T(bad))
    end
end

@testset "A sum of squares is exact and its bounds hold" begin
    # 1 + 2^-24 is the middle between two numbers of type Float32. The last square decides.
    es = EMPIC1D(FourierGrid((4,), (8.0f0,)), 1)
    for (last, energy) in ((0, 1.0f0), (2.0^-60, nextfloat(1.0f0)))
        es.Ex .= [1, 2.0^-12, last, 0]
        @test em_field_energy(es) == energy
    end

    rng = Xoshiro(8)
    for T in FLOATS
        tiny, huge = nextfloat(zero(T)), floatmax(T)
        lists = (T[tiny, huge, 0, -1], T[tiny, 3tiny, 0], T[0], ldexp.(randn(rng, T, 64), 90))
        for f in (lists..., randn(rng, T, 64), T[huge, Inf])
            @test H._field_square_sum_exact((f, f)) == 2 * sum(abs2, Q.(f))
        end
    end
    # The sum of 2^22 squares of almost 2^106 no longer fits into 128 bits.
    many = fill(prevfloat(2.0), 2^22 + 2)
    @test H._field_square_sum_exact((many,)) == length(many) * Q(many[1])^2

    # A sum of n numbers has a relative error of less than n*eps.
    lower, upper = H._field_roundoff_bounds(4.0, Int128(1000)) ./ 4
    @test 1 - 1001eps() <= lower <= 1 - 1000eps() && 1 + 1000eps() <= upper <= 1 + 1001eps()
    @test H._field_roundoff_bounds(1.0, Int128(2)^52) === nothing
end

@testset "An alternating part and a uniform shift leave with one rounding, $T" for T in FLOATS
    tiny, huge = nextfloat(zero(T)), floatmax(T)
    # Without its alternating part, the second field is close to the middle between two numbers.
    fields = (
        T[1, 2, -3, 5],
        T[huge, huge, eps(huge)/2^60, 2eps(huge)],
        T[huge, -huge, huge, -huge],
        T[huge, -1, 0, 1],
        T[tiny, 0, 0, 0],
    )
    for f in fields
        modes = transform(Q.(f), -1)
        modes[3] = 0
        @test H._zero_nyquist_mode!(copy(f)) == T.(inverse(modes))
    end
    @test H._zero_nyquist_mode!(T[1, 2, 4]) == [1, 2, 4]
    # The second shift changes 1 to slightly less than the middle between two numbers.
    cells, edge = T[0, 0.1, 1, -1, huge, -huge], Q(eps(T)) * (1 + Q(2)^-100) / 4
    for shift in Q.((1 // 10, edge, -edge, Q(tiny) / 3, 3 * Q(huge) / 2, -3 * Q(huge) / 2))
        @test H._empic_complete_charge_shift!(copy(cells), shift) == T.(Q.(cells) .- shift)
    end
end

@testset "Invalid input is rejected and stays visible" begin
    g, ps, ones3 = FourierGrid((4,), (2.0,)), ParticleSet{1,Float64}(2), ntuple(_ -> ones(4), 3)
    weigh(weights...; count = length(weights)) =
        () -> H._empic_weighted_derivative(ntuple(_ -> nothing, count), weights, :electric, 1)
    shift(cell, amount) = () -> H._empic_complete_charge_shift!([cell], amount)
    check_inputs(
        "projection grid axes differ" => () -> H._spectral_divergence_project!(ones3, zeros(5), g),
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
        "midpoint buffer length" => () -> H._drift_record_mid!(ps, (zeros(1),), 1.0, (2.0,)),
        "current work length" =>
            () -> H._empic_add_species_current!(ones3, ps, zeros(1), ones(4), g, CIC(), false),
        "satisfy |v| < c" =>
            () -> H._boris_rel_repair((0.0, 0.0, 0.0), 1.0, zeros(8)..., -1.0, 1.0, 1.0),
        "_prime_empic1d!: input velocity" =>
            () -> H._prime_empic1d!(ones3, ones3..., -1.0, 1.0, 1, true, 1.0),
        "electron particle count" => () -> H._ensure_empic_electron_buffers!(EMPIC(g, 1), -1),
        "ion particle count" => () -> H._ensure_empic_ion_buffers!(EMPIC(g, 1), -1),
        "supports D = 1, 2, or 3" =>
            () -> EMPIC(FourierGrid((2, 2, 2, 2), (1.0, 1.0, 1.0, 1.0)), 1),
    )
    # One axis and no electrons are enough.
    @test H._ensure_empic_electron_buffers!(EMPIC(g, 1), 0).g === g
    for bad in (NaN, Inf)
        F = map(copy, ones3)
        F[1][1] = bad
        J = H._empic_correct_current!(map(copy, F), F, ones(4), ones(4), g, 1.0)
        @test !any(isfinite, J[1])
        @test !any(isfinite, H._spectral_divergence_project!(F, ones(4), g)[1])
        es = EMPIC1D(g, 1)
        es.rho_n[1] = bad
        @test !all(isfinite, H._em_1d_poisson!(es.Ex, es.rho_n, g))
        @test !all(isfinite, H._esirkepov_Jx!(es, 1.0, 1.0))
    end
    @test all(isnan, H._zero_nyquist_mode!([NaN, 1.0, 2.0, 3.0]))
    # No current can move a charge in no time.
    es = EMPIC1D(g, 1)
    es.rho_np1[1] = 1
    @test !all(isfinite, H._esirkepov_Jx!(es, 1.0, 0.0))
end

@testset "Both currents cancel when two equal beams have different marker orders" begin
    # A large weight followed by 16384 single units loses them all in Float32.
    # Reversing the weights of a co-moving positive beam must still give zero.
    n = 16384
    grid = FourierGrid((3,), (3.0f0,))
    for Model in (EMPIC1D, EMPIC)
        e, i = [ParticleSet{1,Float32}(n + 1; q, m = 1) for q in (-1, 1)]
        e.weight[1] = i.weight[end] = 2^24
        e.v[1] .= i.v[1] .= e.v[2] .= i.v[2] .= 1
        es = Model(grid, n + 1; mi = 1, mobile = true, shape = NGP())
        init_empic!(es, e, i)
        step_empic!(es, e, i, 1 / 32)
        @test all(iszero, current(es))
        @test all(iszero, electric(es))
    end
end

@testset "The current retains a unit of signed weight during a drift" begin
    for T in (Float32, Float64), Model in (EMPIC1D, EMPIC)
        grid = FourierGrid((2,), (T(2),))
        large = ldexp(one(T), precision(T))
        e = ParticleSet{1,T}(3; q = -1, m = 1)
        e.weight .= T[large, 1, -large]
        e.v[1] .= e.v[2] .= 1
        es = Model(grid, 3; n0 = 0, shape = NGP())
        init_empic!(es, e)
        step_empic!(es, e, 1 / 32)
        # The mean is the only resolved current mode of the two-cell mesh.
        @test all(==(T(-0.5)), current(es)[1])
        @test all(==(T(-0.5)), current(es)[2])
    end
end

@testset "Opposite weights in one species cancel before the uniform charge correction" begin
    for T in (Float32, Float64), Model in (EMPIC1D, EMPIC)
        g = FourierGrid((2,), (T(2),))
        large = ldexp(one(T), precision(T))
        e = ParticleSet{1,T}(3; q = -1, m = 1)
        e.weight .= T[large, 1, -large]
        e.x[1] .= zero(T)
        es = Model(g, 1; n0 = 0, shape = NGP())
        init_empic!(es, e)
        @test es.rho_n == T[-1, 0]
        e.weight .= T[large, -large, 1]
        init_empic!(es, e)
        @test es.rho_n == T[-1, 0]
    end
end
