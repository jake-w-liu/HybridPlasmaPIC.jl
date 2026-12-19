module MomentNormalizationTests

# Moment range completion is generic in T; Float64 carries the range cases and
# Float32 is kept only where a Float64 coefficient is narrowed into Float32.
using HybridPlasmaPIC, Test, Random
const H = HybridPlasmaPIC
const Q = Rational{BigInt}
struct FixedMomentShape{T} <: H.ShapeFunction
    coefficients::Tuple{T,T}
end
H.width(::FixedMomentShape) = 2
H._stencil1d(shape::FixedMomentShape, s) = (floor(Int, s), shape.coefficients)

# Exact rational oracle over complete cell expressions; no production replay.
function exact_moment(ps, g, shape, component = 0, charge = one(eltype(ps.weight)))
    acc = fill(zero(Q), g.n)
    for p in eachindex(ps.weight)
        axes_stencils = map(1:length(g.n)) do d
            H._stencil1d(shape, H._particle_cell_position(ps, g, d, p))
        end
        for offsets in Iterators.product((1:H.width(shape) for _ in g.n)...)
            contribution = Q(ps.weight[p]) * Q(charge)
            component == 0 || (contribution *= Q(ps.v[component][p]))
            destination = ntuple(length(g.n)) do d
                base, coeffs = axes_stencils[d]
                contribution *= Q(coeffs[offsets[d]])
                mod(base + offsets[d] - 1, g.n[d]) + 1
            end
            acc[destination...] += contribution
        end
    end
    volume = prod(Q(dx) for dx in g.dx)
    return map(x -> H._from_exact(eltype(ps.weight), x / volume), acc)
end

# The released ordered arithmetic, the reference for ordinary/nonfinite inputs.
function original_deposit!(out, ps, vals, g, shape)
    fill!(out, zero(eltype(out)))
    D = length(g.n)
    for (p, vi) in enumerate(eachindex(vals))
        st = ntuple(d -> H._stencil1d(shape, H._particle_cell_position(ps, g, d, p)), D)
        for c in CartesianIndices(ntuple(_ -> H.width(shape), D))
            o = Tuple(c)
            w = vals[vi]
            for d = 1:D
                w *= st[d][2][o[d]]
            end
            idx = ntuple(d -> mod(st[d][1] + o[d] - 1, g.n[d]) + 1, D)
            out[idx...] += w
        end
    end
    out
end
# Unnormalized released deposit of weight .* v[c].
raw_current(ps, g, shape, c) =
    original_deposit!(zeros(eltype(ps.weight), g.n), ps, ps.weight .* ps.v[c], g, shape)
function original_moment(ps, g, shape, component = 0, charge = one(eltype(ps.weight)))
    vals = component == 0 ? ps.weight : ps.weight .* ps.v[component]
    out = zeros(eltype(ps.weight), g.n)
    original_deposit!(out, ps, vals, g, shape)
    out ./= prod(g.dx)
    out .*= charge
    out
end

# Normwise contract: finite exact cells agree to a few ulps of the field scale
# (real range loss still fails); non-finite exact cells must match exactly.
function normwise_match(actual, expected)
    T = eltype(actual)
    scale = maximum((BigFloat(abs(e)) for e in expected if isfinite(e)); init = zero(BigFloat))
    iszero(scale) && return all(iszero, expected) ? all(iszero, actual) :
           all(i -> isequal(actual[i], expected[i]), eachindex(actual, expected))
    tolerance = 8 * BigFloat(eps(T)) * scale
    return all(
        i ->
            isfinite(expected[i]) ? abs(BigFloat(actual[i]) - BigFloat(expected[i])) <= tolerance :
            isequal(actual[i], expected[i]),
        eachindex(actual, expected),
    )
end

function check_exact(ps, g, shape; density = true, momentum = true, current = true)
    before = map(copy, (ps.x..., ps.v..., ps.weight))
    T = eltype(ps.weight)
    if density
        expected = exact_moment(ps, g, shape)
        n = zeros(T, g.n)
        density!(n, ps, g, shape)
        @test normwise_match(n, expected)
        nt = similar(n)
        density_threaded!(nt, ps, g, shape)
        @test normwise_match(nt, expected)
    end
    for scratch in (false, true)
        work = scratch ? fill(T(7), nparticles(ps)) : nothing
        if momentum
            m = ntuple(_ -> zeros(T, g.n), 3)
            momentum!(m, ps, g, shape; work)
            @test all(normwise_match(m[c], exact_moment(ps, g, shape, c)) for c = 1:3)
        end
        if current
            J = ntuple(_ -> zeros(T, g.n), 3)
            current!(J, ps, g, shape; work)
            @test all(normwise_match(J[c], exact_moment(ps, g, shape, c, ps.q)) for c = 1:3)
        end
        if scratch && (momentum || current)
            m2 = ntuple(_ -> zeros(T, g.n), 3)
            momentum!(m2, ps, g, shape)
            work .= T(NaN)
            m3 = ntuple(_ -> zeros(T, g.n), 3)
            momentum!(m3, ps, g, shape; work)
            @test all(isequal(m2[c], m3[c]) for c = 1:3)
        end
    end
    @test all(isequal(a, b) for (a, b) in zip((ps.x..., ps.v..., ps.weight), before))
end

# Uniform particle population: every position, weight and velocity component set.
function moment_particles(D, T, N; q = one(T), x = zero(T), weight = one(T), v = one(T))
    ps = ParticleSet{D,T}(N; q)
    foreach(a -> fill!(a, x), ps.x)
    fill!(ps.weight, weight)
    foreach(a -> fill!(a, v), ps.v)
    return ps
end

# Released ordered arithmetic for public moments and both EM species-current owners.
function check_original_moments(ps, g, shape)
    T = eltype(ps.weight)
    @test isequal(density!(zeros(T, g.n), ps, g, shape), original_moment(ps, g, shape))
    for scratch in (false, true)
        work = scratch ? zeros(T, nparticles(ps)) : nothing
        m = ntuple(_ -> zeros(T, g.n), 3)
        J = map(similar, m)
        momentum!(m, ps, g, shape; work)
        current!(J, ps, g, shape; work)
        @test all(isequal(m[c], original_moment(ps, g, shape, c)) for c = 1:3)
        @test all(isequal(J[c], original_moment(ps, g, shape, c, ps.q)) for c = 1:3)
        if scratch
            work .= T(NaN)
            m4 = ntuple(_ -> zeros(T, g.n), 3)
            momentum!(m4, ps, g, shape; work)
            @test all(isequal(m4[c], m[c]) for c = 1:3)
        end
    end
end

@testset "MOMENT-001 complete finite expressions" begin
    T = Float64
    large, small, largew, smallw = 1e200, 1e-200, 1e300, 1e-300
    for L in (large, small), shape in (NGP(), CIC(), TSC(), FixedMomentShape((0.25, 0.75)))
        g = FourierGrid((2, 2), (L, L))
        ps = ParticleSet{2,T}(3; q = 0.5)
        for d = 1:2
            ps.x[d] .= g.dx[d] .* T[0.0, 0.25, 0.75]
        end
        ps.weight .= (L == large ? largew : smallw) .* T[1, -1, 0.5]
        for c = 1:3
            ps.v[c] .= T[c, -c, 2c]
        end
        check_exact(ps, g, shape)
    end
    # Intermediate volume range loss followed by recovery to normal size.
    for widths in ((large, large, inv(large)), (small, small, inv(small)))
        check_exact(moment_particles(3, T, 1; q = 2.0), FourierGrid((2, 2, 2), 2 .* widths), NGP())
    end
    # Overflowing partial sums, with and without exact signed cancellation.
    for signed in (false, true), shape in (NGP(), CIC(), TSC())
        ps = moment_particles(1, T, 17; q = 0.25, weight = floatmax(T) / 4)
        signed && (ps.weight[9:16] .*= -1)
        ps.weight[17] = 1
        check_exact(ps, FourierGrid((2,), (2e8,)), shape)
    end
    # Weighted velocity overflow before stencil splitting/normalization, over
    # every stored coefficient type.
    for shape in (
        NGP(),
        CIC(),
        TSC(),
        FixedMomentShape((1 // 4, 3 // 4)),
        FixedMomentShape((0, 1)),
        FixedMomentShape((BigFloat(0.25), BigFloat(0.75))),
    )
        ps = moment_particles(2, T, 1; q = 0.125, x = 4.0, weight = floatmax(T) / 2, v = 4.0)
        check_exact(ps, FourierGrid((2, 2), (16.0, 16.0)), shape; density = false)
    end
    # Underflow inside a tensor-product stencil, with ordinary finite volume.
    ps = moment_particles(2, T, 1; q = 2.0, x = 1e-75 * 1e-150, weight = 1e-100, v = 2.0)
    check_exact(ps, FourierGrid((2, 2), (2e-75, 2e-75)), CIC())
    # An underflowing raw product can be rescued by a large finite charge.
    g = FourierGrid((2,), (2.0,))
    check_exact(moment_particles(1, T, 1; q = 1e300, weight = nextfloat(0.0), v = 0.25), g, NGP())
    # Momentum itself can overflow while the current remains finite or zero.
    for q in (1e-200, 0.0)
        check_exact(moment_particles(1, T, 16; q, weight = floatmax(T) / 4), g, NGP())
    end
    # Empty populations remain zero despite unrepresentable cell volumes.
    check_exact(ParticleSet{2,T}(0; q = 0.0), FourierGrid((2, 2), (small, small)), TSC())
    # Predividing the weight is invalid: preserve the finite split result.
    ps = moment_particles(2, T, 1; x = 0.25, weight = floatmax(T) / 2)
    check_exact(ps, FourierGrid((2, 2), (1.0, 1.0)), CIC())
    # Custom Float64 stencil coefficients narrowed into a Float32 accumulator.
    ps = moment_particles(2, Float32, 1; weight = 1.0f-30)
    check_exact(ps, FourierGrid((2, 2), (1.0f-25, 1.0f-25)), FixedMomentShape((1e-30, 1.0 - 1e-30)))
end

# Independent nearest-even rounding cell (never calls the production converter).
function rounding_cell_contains(x::T, exact::Q) where {T<:Union{Float32,Float64}}
    isfinite(x) || return false
    lo, hi = prevfloat(x), nextfloat(x)
    (isfinite(lo) && isfinite(hi)) || return false
    lower = (Q(lo) + Q(x)) / 2
    upper = (Q(x) + Q(hi)) / 2
    even = iseven(reinterpret(T === Float32 ? UInt32 : UInt64, x))
    return (exact > lower || (even && exact == lower)) &&
           (exact < upper || (even && exact == upper))
end

@testset "Integer deposits equal rational sums in $(D)D $T" for D = 1:3, T in (Float32, Float64)
    rng = MersenneTwister(410 + D)
    g = FourierGrid(ntuple(d -> 4 + d, D), ntuple(_ -> T(3) / 7, D))
    ps = ParticleSet{D,T}(40; q = -T(5) / 3)
    for x in ps.x, p in eachindex(x)
        x[p] = p == 1 ? zero(T) : rand(rng, T) * g.L[1]
    end
    # Weights and velocities span the exponent range and include exact cancellation.
    span = exponent(floatmax(T)) - 1
    spread() = ldexp(rand(rng, T) - T(1) / 2, rand(rng, -span:span))
    ps.weight .= [spread() for _ in ps.weight]
    foreach(v -> v .= [spread() for _ in v], ps.v)
    ps.weight[2:4] .= (zero(T), nextfloat(zero(T)), floatmax(T))
    for p = 5:2:15
        foreach(x -> x[p+1] = x[p], ps.x)
        ps.weight[p+1] = -ps.weight[p]
    end
    for shape in (NGP(), CIC(), TSC(), PCS())
        # Nonzero openings check that the deposit accumulates.
        sums = ntuple(_ -> fill(Q(1 // 3), g.n), 4)
        expected = map(copy, sums)
        for p in eachindex(ps.weight)
            axes_stencils = ntuple(D) do d
                H._stencil1d(shape, H._particle_cell_position(ps, g, d, p))
            end
            for offset in CartesianIndices(ntuple(_ -> H.width(shape), D))
                node = ntuple(d -> mod(axes_stencils[d][1] + offset[d] - 1, g.n[d]) + 1, D)
                weight = Q(ps.weight[p]) * prod(d -> Q(axes_stencils[d][2][offset[d]]), 1:D)
                for k = 1:4
                    expected[k][node...] += Q(ps.q) * weight * (k == 1 ? 1 : Q(ps.v[k-1][p]))
                end
            end
        end
        H._deposit_exact_charged_moments!(sums, ps, g, shape, Val(:periodic))
        @test sums == expected
        current = H._exact_moment(ps, (ps.weight, ps.v[2]), g, shape, ps.q)
        @test current == (expected[3] .- 1 // 3) ./ prod(Q, g.dx)
    end
    # The exact gather rounds each weighted field sum once.
    sample(_) = ldexp(rand(rng, T) - T(1) / 2, rand(rng, -9:9))
    fields = ntuple(_ -> map(sample, CartesianIndices(g.n)), 3)
    fields[2] .*= floatmin(T)
    for shape in (CIC(), TSC(), PCS()), p = 1:10
        stencil = ntuple(d -> H._stencil1d(shape, H._particle_cell_position(ps, g, d, p)), D)
        stamp = CartesianIndices(ntuple(_ -> H.width(shape), D))
        gathered = H._gather_vector_stencil(
            index -> map(a -> a[index...], fields),
            stencil,
            g.n,
            stamp,
            T,
            Val(:periodic),
            Val(true),
        )
        for c = 1:3
            total = sum(stamp) do offset
                node = ntuple(d -> mod(stencil[d][1] + offset[d] - 1, g.n[d]) + 1, D)
                Q(fields[c][node...]) * prod(d -> Q(stencil[d][2][offset[d]]), 1:D)
            end
            @test rounding_cell_contains(gathered[c], total)
        end
        # Fields of ordinary size need no exact integers.
        ordinary = (fields[1], fields[3], fields[1])
        quick, resolved = H._gather_vector_stencil_certified(
            index -> map(a -> a[index...], ordinary),
            stencil,
            g.n,
            stamp,
            T,
            Val(:periodic),
        )
        @test resolved && quick == (gathered[1], gathered[3], gathered[1])
    end
    # A sum halfway between two stored values is left to the exact gather.
    halves = ((1, (T(0.5), T(0.5))),)
    tie = (one(T), nextfloat(one(T)))
    @test !last(
        H._gather_vector_stencil_certified(
            index -> ntuple(_ -> tie[index[1]], 3),
            halves,
            (2,),
            CartesianIndices((2,)),
            T,
            Val(:periodic),
        ),
    )
    ps.v[1][1] = T(Inf)
    sums = ntuple(_ -> fill(zero(Q), g.n), 4)
    @test_throws ArgumentError H._deposit_exact_charged_moments!(sums, ps, g, CIC(), Val(:periodic))
    @test all(a -> all(iszero, a), sums)
end

@testset "Charged moments round exact sums once in $(D)D $T" for D = 1:3, T in (Float32, Float64)
    rng = MersenneTwister(77 + D)
    g = FourierGrid(ntuple(d -> 4 + d, D), ntuple(_ -> T(3) / 7, D))
    volume = prod(Q, g.dx)
    ordinary = ParticleSet{D,T}(60; q = -T(5) / 3)
    foreach(x -> x .= g.L[1] .* rand(rng, T, 60), ordinary.x)
    foreach(v -> v .= randn(rng, T, 60), ordinary.v)
    ordinary.weight .= rand(rng, T, 60) .+ T(0.1)
    # Equal markers with opposite velocities leave exact zeros, which the
    # double-double sums cannot certify. Tiny Float64 weights leave the certified range.
    paired, tiny = map(_ -> ParticleSet{D,T}(60; q = -T(5) / 3), 1:2)
    arrays(ps) = (ps.x..., ps.v..., ps.weight)
    for ps in (paired, tiny)
        foreach((a, b) -> a .= b, arrays(ps), arrays(ordinary))
    end
    for a in (paired.x..., paired.weight)
        a[31:60] .= a[1:30]
    end
    foreach(v -> v[31:60] .= .-v[1:30], paired.v)
    tiny.weight .*= T === Float32 ? T(0x1p-60) : T(0x1p-400)
    cases = ((ordinary, false), (paired, true), (tiny, T === Float64))
    for shape in (NGP(), CIC(), TSC(), PCS()), (ps, exact) in cases
        out, sums, reference = (ntuple(_ -> zeros(S, g.n), 4) for S in (T, Q, Q))
        H._deposit_exact_charged_moments!(reference, ps, g, shape, Val(:periodic))
        calls = Ref(0)
        H._charged_moments!(
            _ -> 1,
            out,
            sums,
            [ps],
            g,
            shape,
            Val(:periodic),
            (volume,),
        ) do _, value
            calls[] += 1
            H._from_exact(T, value)
        end
        @test out == map(sum -> H._from_exact.(T, sum ./ volume), reference)
        @test (calls[] > 0) == exact
    end
end

@testset "MOMENT ordinary arithmetic and nonfinite compatibility" begin
    T = Float64
    for D in (1, 3),
        shape in (NGP(), CIC(), TSC(), FixedMomentShape((BigFloat(0.25), BigFloat(0.75)))),
        mode in (:finite, :nanweight, :infweight, :infvelocity, :nancharge)

        g = FourierGrid(ntuple(_ -> 4, D), ntuple(_ -> 2.3, D))
        ps = ParticleSet{D,T}(9; q = 0.7)
        rng = MersenneTwister(43 + D)
        for d = 1:D
            ps.x[d] .= rand(rng, T, 9) .* g.L[d]
        end
        ps.weight .= randn(rng, T, 9)
        for c = 1:3
            ps.v[c] .= randn(rng, T, 9)
        end
        mode === :nanweight && (ps.weight[2] = NaN)
        mode === :infweight && (ps.weight[2] = Inf)
        mode === :infvelocity && (ps.v[2][3] = Inf)
        mode === :nancharge && (ps.q = NaN)
        check_original_moments(ps, g, shape)
    end
end

@testset "Per-species EM current integration and scratch compatibility" begin
    T = Float64
    for D in (1, 3), shape in (NGP(), CIC(), TSC()), extreme in (false, true)
        g = FourierGrid(ntuple(_ -> 4, D), ntuple(_ -> extreme ? 2e8 : 2.3, D))
        es = EMPIC(g, 16; shape)
        ps = ParticleSet{D,T}(16; q = -1.0)
        foreach(d -> fill!(ps.x[d], extreme ? 0.0 : 0.1d), 1:D)
        fill!(ps.weight, extreme ? floatmax(T) / 4 : 0.3)
        foreach(c -> fill!(ps.v[c], c), 1:3)
        # Accumulation adds onto a 0.5 prefill; the non-accumulating result is
        # compared unshifted so a signed zero is not hidden by `+ 0.0`.
        function expected_current(c, oldraw, accumulate)
            e = extreme ? exact_moment(ps, g, shape, c, ps.q) : (ps.q / prod(g.dx)) .* oldraw
            return accumulate ? e .+ 0.5 : e
        end
        scratch = zeros(T, g.n)
        work = zeros(T, 16)
        J = ntuple(_ -> zeros(T, g.n), 3)
        for accumulate in (false, true)
            foreach(a -> fill!(a, 0.5), J)
            H._add_species_current!(J, es, ps, work, scratch, accumulate)
            for c = 1:3
                @test isequal(J[c], expected_current(c, raw_current(ps, g, shape, c), accumulate))
            end
            @test isequal(work, ps.weight .* ps.v[3])
            @test isequal(scratch, raw_current(ps, g, shape, 3))
        end
        D == 1 || continue
        legacy = EMPIC1D(g, 16; shape)
        for accumulate in (false, true)
            fill!(legacy.Jy, 0.5)
            H._add_transverse_Jy!(legacy, ps, work, scratch, accumulate)
            oldraw = raw_current(ps, g, shape, 2)
            @test isequal(legacy.Jy, expected_current(2, oldraw, accumulate))
            @test isequal(scratch, oldraw)
            @test isequal(work, ps.weight .* ps.v[2])
        end
        oldacc = 0.0
        for p = 1:16
            oldacc += ps.weight[p] * ps.v[1][p]
        end
        exactdc = sum(Q(ps.weight[p]) * Q(ps.v[1][p]) for p = 1:16) * Q(ps.q) / Q(g.L[1])
        exactdc = H._from_exact(T, exactdc)
        @test H._species_Jx0(ps, g.L[1]) == (extreme ? exactdc : ps.q * oldacc / g.L[1])
    end
end

@testset "EM q/volume coefficient range is checked before recovery" begin
    T = Float64
    g = FourierGrid((2,), (floatmax(T),))
    ps = moment_particles(1, T, 1; q = -1.0, weight = floatmax(T) / 4)
    @test issubnormal(ps.q / g.dx[1])
    J = ntuple(_ -> zeros(T, g.n), 3)
    scratch, work = zeros(T, g.n), zeros(T, 1)
    H._add_species_current!(J, EMPIC(g, 1; shape = NGP()), ps, work, scratch, false)
    @test all(isequal(J[c], exact_moment(ps, g, NGP(), c, ps.q)) for c = 1:3)
    es1 = EMPIC1D(g, 1; shape = NGP())
    H._add_transverse_Jy!(es1, ps, work, scratch, false)
    @test isequal(es1.Jy, exact_moment(ps, g, NGP(), 2, ps.q))
end

@testset "Independent rounding cells and preserved boundaries" begin
    T = Float64
    # Raw sum overflows, but signed remainder and normalization are finite;
    # the exact fallback does not depend on ambient BigFloat precision.
    g = FourierGrid((2,), (2e8,))
    ps = moment_particles(1, T, 17; q = 0.1, weight = floatmax(T) / 4, v = 0.7)
    ps.weight[9:16] .*= -1
    ps.weight[17] = 1.3
    exact = sum(Q(w) for w in ps.weight) / Q(g.dx[1])
    for bits in (2, 256)
        setprecision(BigFloat, bits) do
            local n
            check_exact(ps, g, NGP())
            n = density!(zeros(T, g.n), ps, g, NGP())
            nt = density_threaded!(similar(n), ps, g, NGP())
            m = ntuple(_ -> similar(n), 3)
            J = map(similar, m)
            momentum!(m, ps, g, NGP())
            current!(J, ps, g, NGP())
            @test rounding_cell_contains(n[1], exact)
            @test rounding_cell_contains(nt[1], exact)
            @test rounding_cell_contains(m[1][1], exact * Q(ps.v[1][1]))
            @test rounding_cell_contains(J[1][1], exact * Q(ps.v[1][1]) * Q(ps.q))
            @test precision(BigFloat) == bits
        end
    end
    # Tensor product vanishes before a tiny volume rescues the density.
    g = FourierGrid((2, 2), (2e-75, 2e-75))
    ps = moment_particles(2, T, 1; x = 1e-75 * 1e-150, weight = 1e-100)
    n = density!(zeros(T, g.n), ps, g, CIC())
    coeffs = ntuple(d -> H._stencil1d(CIC(), H._particle_cell_position(ps, g, d, 1))[2][2], 2)
    exact = Q(1e-100) * Q(coeffs[1]) * Q(coeffs[2]) / prod(Q.(g.dx))
    @test !iszero(exact)
    @test rounding_cell_contains(n[2, 2], exact)
    # The ordinary arithmetic contract deliberately retains in-range cancellation.
    g = FourierGrid((2,), (2.0,))
    ps = moment_particles(1, T, 3)
    ps.weight .= [2.0^precision(T), 1.0, -2.0^precision(T)]
    n = density!(zeros(T, g.n), ps, g, NGP())
    @test n[1] == 0
    @test sum(Q.(ps.weight)) == 1
    # Nonfinite shape operands keep the original propagation behavior.
    for shape in (FixedMomentShape((Inf, 0.0)), FixedMomentShape((NaN, 1.0)))
        @test isequal(density!(n, ps, g, shape), original_moment(ps, g, shape))
    end
end

@testset "Recovered subnormal volume and narrowed storage witnesses" begin
    dx = (1e-160, 1e-160, 1e200)
    @test issubnormal(dx[1] * dx[2])
    g = FourierGrid((2, 2, 2), 2 .* dx)
    n = density!(zeros(g.n), moment_particles(3, Float64, 1), g, NGP())
    @test rounding_cell_contains(n[1, 1, 1], inv(prod(Q.(g.dx))))
    # Float64 coefficient narrowed into Float32: the raw narrowed product is zero.
    g = FourierGrid((2,), (2.0f-15,))
    ps = moment_particles(1, Float32, 1; weight = 1.0f-20)
    shape = FixedMomentShape((1e-30, 1.0))
    @test iszero(Float32(Float64(ps.weight[1]) * shape.coefficients[1]))
    n = density!(zeros(Float32, g.n), ps, g, shape)
    @test rounding_cell_contains(n[1], Q(ps.weight[1]) * Q(shape.coefficients[1]) / Q(g.dx[1]))
end

@testset "Stored BigFloat coefficients survive narrowing and ambient precision" begin
    T = Float64
    # The coefficient is stored at 256 bits. Its raw contribution rounds to
    # zero, but cell normalization rescues a finite nonzero result.
    shape, coefficient = setprecision(BigFloat, 256) do
        c = BigFloat(nextfloat(zero(T))) * (BigFloat(3) / BigFloat(10))
        FixedMomentShape((c, one(c))), Q(c)
    end
    @test iszero(T(shape.coefficients[1]))
    g = FourierGrid((2,), (2e-200,))
    ps = moment_particles(1, T, 1; q = 0.5, v = 2.0)
    expected = coefficient / Q(g.dx[1])
    for bits in (2, 256)
        setprecision(BigFloat, bits) do
            n = density!(zeros(T, g.n), ps, g, shape)
            @test !iszero(n[1])
            @test rounding_cell_contains(n[1], expected)
            density_threaded!(n, ps, g, shape)
            @test rounding_cell_contains(n[1], expected)
            J = ntuple(_ -> zeros(T, g.n), 3)
            current!(J, ps, g, shape)
            @test all(rounding_cell_contains(J[c][1], expected) for c = 1:3)
            @test precision(shape.coefficients[1]) == 256
            @test precision(BigFloat) == bits
        end
    end
end

# Symbolic Real coefficients (π) cannot be converted to Rational; replay must
# not throw there, and the ordinary rounded result is kept without approximation.
struct SymbolicMomentShape <: H.ShapeFunction end
H.width(::SymbolicMomentShape) = 2
H._stencil1d(::SymbolicMomentShape, s) = (floor(Int, s), (π, 1 - π))
@testset "Symbolic Real shape coefficients preserve legacy arithmetic" begin
    @test sum((π, 1 - π)) == 1
    T = Float64
    shape = SymbolicMomentShape()
    for extreme in (false, true)
        g = FourierGrid((2,), (2e8,))
        ps = ParticleSet{1,T}(2; q = -1.0)
        fill!(ps.x[1], 0.0)
        fill!(ps.weight, extreme ? floatmax(T) / 4 : 0.3)
        foreach(c -> fill!(ps.v[c], c), 1:3)
        check_original_moments(ps, g, shape)
        @test isequal(density_threaded!(zeros(T, g.n), ps, g, shape), original_moment(ps, g, shape))
        legacy(c) = (ps.q / prod(g.dx)) .* raw_current(ps, g, shape, c)
        J = ntuple(_ -> zeros(T, g.n), 3)
        work, raw = zeros(T, 2), zeros(T, g.n)
        H._add_species_current!(J, EMPIC(g, 2; shape), ps, work, raw, false)
        @test all(isequal(J[c], legacy(c)) for c = 1:3)
        es1 = EMPIC1D(g, 2; shape)
        H._add_transverse_Jy!(es1, ps, work, raw, false)
        @test isequal(es1.Jy, legacy(2))
    end
end

end
