# Moments whose numbers leave the ordinary range, and the exact moments of the coupled models.
using HybridPlasmaPIC, Random, Test, Main.TestSupport
include("support/shares.jl")
# The code of this file runs too rarely to be worth optimizing.
Base.Experimental.@compiler_options optimize = 0 compile = min infer = false

"Ions at the fraction `x` of a cell behind a node, with the same velocity `v * (1, -1, 1/2)`."
function cloud(weight::Vector{T}, dx; x = 1 / 4, v = 1, q = 1, m = 1) where {T}
    ps = ParticleSet{length(dx),T}(length(weight); q, m)
    foreach((places, d) -> fill!(places, x * d), ps.x, dx)
    foreach((a, c) -> fill!(a, v * c), ps.v, (1, -1, 1 / 2))
    ps.weight .= weight
    return ps, FourierGrid(map(_ -> 2, dx), T.(2 .* dx))
end

# Errors in units of the allowed one, which is half the distance between two numbers. A value
# above the range gives infinity.
function roundings(out::Array{T}, exact) where {T}
    return map(vec(out), exact) do x, e
        abs(e) > floatmax(T) && return x == copysign(T(Inf), e) ? 0.0 : Inf
        isfinite(x) || return Inf
        return Float64(abs(Q(x) - e) / max(abs(e) * Q(eps(T)) / 2, Q(nextfloat(zero(T))) / 2))
    end
end

const HUGE, TINY = 1e200, 1e-200
const QUARTER = floatmax() / 4
const EXTREMES = (
    ("the volume overflows", 1e300 .* [1, -1, 0.5], (HUGE, HUGE), (; q = 0.5)),
    ("the volume underflows", 1e-300 .* [1, -1, 0.5], (TINY, TINY), (; q = 0.5)),
    ("a part of the volume overflows", [1.0], (HUGE, HUGE, TINY), (;)),
    ("a part of the volume is subnormal", [1.0], (1e-160, 1e-160, HUGE), (;)),
    ("a part of a sum overflows", [fill(QUARTER, 8); fill(-QUARTER, 8); 1], (1e8,), (; v = 2)),
    ("weight times velocity overflows", [2QUARTER], (8.0, 8.0), (; v = 4, q = 1 / 8)),
    ("a share underflows", [0x1p-330], (0x1p-250, 0x1p-250), (; x = 0x1p-500)),
    ("only the current is large enough", [nextfloat(0.0)], (1.0,), (; v = 1 / 4, q = 1e300)),
    ("only the momentum overflows", fill(QUARTER, 16), (1.0,), (; q = TINY)),
    ("the ions have no charge", fill(QUARTER, 16), (1.0,), (; q = 0)),
)
@testset "Moments are rounded once if $name" for (name, weight, dx, options) in EXTREMES,
    shape in (CIC(), TSC())

    ps, g = cloud(weight, dx; options...)
    blank() = fill(NaN, g.n)
    n = shares(shape, ps, g) * Q.(ps.weight) ./ prod(Q, dx)
    velocity = map(v -> Q(v[1]), ps.v)
    @test all(<=(1), roundings(density!(blank(), ps, g, shape), n))
    @test all(<=(1), roundings(density_threaded!(blank(), ps, g, shape), n))
    for (operation!, factor) in ((momentum!, 1), (current!, Q(ps.q)))
        out = operation!(ntuple(_ -> blank(), 3), ps, g, shape; work = similar(weight))
        @test all(<=(1), stack(map((a, v) -> roundings(a, factor * v * n), out, velocity)))
    end
end

# A user can add a shape with two nodes and any coefficients.
struct Fixed{A,B} <: ShapeFunction
    left::A
    right::B
end
H.width(::Fixed) = 2
H._stencil1d(shape::Fixed, s) = (floor(Int, s), (shape.left, shape.right))

@testset "A shape may have coefficients of any real type" begin
    # The part 1.5e-324 is less than the smallest number, but the density is not.
    small = setprecision(() -> BigFloat(nextfloat(0.0)) * 3 / 10, BigFloat, 256)
    cases = (
        (Fixed(1 // 4, 3 // 4), [2QUARTER], 4.0),
        (Fixed(0, 1), [2QUARTER], 4.0),
        (Fixed(small, 1), [1.0], TINY),
        (Fixed(1e-30, 1.0), [1.0f-20], 1.0f-15),
    )
    for (shape, weight, dx) in cases, bits in (2, 256)
        ps, g = cloud(weight, (dx,); v = 4)
        exact = [Q(shape.left), Q(shape.right)] .* Q(weight[1]) ./ Q(dx)
        setprecision(BigFloat, bits) do
            for operation! in (density!, density_threaded!)
                @test all(<=(1), roundings(operation!(similar(weight, 2), ps, g, shape), exact))
            end
            out = momentum!(ntuple(_ -> similar(weight, 2), 3), ps, g, shape)
            @test all(<=(1), roundings(out[1], 4 * exact))
        end
    end
    # An irrational coefficient has no exact fraction, so an overflow remains.
    shape = Fixed(π, 1 - π)
    ps, g = cloud([0.5], (2.0,))
    @test density!(zeros(2), ps, g, shape) ≈ [π, 1 - π] ./ 4 rtol = 4eps()
    ps, g = cloud(fill(QUARTER, 4), (1e9,))
    @test density!(zeros(2), ps, g, shape) == [Inf, -Inf]
    ps, g = cloud([0.5], (2.0,))
    @test density!(zeros(2), ps, g, Fixed(Inf, 1)) == [Inf, 0.25]
end

@testset "A number that is not finite stays in its node" begin
    ps, g = cloud([1.0, 1.0], (0.5,))
    ps.x[1][2] = 0.5
    ps.weight[2], ps.v[1][1] = NaN, Inf
    @test isequal(density!(zeros(2), ps, g, NGP()), [2, NaN])
    out = momentum!(ntuple(_ -> zeros(2), 3), ps, g, NGP())
    @test isequal(out, ([Inf, NaN], [-2, NaN], [1, NaN]))
end

@testset "Pressure outside the range of its parts" begin
    # Two ions with opposite velocities in the frame of their mean velocity.
    function pair(w, drift, spread; options...)
        ions, grid = cloud([w, w], (0.5,); options...)
        foreach(v -> v .= [drift + spread, drift - spread], ions.v)
        return ions, grid
    end
    # A fast drift, a pressure that only the mass brings back into the range, velocities whose
    # difference overflows, and a weight that is not positive.
    for (allowed, w, drift, spread, m) in (
        (4, 1.0f0, 4096.0f0, 1.0f0, 1),
        (1, 1.0, 0.0, HUGE, 1e-150),
        (1, 1e-100, 0.0, TINY, 1e300),
        (4, 0x1p-1030, 0.0, floatmax(), 1),
    )
        ps, g = pair(w, drift, spread; m)
        W = shares(CIC(), ps, g)
        expected = Q(ps.m) .* (W * fill(Q(w) * Q(spread)^2, 2)) ./ Q(g.dx[1])
        P = pressure_tensor!(ntuple(_ -> zeros(typeof(w), 2), 6), ps, g, CIC())
        @test all(<=(allowed), stack(map(p -> roundings(p, expected), P)))
    end
    # Negative weights can represent a correction of a distribution.
    ps, _ = pair(1.0, 0.0, 2.0)
    ps.weight[2] = -0.25
    g = FourierGrid((3,), (1.5,))
    # Before the division by dx the density is 3/4, the momentum 5/2 and the second moment 3.
    for work in (nothing, zeros(2))
        P = pressure_tensor!(ntuple(_ -> zeros(3), 6), ps, g, NGP(); work, nfloor = 1e-3)
        @test all(p -> isapprox(p, [2 * (3 - 2.5^2 / 0.75), 0, 0]; rtol = 8eps()), P)
    end
end

@testset "The moments of all species are rounded once, $T" for T in (Float32, Float64)
    g, volume = FourierGrid((5, 3), (T(5) / 2, T(3) / 4)), Q(1 // 8)
    rng, count = Xoshiro(3), 40
    ordinary = ParticleSet{2,T}(count; q = -T(5) / 3)
    # With places at eighths of a cell the shares are exact numbers.
    foreach((x, dx) -> x .= dx .* rand(rng, -8:40, count) ./ 8, ordinary.x, g.dx)
    foreach(v -> randn!(rng, v), ordinary.v)
    ordinary.weight .= rand(rng, T, count) .+ T(0.1)
    # Pairs with opposite velocities leave sums that are exactly zero, and very light ions leave
    # the range of the fast sums. Both need the exact integers.
    paired, light = deepcopy(ordinary), deepcopy(ordinary)
    foreach(a -> a[21:40] .= a[1:20], (paired.x..., paired.weight))
    foreach(v -> v[21:40] .= .-v[1:20], paired.v)
    light.weight .*= T === Float32 ? 1.0f-20 : 1e-120
    moments(species, shape) =
        map(0:3) do c
            sum(species) do ps
                factors = c == 0 ? ones(Q, count) : Q.(ps.v[c])
                shares(shape, ps, g) * (Q(ps.q) .* Q.(ps.weight) .* factors)
            end
        end
    cases = (
        ([ordinary], false),
        ([ordinary, paired], false),
        ([paired], true),
        ([light], T === Float64),
    )
    for shape in (NGP(), CIC(), TSC()), (species, exact) in cases
        out, sums, calls = ntuple(_ -> zeros(T, g.n), 4), ntuple(_ -> zeros(Q, g.n), 4), Ref(0)
        periodic, fixed = Val(:periodic), _ -> 1
        H._charged_moments!(fixed, out, sums, species, g, shape, periodic, (volume,)) do _, value
            calls[] += 1
            return H._from_exact(T, value)
        end
        expected = moments(species, shape)
        @test all(<=(1), stack(map((a, e) -> roundings(a, e ./ volume), out, expected)))
        @test (calls[] > 0) == exact
        # The exact sums themselves are added to what is there.
        opening = ntuple(_ -> fill(Q(1 // 3), g.n), 4)
        foreach(ps -> H._deposit_exact_charged_moments!(opening, ps, g, shape, periodic), species)
        @test [vec(a) .- 1 // 3 for a in opening] == expected
    end
    ordinary.v[2][3] = Inf
    sums = ntuple(_ -> zeros(Q, g.n), 4)
    refused() = H._deposit_exact_charged_moments!(sums, ordinary, g, CIC(), Val(:periodic))
    @test_throws "exact dyadic arithmetic requires finite values" refused()
    @test all(a -> all(iszero, a), sums)
end

@testset "A complete gather rounds each component once in $T" for T in (Float32, Float64)
    g, rng = FourierGrid((5, 3), (T(5) / 2, T(3) / 4)), Xoshiro(4)
    ps = ParticleSet{2,T}(12)
    foreach((x, dx) -> x .= dx .* rand(rng, -8:40, 12) ./ 8, ps.x, g.dx)
    # In Float64 the second field needs exact integers.
    fields = ntuple(c -> randn(rng, T, g.n) .* (c == 2 ? 8floatmin(T) : one(T)), 3)
    function gather(at, stencil, n, exact)
        stamp = CartesianIndices(map(axis -> length(axis[2]), stencil))
        arguments = (at, stencil, n, stamp, T, Val(:periodic))
        return exact ? H._gather_vector_stencil(arguments..., Val(true)) :
               H._gather_vector_stencil_certified(arguments...)
    end
    # The certificate refuses a sum half way between two numbers, which few places produce.
    refused = 0
    for shape in (NGP(), CIC(), TSC())
        W = shares(shape, ps, g)
        for p = 1:12
            places = map((x, L, dx) -> mod(x[p], L) / dx, ps.x, g.L, g.dx)
            stencil = map(s -> H._stencil1d(shape, s), places)
            at(node) = map(f -> f[node...], fields)
            actual = [gather(at, stencil, g.n, true)...]
            @test all(<=(1), roundings(actual, [sum(W[:, p] .* vec(Q.(f))) for f in fields]))
            ordinary(node) = map(c -> fields[c][node...], (1, 3, 1))
            quick, certain = gather(ordinary, stencil, g.n, false)
            certain ? (@test quick == Tuple(actual[[1, 3, 1]])) : (refused += 1)
        end
    end
    @test refused <= 9
    # The exact sum then rounds to the even number.
    half, numbers = ((0, (T(1 / 2), T(1 / 2))),), (one(T), nextfloat(one(T)))
    tie(node) = ntuple(_ -> numbers[node[1]], 3)
    @test !last(gather(tie, half, (2,), false))
    @test gather(tie, half, (2,), true) == (1, 1, 1)
    large(node) = (floatmax(T), zero(T), zero(T))
    @test_throws "exceeds its materialized field range" gather(large, ((0, (T(2),)),), (2,), true)
end

@testset "Refused moments leave all arrays as they are" begin
    g = FourierGrid((3, 2), (3.0, 1.0))
    function ion()
        ions = ParticleSet{2,Float64}(6)
        foreach(x -> fill!(x, 0.25), ions.x)
        return ions
    end
    ps, other, lost, cut = ion(), ion(), ion(), ion()
    lost.x[2][6] = NaN
    pop!(cut.v[3])
    node(a) = reshape(a, g.n)
    grid(value) = fill(Float64(value), g.n)
    m, P, bad, work = ntuple(grid, 3), ntuple(grid, 6), ones(2, 3), fill(9.0, 6)
    f = H.HybridFields{2,Float64}(g.n)
    all_species(species = [ps, other]; options...) =
        () -> H.compute_moments_multi!(f, species, g, CIC(), 1; options...)
    one_species(out = m, ps = ps; options...) = () -> momentum!(out, ps, g, CIC(); options...)
    grids = "moment grid output and scratch buffers must not alias"
    particles = "moment grid buffers must not alias particle storage"
    refused = (
        "moment buffer 2 size (2, 3) does not match" => one_species((m[1], bad, m[3])),
        grids => one_species((m[1], m[2], m[1])),
        particles => one_species((m[1], m[2], node(ps.v[1]))),
        "work length 5 must equal particle count 6" => one_species(; work = work[1:5]),
        "work must not alias grid output" => one_species(; work = vec(m[2])),
        "work must not alias particle storage" => one_species(; work = ps.weight),
        "x[2][6] must be finite" => one_species(m, lost),
        "moment particle arrays must have length 6" => one_species(m, cut),
        grids => () -> current!((m[1], m[1], m[2]), ps, g, CIC()),
        "moment works must be a tuple or vector" => all_species(; works = 1),
        "works length 1 must equal species count 2" => all_species(; works = [work]),
        "moment work must be an AbstractVector{Float64}" =>
            all_species(; works = Any[work, ones(6, 1)]),
        "work must not alias particle storage" => all_species(; works = [other.v[2], work]),
        particles => all_species(; ntmp = node(other.weight)),
        grids => all_species(; ntmp = f.n),
        "x[2][6] must be finite" => all_species([ps, lost]),
        grids => () -> pressure_tensor!(P, ps, g, CIC(); nbuf = P[6]),
        particles => () -> pressure_tensor!(P, ps, g, CIC(); mom = (m[1], m[2], node(ps.x[1]))),
        "nfloor must be finite and positive" =>
            () -> pressure_tensor!(P, ps, g, CIC(); nfloor = 0),
        "nfloor must be finite and positive" =>
            () -> temperature_components(P, m[1]; nfloor = Inf),
    )
    arrays = (ps, other, lost, cut, m, P, bad, work, f)
    before = contents(arrays...)
    check_inputs(refused...)
    @test isempty(differences(contents(arrays...), before))
end

@testset "Dense visit counters preserve the exact replay decision" begin
    cap = Int32(1) << 22
    g = FourierGrid((2,), (2.0f0,))
    ps = ParticleSet{1,Float32}(2048)
    visits = H._signed_sum_visits(g, PCS(), [ps])
    @test eltype(visits) == Int32
    @test H._signed_visit_next(cap - Int32(1)) === cap
    @test H._signed_visit_next(cap) === cap
    for T in (Float16, Float32)
        @test H._signed_sum_unresolved(one(T), one(T), Int(cap))
        @test H._signed_sum_unresolved(one(T), one(T), Int(cap) + 1)
    end
    @test H._signed_visit_next(Int64(cap)) == cap + 1
end

@testset "Small signed sources at a common position" begin
    for T in (Float32, Float64), D = 1:3
        large = ldexp(one(T), precision(T))
        spacing = ntuple(_ -> one(T), D)
        electrons, g = cloud(T[large, 1, 1], spacing; q = -1)
        ions = first(cloud(T[1, 1, large], spacing))
        single = first(cloud(T[1], spacing))
        rho = zeros(T, g.n)
        density = similar(rho)
        for shape in (NGP(), CIC(), TSC(), PCS()), sign in (-one(T), one(T))
            ions.weight[1] = one(T)
            H._charge_density_sum!(rho, density, [electrons, ions], g, shape; sign)
            @test iszero(rho)
            # Lose just one marker. The other two clouds cancel exactly.
            # The mesh has only two cells in each direction, so the wider
            # splines can contribute repeatedly to the same wrapped site.
            ions.weight[1] = zero(T)
            reference = density!(similar(rho), single, g, shape)
            for species in ([electrons, ions], [ions, electrons])
                H._charge_density_sum!(rho, density, species, g, shape; sign)
                @test isapprox(rho, -sign .* reference; rtol = 8eps(T), atol = 0)
                @test isequal(density, density!(similar(rho), last(species), g, shape))
            end
        end
        # An apparently exact zero can also hide a nonzero background
        # residual. The sole occupied NGP site holds two excess electrons.
        H._charge_density_sum!(rho, density, [electrons], g, NGP(); background = large)
        @test first(rho) == -2
        @test all(==(large), rho[2:end])
    end
end

@testset "Successive partial cancellations of charge, $T" for T in (Float32, Float64)
    p = precision(T)
    a, b, c = ldexp.(one(T), (p, round(Int, 2p / 3), round(Int, p / 3)))
    for D = 1:3
        spacing = ntuple(_ -> one(T), D)
        # All clouds coincide. The unit weight rounds away next to a.
        # Each subtraction removes about a third of a significand.
        firstrow, g = cloud(T[a, 1], spacing)
        second = first(cloud(T[(a-b)/2], spacing; q = -2))
        third = first(cloud(T[b-c], spacing; q = -1))
        fourth = first(cloud(T[c+1], spacing; q = -1))
        species = [firstrow, second, third, fourth]
        rho = zeros(T, g.n)
        density = similar(rho)
        H._charge_density_sum!(rho, density, species, g, NGP(); cancellation = false)
        @test first(rho) == -1
        for shape in (NGP(), CIC(), TSC(), PCS()), sign in (-one(T), one(T))
            fourth.weight[1] = c + 1
            H._charge_density_sum!(rho, density, species, g, shape; sign)
            @test iszero(rho)
            fourth.weight[1] = c
            reference = sign .* T.(only(eachcol(shares(shape, fourth, g))))
            for rows in (species, reverse(species))
                H._charge_density_sum!(rho, density, rows, g, shape; sign)
                @test isapprox(vec(rho), reference; rtol = 8eps(T), atol = 0)
                @test isequal(density, density!(similar(rho), last(rows), g, shape))
            end
        end
    end
    # The uniform background can also supply the first large term.
    middle = ldexp(one(T), div(p, 2) + 2)
    e, g = cloud(T[a-middle, 1/4], (one(T),); q = -1)
    f = first(cloud(T[middle-16], (one(T),); q = -1))
    rho = zeros(T, g.n)
    H._charge_density_sum!(rho, similar(rho), [e, f], g, NGP(); background = a)
    @test rho == T[15.75, a]
    # This residual exceeds the threshold for any single partial sum
    # but falls below the threshold for the absolute contributions.
    residual = round(T(1.5) * sqrt(eps(T)) * a)
    positive = first(cloud(T[a, 1], (one(T),)))
    e.weight .= (a / 2, 0)
    f.weight[1] = a / 2 - residual
    H._charge_density_sum!(rho, similar(rho), [positive, e, f], g, NGP())
    @test rho == T[residual+1, 0]
end

@testset "Reused stencil multipliers retain every component on short axes" begin
    ps, g = cloud([1.0, nextfloat(1.0)], (1.0, 1.0, 1.0); q = -1, x = 0.39)
    for d = 1:3
        ps.x[d][2] = 1 + d / 7
        ps.v[d][2] = -d / 13
    end
    output = ntuple(_ -> fill(Q(0), g.n), 4)
    H._deposit_exact_charged_moments!(output, ps, g, CIC(), Val(:periodic))
    # For CIC use the actual two represented weights, including the
    # rounded subtraction on either side of the periodic seam.
    reference = ntuple(_ -> fill(Q(0), g.n), 4)
    for p = 1:2
        values = (1.0, (v[p] for v in ps.v)...)
        for I in CartesianIndices(g.n)
            w = Q(ps.q) * Q(ps.weight[p])
            for d = 1:3
                x = ps.x[d][p]
                fraction = x - floor(x)
                w *= Q(I[d] == floor(Int, x) + 1 ? 1 - fraction : fraction)
            end
            for c = 1:4
                reference[c][I] += w * Q(values[c])
            end
        end
    end
    @test output == reference
end
