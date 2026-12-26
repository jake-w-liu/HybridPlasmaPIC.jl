# Particles share their moments among the nodes of a periodic grid and gather fields from them.
# The reference does both with exact fractions of the closed form of each shape.
using HybridPlasmaPIC, Random, Test, Main.TestSupport
include("support/shares.jl")
# The code of this file runs too rarely to be worth optimizing.
Base.Experimental.@compiler_options optimize = 0 compile = min infer = false

const SHAPES = (NGP(), CIC(), TSC(), PCS())
const PAIRS = ((1, 1), (2, 2), (3, 3), (1, 2), (1, 3), (2, 3))
# The sides of the cells are powers of two, so that the place in a cell is exact.
const GRIDS = (
    FourierGrid((2,), (1.0,)),
    FourierGrid((5, 3), (2.5f0, 0.75f0)),
    FourierGrid((3, 2, 4), (0.75, 4.0, 2.0)),
)

"Ions inside and outside of the box, at a node, half way between two nodes and far away."
function gas(g::FourierGrid{D,T}) where {D,T}
    rng, ps = Xoshiro(D), ParticleSet{D,T}(16; q = -3, m = 5)
    foreach(ps.x, g.L, g.dx) do x, L, dx
        x .= L .* rand(rng, -1024:2048, 16) ./ 1024
        x[1:5] .= (0, L, -dx / 2, dx / 2, 1e20)
    end
    foreach(v -> randn!(rng, v), ps.v)
    ps.weight .= rand(rng, T, 16) .+ T(0.5)
    return ps
end
blank(g::FourierGrid{D,T}) where {D,T} = fill(T(NaN), g.n)
blanks(g, count) = ntuple(_ -> blank(g), count)

# Largest error of the sums W * v, as a part of the allowed one.
function miss(out, W, v, scale = W * abs.(v))
    unit = 64 * Q(eps(eltype(out)))
    return maximum(map(Q.(vec(out)), W * v, scale) do actual, expected, size
        actual == expected ? 0.0 : Float64(abs(actual - expected) / (unit * size))
    end)
end

const CASES = vec(collect(Iterators.product(GRIDS, SHAPES)))
@testset "Every node gets its share, $shape in $(length(g.n)) dimensions" for (g, shape) in CASES
    ps = gas(g)
    T, W, volume = eltype(ps.weight), shares(shape, ps, g), prod(Q, g.dx)
    w, v = Q.(ps.weight) ./ volume, map(a -> Q.(a), ps.v)
    values, field = randn(Xoshiro(7), T, 16), ntuple(c -> randn(Xoshiro(c), T, g.n), 3)
    for deposit! in (deposit_scalar!, deposit_scalar_threaded!)
        out = blank(g)
        @test deposit!(out, ps, values, g, shape) === out
        @test miss(out, W, Q.(values)) <= 1
    end
    for operation! in (density!, density_threaded!)
        out = blank(g)
        @test operation!(out, ps, g, shape) === out
        @test miss(out, W, w) <= 1
    end
    momentum, current = momentum!(blanks(g, 3), ps, g, shape), current!(blanks(g, 3), ps, g, shape)
    @test all(<=(1), map((a, v) -> miss(a, W, w .* v), momentum, v))
    @test all(<=(1), map((a, v) -> miss(a, W, -3 .* w .* v), current, v))
    out = gather_scalar!(similar(values), field[1], ps, g, shape)
    @test miss(out, W', vec(Q.(field[1]))) <= 1
    out = gather_vector!(map(similar, ps.v), field, ps, g, shape)
    @test all(<=(1), map((a, f) -> miss(a, W', vec(Q.(f))), out, field))

    # The floor lies between the densities of the nodes. Below it, the mean velocity is the
    # momentum divided by the floor.
    least = T(sum(w) / length(field[1]))
    density, moments = blank(g), blanks(g, 3)
    options = (; nfloor = least, nbuf = density, mom = moments)
    pressure = pressure_tensor!(blanks(g, 6), ps, g, shape; options...)
    @test isequal(moments, momentum)
    @test isequal(density, density!(blank(g), ps, g, shape))
    n = max.(W * w, Q(least))
    for (P, (i, j)) in zip(pressure, PAIRS)
        second = w .* v[i] .* v[j]
        expected = 5 .* (W * second .- (W * (w .* v[i])) .* (W * (w .* v[j])) ./ n)
        size = 5 .* (W * (w .* (v[i] .^ 2 .+ v[j] .^ 2)))
        @test miss(P, 1, expected, size) <= 1
    end
    parts = temperature_components(pressure, density; nfloor = least)
    @test parts == map(P -> P ./ max.(density, least), pressure[1:3])
end

# Arrays whose indices do not start at one.
struct Shifted{T} <: AbstractVector{T}
    data::Vector{T}
end
Base.size(a::Shifted) = size(a.data)
Base.axes(a::Shifted) = (-3:(length(a.data)-4),)
Base.getindex(a::Shifted, i::Int) = a.data[i+4]
Base.setindex!(a::Shifted, value, i::Int) = (a.data[i+4] = value)

@testset "Values belong to the particles in their order, whatever their indices" begin
    g = first(GRIDS)
    ps, field = gas(g), ntuple(c -> [c, c^2 + 0.5], 3)
    values = randn(Xoshiro(1), 16)
    for deposit! in (deposit_scalar!, deposit_scalar_threaded!)
        plain = deposit!(blank(g), ps, values, g, CIC())
        @test deposit!(blank(g), ps, Shifted(values), g, CIC()) == plain
    end
    plain = gather_scalar!(similar(values), field[1], ps, g, CIC())
    @test gather_scalar!(Shifted(similar(values)), field[1], ps, g, CIC()).data == plain
    plain = gather_vector!(map(similar, ps.v), field, ps, g, CIC())
    moved = gather_vector!(map(v -> Shifted(similar(v)), ps.v), field, ps, g, CIC())
    @test map(a -> a.data, moved) == plain
end

@testset "A few or no particles" begin
    g = GRIDS[2]
    for count in (0, 1)
        ps = ParticleSet{2,Float32}(count)
        foreach(x -> fill!(x, 0), ps.x)
        for operation! in (density!, density_threaded!)
            @test sum(operation!(blank(g), ps, g, TSC())) == count / prod(g.dx)
        end
    end
end

@testset "The deposit and the gather need no memory" begin
    g = GRIDS[3]
    ps = gas(g)
    values, field = similar(ps.weight), blanks(g, 3)
    @test allocations(deposit_scalar!, field[1], ps, ps.weight, g, PCS()) == 0
    @test allocations(gather_scalar!, values, field[1], ps, g, PCS()) == 0
    @test allocations(gather_vector!, map(similar, ps.v), field, ps, g, PCS()) == 0
end

@testset "A tiny PCS corner weight can still give a normal force in $T" for (T, k, m, p) in (
    (Float32, -16, 60, 92),
    (Float64, -119, 200, 890),
)
    n = (5, 5, 5)
    g = FourierGrid(n, T.(n))
    ps = ParticleSet{3,T}(1)
    offset = T(2.0^k)
    foreach(x -> fill!(x, offset), ps.x)
    ps.weight[1] = T(2.0^m)
    # The node at (2,2,2) receives only the outer cubic term on every axis.
    corner = (Q(offset)^3 / 6)^3
    @test iszero(T(corner))
    field = ntuple(_ -> zeros(T, n), 3)
    strengths = T[2.0^p, -2.0^p, 1]
    for c = 1:3
        field[c][3, 3, 3] = strengths[c]
    end
    vector = gather_vector!(map(similar, ps.v), field, ps, g, PCS())
    grid = deposit_scalar!(zeros(T, n), ps, ps.weight, g, PCS())
    for c = 1:3
        scalar = gather_scalar!(similar(ps.weight), field[c], ps, g, PCS())
        @test vector[c] == scalar
        expected = T(Q(strengths[c]) * corner)
        if c == 3
            @test iszero(expected) && iszero(only(scalar))
        else
            @test only(scalar) ≈ expected rtol = 6eps(T)
            @test ps.weight[1] * only(scalar) ≈ grid[3, 3, 3] * strengths[c] rtol = 6eps(T)
        end
    end
end

@testset "Refused arrays stay as they are" begin
    g = FourierGrid((3, 2), (3.0, 1.0))
    ps = ParticleSet{2,Float64}(6)
    foreach(x -> fill!(x, 0.25), ps.x)
    lost = ParticleSet{2,Float64}(6)
    foreach(x -> x .= [zeros(5); Inf], lost.x)
    node(a) = reshape(a, g.n)
    out, values, short = fill(7.0, g.n), fill(8.0, 6), fill(9.0, 5)
    field, bad = ntuple(_ -> ones(g.n), 3), ones(2, 3)
    particles = ntuple(_ -> fill(6.0, 6), 3)
    resized = deepcopy(ps)
    resize!(resized.x[2], 5)
    refused = (
        "vals length" => () -> deposit_scalar!(out, ps, short, g, CIC()),
        "out size (2, 3) does not match" => () -> deposit_scalar!(bad, ps, values, g, CIC()),
        "x[1][6] must be finite" => () -> deposit_scalar!(out, lost, values, g, CIC()),
        "out length" => () -> gather_scalar!(short, out, ps, g, CIC()),
        "field size (2, 3) does not match" => () -> gather_scalar!(values, bad, ps, g, CIC()),
        "x[1][6] must be finite" => () -> gather_scalar!(values, out, lost, g, CIC()),
        "out[2] length" => () -> gather_vector!((values, short, values), field, ps, g, CIC()),
        "field[3] size (2, 3)" =>
            () -> gather_vector!(particles, (field[1], field[2], bad), ps, g, CIC()),
        "x[1][6] must be finite" => () -> gather_vector!(particles, field, lost, g, CIC()),
        "must not alias the grid field" => () -> gather_scalar!(vec(out), out, ps, g, CIC()),
        "must not alias particle positions" =>
            () -> gather_scalar!(view(ps.x[2], 6:-1:1), out, ps, g, CIC()),
        "must not alias the grid field" =>
            () -> gather_vector!((values, vec(field[3]), particles[3]), field, ps, g, CIC()),
        "outputs must not overlap" =>
            () -> gather_vector!((values, particles[2], values), field, ps, g, CIC()),
        "distinct and stable" =>
            () -> gather_scalar!(view(values, [1, 2, 3, 4, 5, 1]), out, ps, g, CIC()),
        "one-based axes" => () -> deposit_scalar!(out, resized, values, g, CIC()),
        "one-based axes" => () -> deposit_scalar_threaded!(out, resized, values, g, CIC()),
        "one-based axes" => () -> gather_scalar!(values, out, resized, g, CIC()),
        "one-based axes" => () -> gather_vector!(particles, field, resized, g, CIC()),
        "vals length" => () -> deposit_scalar_threaded!(out, ps, short, g, CIC()),
        "out size (2, 3) does not match" => () -> density!(bad, ps, g, CIC()),
        "out size (2, 3) does not match" => () -> density_threaded!(bad, ps, g, CIC()),
        "output must not alias" => () -> deposit_scalar!(out, ps, vec(out), g, CIC()),
        "output must not alias" => () -> density!(node(ps.x[2]), ps, g, CIC()),
        "output must not alias" => () -> density!(node(ps.v[3]), ps, g, CIC()),
        "output must not alias" => () -> density_threaded!(node(ps.weight), ps, g, CIC()),
    )
    arrays = (ps, lost, out, values, short, field, bad, particles)
    before = contents(arrays...)
    check_inputs(refused...)
    @test isempty(differences(contents(arrays...), before))
end
