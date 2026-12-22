# Meridian meshes of the solid torus and the weights that couple particles to them.
using HybridPlasmaPIC, Random, Test, Main.TestSupport
const H = HybridPlasmaPIC
# The code of this file runs too rarely to be worth optimizing.
Base.Experimental.@compiler_options optimize = 0 compile = min infer = false
include("../models/support/toroidal_solid.jl")

const Q = Rational{BigInt}
const T0 = toroidal_solid_topology(BOX)
const VERTICES = [(Float64(3 + x), Float64(z)) for (x, z) in T0.meridian]
square(; vertices = VERTICES, triangles = T0.triangles, R0 = 3, options...) =
    ToroidalSolidGrid(vertices, triangles; R0, options...)

@testset "Vertices, triangles and volumes in $T" for T in (Float32, Float64)
    mesh = ToroidalSolidGrid((2, 8); R0 = 3, a = 1, Z0 = 1 / 2, T)
    t = toroidal_solid_topology(mesh)
    @test gridsize(mesh) == (17,)
    @test (t.free, t.wall, length(t.triangles)) == (1:9, 10:17, 24)
    rings = [r .* (cospi(j / 4), sinpi(j / 4)) for r in (1 / 2, 1) for j = 0:7]
    places = [(0.0, 0.0); rings]
    @test all(maximum(abs, Float64.(a) .- b) <= eps(T) for (a, b) in zip(t.meridian, places))
    # The octagon has the area 4*sin(pi/4) and its centroid at R = 3.
    @test Float64(sum(t.volume)) ≈ 24pi * sinpi(1 / 4) rtol = 4eps(T)
    # A vertex volume is the integral of its linear function, so sums over the vertices give
    # the integrals of 1, x and z over the box.
    box = toroidal_solid_topology(square(; T))
    @test Float64(sum(box.volume)) ≈ 24pi rtol = 2eps(T)
    @test Float64(sum(box.volume .* first.(box.meridian))) ≈ 8pi / 3 rtol = 2eps(T)
    @test sum(box.volume .* last.(box.meridian)) == 0

    p = ParticleSet{3,T}(50; q = 2, m = 1)
    p.id .= 100 .+ (1:50)
    velocity = (1 / 2, -1 / 4, 1)
    options = (; number_density = 3, velocity, toroidal_samples = 2)
    @test load_toroidal_solid_cold!(p, mesh; options...) === p
    @test p.x[3] == repeat([1 / 4, 3 / 4]; inner = 25)
    @test all(d -> all(==(velocity[d]), p.v[d]), 1:3)
    @test p.id == 100 .+ (1:50)
    # The load gives every vertex the charge of a uniform density, up to a few roundings.
    charge = toroidal_solid_charge(mesh, p)
    @test maximum(abs, charge ./ (6 .* t.volume) .- 1) <= 4eps(T)
    points = [T.((0.3, -0.2, turn)) for turn in (0, 1 / 8, 0.7)]
    for (x, z, turn) in points
        expected = ((3 + x) * cospi(2turn), (3 + x) * sinpi(2turn), z + 1 / 2)
        found = to_cartesian(mesh, (x, z, turn))
        @test found isa NTuple{3,T}
        @test maximum(abs, found .- expected) <= 8eps(T)
    end
end

@testset "An import may number and orient its triangles freely" begin
    rng, mesh = Xoshiro(1), disk((3, 7))
    t = toroidal_solid_topology(mesh)
    n = length(t.meridian)
    vertices = reverse([(Float64(3 + x), Float64(z)) for (x, z) in t.meridian])
    clockwise = [(n + 1 - a, n + 1 - c, n + 1 - b) for (a, b, c) in t.triangles]
    copied = ToroidalSolidGrid(vertices, clockwise; R0 = 3)
    s = toroidal_solid_topology(copied)
    original = n + 1 .- s.input_vertex
    @test original[1] == 1
    @test (s.free, s.wall) == (t.free, t.wall)
    @test maximum(abs, s.volume .- t.volume[original]) <= 1e-13
    sets(triangles) = sort([Tuple(sort(collect(nodes))) for nodes in triangles])
    @test sets(map(nodes -> original[collect(nodes)], s.triangles)) == sets(t.triangles)

    # The disk finds a triangle by its sector and the import by a search tree.
    values, linear = randn(rng, n), [1 + 2x - z for (x, z) in t.meridian]
    errors = map(1:200) do _
        radius, angle = 0.9 * sqrt(rand(rng)), 2rand(rng)
        x, z = radius * cospi(angle), radius * sinpi(angle)
        @test toroidal_solid_gather(mesh, linear, (x, z, 0)) == 1 + 2Q(x) - Q(z)
        first = toroidal_solid_gather(mesh, values, (x, z, 0))
        return Float64(first - toroidal_solid_gather(copied, values[original], (x, z, 0)))
    end
    @test maximum(abs, errors) <= 1e-13
    @test toroidal_solid_gather(mesh, values, (0, 0, 0)) == values[1]
    # Vertices and edges belong to several triangles.
    values = [1, 2, 4, 8, 16, 32, 64]
    for nodes in T0.triangles, (a, b) in ((1, 1), (1, 2), (2, 3), (3, 1))
        i, j = nodes[a], nodes[b]
        point = ((T0.meridian[i] .+ T0.meridian[j]) .// 2..., 0)
        @test toroidal_solid_gather(BOX, values, point) == (values[i] + values[j]) // 2
    end
end

@testset "The deposit keeps the charge and its first moments" begin
    rng, mesh = Xoshiro(2), disk((2, 5))
    species = map(((q = 2, m = 1), (q = -3, m = 1))) do law
        places = [Tuple(rand(rng, 2) .- 1 / 2) for _ = 1:20]
        return markers(places, fill((0, 0, 0), 20); weight = rand(rng, 20), law...)
    end
    charge = toroidal_solid_charge(mesh, collect(species))
    moment(f) =
        sum(species) do p
            return sum(i -> Q(p.q) * Q(p.weight[i]) * f(Q(p.x[1][i]), Q(p.x[2][i])), 1:20)
        end
    meridian = toroidal_solid_topology(mesh).meridian
    for f in ((x, z) -> 1, (x, z) -> x, (x, z) -> z)
        @test sum(charge .* [f(x...) for x in meridian]) == moment(f)
    end
end

@testset "Refused meshes, points and loads" begin
    swapped(list, i, new) = [k == i ? new : old for (k, old) in enumerate(list)]
    moved(i, vertex) = swapped(VERTICES, i, vertex)
    faces(i, nodes) = swapped(T0.triangles, i, nodes)
    one_ion(; options...) = markers([(0.0, 0.0)], [(0, 0, 0)]; options...)
    gather(point; values = ones(7)) = toroidal_solid_gather(BOX, values, point)
    load(p = markers(fill((0, 0), 8), fill((0, 0, 0), 8)); number_density = 1, options...) =
        load_toroidal_solid_cold!(p, BOX; number_density, options...)
    refused(message; options...) = message => () -> square(; options...)
    check_inputs(
        "at least one radial ring" => () -> disk((0, 8)),
        "at least one radial ring" => () -> disk((2, 2)),
        "requires Float32 or Float64" => () -> disk((2, 8), BigFloat),
        "positive major-radius clearance" => () -> ToroidalSolidGrid((2, 8); R0 = 1, a = 1),
        refused("requires Float32 or Float64"; T = BigFloat),
        refused("requires a wall and an interior axis vertex"; vertices = VERTICES[1:3]),
        refused("require physical (R,Z) pairs"; vertices = moved(2, (2.5, 0.25, 0.0))),
        refused("duplicate represented vertices"; vertices = moved(2, (3.0, 0.0))),
        refused("vertex radius must be positive"; vertices = moved(3, (-2.0, -1.0))),
        refused("three valid vertex indices"; triangles = faces(1, (1, 2, 8))),
        refused("zero-area triangle"; triangles = faces(1, (1, 2, 2))),
        refused("nonmanifold edge"; triangles = [T0.triangles; T0.triangles[1:1]]),
        refused("unused vertex"; vertices = [VERTICES; (3.5, 0.5)]),
        refused("tile one convex meridian disk"; triangles = T0.triangles[2:7]),
        refused("axis must be a supplied vertex"; R0 = 2.75),
        refused("supplied strict-interior vertex"; R0 = 4),
        "turn must lie in [0,1)" => () -> gather((0, 0, 1)),
        "outside the imported solid toroidal polygon" => () -> gather((1.25, 0, 0)),
        # A radius of 0.95 at 22.5 degrees lies between the octagon and its circle.
        "outside the solid toroidal polygon" =>
            () -> to_cartesian(disk((2, 8)), 0.95 .* (cospi(1 / 8), sinpi(1 / 8), 0.0)),
        "must match its vertex count" => () -> gather((0, 0, 0); values = ones(6)),
        "gathered values must be finite" => () -> gather((0, 0, 0); values = fill(Inf, 7)),
        "weights must be finite and nonnegative" =>
            () -> toroidal_solid_charge(BOX, one_ion(; weight = -1)),
        "requires 8 existing particles" => () -> load(one_ion()),
        "requires finite positive charge and mass" => () -> load(one_ion(; q = 0)),
        "velocity requires three components" => () -> load(; velocity = (0, 0)),
        "number density must be positive" => () -> load(; number_density = 0),
    )
end
