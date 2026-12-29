# A torus with a hole around its magnetic axis and a shaped cross section: the map from logical
# coordinates to space, its exact metric, the inverse map and the admitted shapes.
using HybridPlasmaPIC, LinearAlgebra, Test, Main.TestSupport
const H = HybridPlasmaPIC

const LENGTHS = (; R0 = 3, r_inner = 0.5, r_outer = 1, elongation = 1)
const OFFSETS = (; Z0 = 0, vertical_shift = 0, radial_shift = 0, triangularity = 0)

# One cross section for each branch of the map. All lengths are exact binary numbers.
const STRETCHED = (; elongation = 1.5)
const RAISED = (; STRETCHED..., Z0 = 0.5, vertical_shift = 0.25)
const SHIFTED = (; RAISED..., radial_shift = 0.25)
const TRIANGULAR = (; SHIFTED..., triangularity = 0.25)
const SECTIONS = ((;), (; Z0 = 0.5), STRETCHED, RAISED, SHIFTED, TRIANGULAR)
# This torus comes close to its axis, and its radii lie in three binades.
const FAT = (; R0 = 21 / 32, r_inner = 1 / 8, r_outer = 5 / 8)

# Equal argument types for all shapes let the constructor be compiled once.
annulus(section = (;); n = (3, 7, 3), T = Float64) =
    ToroidalAnnulusGrid(n; map(Float64, (; LENGTHS..., OFFSETS..., section...))..., T)

# The documented map, for real and complex coordinates.
function place(m, (xi, u, v))
    r = m.r_inner + xi
    R = m.R0 + r * (m.radial_shift + cospi(2u) + m.triangularity * sinpi(2u)^2)
    Z = m.Z0 + r * (m.vertical_shift + m.elongation * sinpi(2u))
    return [R * cospi(2v), R * sinpi(2v), Z]
end

# Its derivative from a complex step, which has no truncation error at this size.
function derivative(m, point)
    step = 1e-100
    column(d) = imag(place(m, ntuple(i -> complex(point[i], (i == d) * step), 3))) ./ step
    return stack(column, 1:3)
end

# The Cartesian directions of a frame as columns.
directions(frame, turn) =
    stack(d -> collect(Float64, H._tah_cartesian(frame, turn, ntuple(==(d), 3))), 1:3)
# All numbers of a section and its toroidal direction in order.
numbers(x) = Any[x]
numbers(x::Tuple) = reduce(vcat, map(numbers, x))
numbers(x::H._TAHSection) = numbers((x.primal, x.dual, x.tensor, x.J))

@testset "The exact metric is the derivative of the documented map" begin
    tolerance = 128eps()
    for section in SECTIONS
        m = annulus(section)
        metric = H._tah_metric(m)
        for node in CartesianIndices(m.n)
            A = derivative(m, ntuple(d -> m.op.coordinates[d][node[d]], 3))
            ring, turn = H._tah_node(metric, H._ExactNumber(), node)
            rr, ru, uu, tt = Float64.(ring.tensor)
            @test directions(ring.primal, turn) ≈ A rtol = tolerance
            @test directions(ring.dual, turn)' * A ≈ I rtol = tolerance
            @test [rr ru 0; ru uu 0; 0 0 tt] ≈ A' * A rtol = tolerance
            # The coordinates (r, u, v) are left-handed.
            @test Float64(ring.J) ≈ -det(A) rtol = tolerance
            area = cross(A[:, 3], A[:, 2]) * m.dx[2] * m.dx[3]
            @test collect(Float64.(H._tah_area_vector(m, node))) ≈ area rtol = tolerance
        end
        # The certified values enclose the exact ones.
        close, near = H._tah_node(metric, H._BoundedNumber(), CartesianIndex(2, 3, 2))
        ring, turn = H._tah_node(metric, H._ExactNumber(), CartesianIndex(2, 3, 2))
        for (x, exact) in zip(numbers((close, near)), numbers((ring, turn)))
            @test abs(sum(Rational{BigInt}.(x.value)) - exact) <= x.error <= 1e-28 * abs(exact)
        end
        # Particles use the same metric between the nodes.
        point = (0.1, 0.3, 0.9)
        A, geometry = derivative(m, point), H._tah_point_geometry(m, point)
        @test Float64(geometry.section.J) ≈ -det(A) rtol = tolerance
        @test directions(geometry.section.dual, geometry.trig[3:4])' * A ≈ I rtol = tolerance
        # Shaped sections use directions of exactly unit length.
        @test m._directions === nothing || sum(abs2, geometry.toroidal) == 1
        # The cross section r encloses the volume V(r). The trapezoidal rule in r has an error
        # from the part of dV/dr that is quadratic in r. The sums over the angles are exact.
        slope = m.radial_shift + m.triangularity / 4
        V(r) = 2pi^2 * m.elongation * r^2 * (m.R0 + slope * r)
        excess = pi^2 * m.elongation * slope * m.L[1] * m.dx[1]^2
        volume = m.n[3] * Float64(sum(metric.volumes))
        @test volume ≈ V(m.r_outer) - V(m.r_inner) + excess rtol = tolerance
    end
end

@testset "Points map to space and back in $T" for T in (Float32, Float64)
    points = (
        (0.125, 0.0, 0.0),
        (0.25, 0.3, 0.9),
        (0.375, 0.6, 0.45),
        (0.0625, 0.95, 0.5),
        (0.4375, 0.4375, 0.1875),
    )
    for section in (SECTIONS..., map(section -> (; section..., FAT...), SECTIONS[3:6])...)
        m = annulus(section; T)
        for point in points
            x = to_cartesian(m, point)
            @test collect(x) ≈ place(m, Float64.(T.(point))) rtol = 4eps(T)
            @test collect(to_logical(m, x)) ≈ collect(point) atol = 16eps(T)
        end
        haskey(section, :triangularity) && continue
        # A 3-4-5 triangle around the centre of the circle r = 5/8 has only binary coordinates,
        # so the inverse must return this radius exactly.
        r = 5 / 8
        x = (m.R0 + m.radial_shift * r + 3 / 8, 0.0, m.Z0 + m.vertical_shift * r + m.elongation / 2)
        xi, u, v = to_logical(m, x)
        @test (xi, v) == (r - m.r_inner, 0)
        @test abs(u - atan(4, 3) / 2pi) <= 2eps(T)
    end
    # The outermost point, the top, the innermost point and the bottom of the outer wall.
    m = annulus(TRIANGULAR; T)
    turns = 0:0.25:0.75
    wall = [(4.25, 0.0, 0.75), (3.5, 0.0, 2.25), (2.25, 0.0, 0.75), (3.5, 0.0, -0.75)]
    @test [to_cartesian(m, (0.5, u, 0.0)) for u in turns] == wall
    @test [to_logical(m, x) for x in wall] == [(0.5, u, 0) for u in turns]
    @test to_logical(annulus(STRETCHED; T), (4.0, 0.0, 0.0)) == (0.5, 0, 0)
    @test to_logical(annulus(STRETCHED; T), (3.5, 0.0, 0.0)) == (0, 0, 0)
    @test gridsize(m) == (3, 7, 3)
end

@testset "Shapes without a smooth nested map are refused" begin
    lengths, offsets, thin = keys(LENGTHS), keys(OFFSETS), prevfloat(1.0, 2)
    # The Jacobian of this torus lies between 276r^2 and 790r^2.
    torus(r) =
        annulus((; R0 = 4r, r_inner = r / 2, r_outer = r, elongation = 4, triangularity = 0.25))
    # Beyond 2^53 only even numbers are stored, so this torus loses its highest or lowest point.
    remote(Z0) = annulus((; R0 = 4, r_inner = 1, r_outer = 3, Z0))
    # The outer wall comes closer to the axis than the smallest number, to 2^-1104.
    grazing(triangularity) = annulus((;
        R0 = prevfloat(2.0^-1000),
        r_inner = 2.0^-1001,
        r_outer = 2.0^-1000,
        radial_shift = 2.0^-53 + 2.0^-104,
        triangularity,
    ))
    check_inputs(
        "requires Float32 or Float64" => () -> annulus(; T = BigFloat),
        "must be odd and >=3" => () -> annulus(; n = (2, 3, 3)),
        "must be odd and >=3" => () -> annulus(; n = (3, 4, 3)),
        "must be odd and >=3" => () -> annulus(; n = (3, 3, 1)),
        ("must be finite and positive" => () -> annulus((; k => 0)) for k in lengths)...,
        ("must be finite" => () -> annulus((; k => NaN)) for k in offsets)...,
        ("survive conversion" => () -> annulus((; k => 1e-60); T = Float32) for k in offsets)...,
        "nested-section margin" => () -> annulus((; vertical_shift = 1)),
        "nested-section margin" => () -> annulus((; radial_shift = 0.75, vertical_shift = 0.75)),
        "nested-section margin" => () -> annulus((; triangularity = 0.5)),
        # The margin 1 - 1/4*(1/2 + 1/4) = 0.8125 lies below the shift hypot(0.8, 1/4) = 0.838.
        "nested-section margin" =>
            () -> annulus((; radial_shift = 0.8, vertical_shift = 0.25, triangularity = 0.25)),
        "0 < r_inner < r_outer" => () -> annulus((; r_inner = 1)),
        "positive at the outer inboard point" => () -> annulus((; R0 = 1)),
        "positive at the outer inboard point" => () -> annulus((; R0 = 0.75, radial_shift = 0.25)),
        # Radii that differ by a few units in the last place collapse when they are rounded.
        "radius nodes must remain distinct" => () -> annulus((; r_inner = thin); n = (9, 3, 3)),
        "retain the outer radius" => () -> annulus((; r_inner = eps() / 2, r_outer = 1 + eps())),
        "vertical radius nodes collapsed" => () -> annulus((; r_inner = thin, elongation = 1.25)),
        "vertical extrema collapsed" => () -> annulus((; Z0 = 1e17)),
        "vertical extrema collapsed" => () -> remote(2.0^53),
        "vertical extrema collapsed" => () -> remote(-2.0^53),
        # Here only the outboard points collapse.
        (
            "collapse at a major-radius extremum" =>
                () -> annulus((; R0 = 2.0^53, r_inner = 1.125, r_outer = 2.5, triangularity)) for
            triangularity in (0.25, 0.375)
        )...,
        # Here only the inboard points collapse, both to 2^53 + 6.
        "collapse at a major-radius extremum" =>
            () -> annulus((;
                R0 = 2.0^53 + 8,
                r_inner = 1.5,
                r_outer = 3,
                radial_shift = 0.25,
                triangularity = 0.25,
            )),
        "collapse at a major-radius extremum" => () -> annulus((; TRIANGULAR..., R0 = 1e17)),
        "minimum Jacobian is outside" => () -> torus(9e-164),
        "maximum Jacobian is outside" => () -> torus(4.8e152),
        "outer inboard point is outside" => () -> grazing(0.0),
        "inboard radius is outside" => () -> grazing(0.25),
    )
    # Between these limits a torus of any size is accepted.
    @test torus(1.6e-163).n == torus(3.7e152).n == (3, 7, 3)
    # The centre of an elongated section may move by more than the minor radius.
    @test annulus((; elongation = 2, vertical_shift = 1.2, triangularity = 0.25)).n == (3, 7, 3)
    # The outer wall may come close to the axis of the torus.
    @test minimum(annulus((; R0 = 1, radial_shift = 0.25)).R) > 0.25
end

@testset "Points outside the annulus are refused" begin
    circular, stretched, triangular = annulus(), annulus(STRETCHED), annulus(TRIANGULAR)
    check_inputs(
        "logical coordinate must be finite" => () -> to_cartesian(circular, (0.0, NaN, 0.0)),
        "outside [0,ell]" => () -> to_cartesian(circular, (-0.1, 0.0, 0.0)),
        "outside [0,ell]" => () -> to_cartesian(circular, (0.6, 0.0, 0.0)),
        "Cartesian coordinate must be finite" => () -> to_logical(circular, (3.75, 0.0, Inf)),
        "no admitted toroidal major radius" => () -> to_logical(circular, (0.0, 0.0, 0.75)),
        "no admitted toroidal major radius" => () -> to_logical(circular, (1.5e308, 1.5e308, 0.0)),
        "outside the admitted toroidal annulus" => () -> to_logical(circular, (3.25, 0.0, 0.0)),
        "outside the admitted toroidal annulus" => () -> to_logical(circular, (4.25, 0.0, 0.0)),
        "outside the admitted shaped annulus" => () -> to_logical(stretched, (3.25, 0.0, 0.0)),
        "outside the admitted shaped annulus" => () -> to_logical(stretched, (4.25, 0.0, 0.0)),
        "outside the closed Cartesian annulus" => () -> to_logical(triangular, (3.25, 0.0, 0.625)),
        "outside the closed Cartesian annulus" => () -> to_logical(triangular, (4.5, 0.0, 0.75)),
    )
end

@testset "A rounded major radius cannot hide a wall crossing in $T" for T in (Float32, Float64)
    m = annulus(; T)
    # Adding any nonzero y increases the major radius. At x=4 this
    # exits the outer wall and at x=2.5 it enters the central hole.
    for x in (T(4), T(2.5))
        @test to_logical(m, (x, zero(T), zero(T)))[1] == abs(x - 3) - T(0.5)
        point = (x, eps(T), zero(T))
        @test_throws ArgumentError toroidal_annulus_material_phase(m, point)
        @test_throws "outside the admitted toroidal annulus" to_logical(m, point)
    end
end

@testset "The inverse retains small radial offsets in $T" for T in (Float32, Float64)
    for shape in ((;), STRETCHED)
        # The minor radius rounds to the inner radius, but the offset
        # from that wall is positive and representable.
        m = annulus(shape; T)
        point = (T(3.5), eps(T), zero(T))
        expected = T(hypot(BigFloat(point[1]), BigFloat(point[2])) - BigFloat(3.5))
        @test to_logical(m, point)[1] == expected > 0

        # The difference between two large radii is an ordinary offset.
        R0 = ldexp(one(T), precision(T) - 8)
        m = annulus((; shape..., R0); T)
        point = (R0, sqrt(T(1.4) * R0), zero(T))
        expected = T(hypot(BigFloat(R0), BigFloat(point[2])) - BigFloat(R0) - 0.5)
        @test to_logical(m, point)[1] == expected
    end
end

@testset "A mesh whose stored geometry was changed is refused" begin
    m = annulus(TRIANGULAR)
    poloidal, toroidal = m._directions
    function changed(mesh = m, operation = to_cartesian; change...)
        fields = map(name -> get(change, name, getfield(mesh, name)), fieldnames(typeof(mesh)))
        return () -> operation(ToroidalAnnulusGrid(fields...), (0.0, 0.0, 0.0))
    end
    scalars = (
        (; n = (3, 7, 5)),
        (; L = 2 .* m.L),
        (; dx = 2 .* m.dx),
        (; R0 = NaN),
        (; R0 = 0.5),
        (; r_inner = 2.0),
        (; r_outer = 2.0),
        (; elongation = -1.5),
        (; Z0 = Inf),
        (; vertical_shift = 2.0),
        (; radial_shift = NaN),
        (; triangularity = 0.5),
        (; tau = 6.0),
    )
    damaged = annulus()
    damaged.op.sbp.H[1] *= 2
    short = ((; r = m.r[1:2]), (; R = m.R[:, 1:3]), (; cu = m.cu[1:3]), (; sv = m.sv[1:2]))
    check_inputs(
        ("immutable geometry changed" => changed(; change...) for change in scalars)...,
        ("metric cache sizes changed" => changed(; change...) for change in short)...,
        "immutable geometry changed" => changed(annulus(), to_logical; tau = 6.0),
        "SBP norm cache changed" => () -> to_cartesian(damaged, (0.0, 0.0, 0.0)),
        "differs from its geometry" => changed(; _directions = nothing),
        "shaped angular cache sizes changed" => changed(; _directions = (poloidal[1:3], toroidal)),
        "radius cache changed" => changed(; r = 1.25 .* m.r),
        "annular poloidal cache changed" => changed(; su = -m.su),
        "shaped poloidal cache changed" => changed(; _directions = (reverse(poloidal), toroidal)),
        "major-coordinate cache changed" => changed(; R = 2 .* m.R),
        "annular toroidal cache changed" => changed(; sv = -m.sv),
        "shaped toroidal cache changed" => changed(; _directions = (poloidal, reverse(toroidal))),
    )
end

@testset "Values are rounded once from their exact value" begin
    # Both sums lie halfway between two numbers, which no error bound can decide.
    halves = H._tah_settle(Float64, "sum") do number
        (number(1.0) + number(2.0^-53), number(1.0) + number(3 * 2.0^-53))
    end
    @test halves === (1.0, 1 + 2.0^-51)
    tiny(number) = (-number(2.0f0^-100) * number(2.0f0^-100),)
    @test H._tah_settle(tiny, Float32, "tiny") === (-0.0f0,)
    @test_throws ArgumentError H._tah_settle(tiny, Float32, "tiny"; preserve_nonzero = true)
    @test H._tah_settle(number -> (number(3.0f0) - number(3.0f0),), Float32, "zero") === (0.0f0,)
end
