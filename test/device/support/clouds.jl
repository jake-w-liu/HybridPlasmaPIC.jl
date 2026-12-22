# Clouds of charge on a periodic line, written as functions of the distance in cells. Node i lies
# at i - 1 and face i at i - 1/2. The device computes the same weights from its own polynomials.
include("metal.jl")

box(s) = abs(s) < 1 / 2 ? 1.0 : 0.0
hat(s) = max(0.0, 1 - abs(s))
bell(s) = abs(s) < 1 / 2 ? 3 / 4 - s^2 : max(0.0, 3 / 2 - abs(s))^2 / 2
cubic(s) = abs(s) < 1 ? 2 / 3 - s^2 + abs(s)^3 / 2 : max(0.0, 2 - abs(s))^3 / 6
at_nodes(::CIC, s) = hat(s)
at_nodes(::TSC, s) = bell(s)
at_nodes(::PCS, s) = cubic(s)
at_faces(::CIC, s) = box(s)
at_faces(::TSC, s) = hat(s)
at_faces(::PCS, s) = bell(s)

nearest(s, n) = s - n * round(s / n)
nodes(shape, s, n) = [at_nodes(shape, nearest(s - (i - 1), n)) for i = 1:n]
faces(shape, s, n) = [at_faces(shape, nearest(s - (i - 1 / 2), n)) for i = 1:n]

"Copies of the particles in double precision: charge, mass, weight, position and velocity."
function markers(species)
    double(a) = Float64.(Array(a))
    return mapreduce(vcat, species) do ps
        q, m = Float64(ps.q), Float64(ps.m)
        rows = zip(double(ps.weight), double(ps.x[1]), zip(map(double, ps.v)...))
        return [(; q, m, w, x, v) for (w, x, v) in rows]
    end
end

"Compare particles on the device with markers. A position can have crossed the seam."
function check_markers(species, expected, L; rtol = 1e-5)
    found = markers(species)
    @test length(found) == length(expected)
    for (a, b) in zip(found, expected)
        @test 0 <= a.x < L
        @test abs(nearest((a.x - b.x) / L, 1)) <= rtol
        @test maximum(abs, a.v .- b.v) <= rtol * maximum(p -> maximum(abs, p.v), expected)
    end
end

"Relative difference of two lists of arrays, measured by the largest value of the second."
error_of(a, b) = maximum(map((x, y) -> maximum(abs, x .- y), a, b)) / maximum(maximum.(abs, b))

"Charge density at the nodes and the field without mean value that it gives at the faces."
function solve(shape, points, n, dx, background = 0)
    rho = sum(p -> p.q * p.w / dx * nodes(shape, p.x / dx, n), points) .+ background
    E = cumsum(dx .* (rho .- sum(rho) / n))
    return rho, E .- sum(E) / n
end
