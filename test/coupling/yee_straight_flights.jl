# Currents along a line of clouds that fly straight through several intervals, as captures divide a
# drift, and the transverse currents of such flights.
using HybridPlasmaPIC, Test, Main.TestSupport
include("support/yee_cloud.jl")
# The code of this file runs too rarely to be worth optimizing.
Base.Experimental.@compiler_options optimize = 0 compile = min infer = false

const TIMES = Q[0, 1//7, 1//3, 2//5, 1]

"Two kinds of particles, and the number of intervals in which each of them flies."
function flights(T)
    L = T(3.3)
    # From both walls, onto a wall at the time 1/3, at rest on a node, slowly within a cell, and
    # over several cells in both directions.
    places = T[0, L, 1/2, 2*(L/5), 1.7, 0.2, 3]
    speeds = T[1.1, -0.2, -3/2, 0, 0.01, 2.9, -2.7]
    counts = [4, 4, 2, 4, 4, 4, 3]
    species = map((1.5, -0.7)) do q
        ps = ParticleSet{1,T}(7; q, m = 1)
        ps.x[1] .= places
        ps.v[1] .= speeds
        ps.v[2] .= T[0.3, 1, -2, 0, 1, 0.7, 1e-3]
        ps.v[3] .= T[1, 0, 0.1, 5, 3, -1, 0]
        ps.weight .= (1:7) ./ T(7)
        ps
    end
    species[2].weight[5] = 0
    return [species...], [counts, counts]
end

@testset "Clouds of half width $width in $T numbers" for T in (Float32, Float64),
    width in (0.05, 0.66, 1.5, 40)

    g, shape = YeeGrid((5,), (T(3.3),)), YeeTriangularCloud(T(width))
    species, counts = flights(T)
    all_flights = H._YeeStraightFlights(species, counts, TIMES, g, shape)
    for k = 1:4
        edges = H._yee_flight_charge!(all_flights, k)
        # A particle that has ended its flight stays where it is and carries nothing.
        place(ps, number, t) = Q.(ps.x[1]) .+ min.(t, TIMES[number.+1]) .* Q.(ps.v[1])
        old, new = map(t -> map((ps, m) -> place(ps, m, t), species, counts), TIMES[k:(k+1)])
        @test edges == [current(g, species, old, new, shape); 0]
    end
    # Each transverse current takes the whole flight of a particle and the time that it lasts.
    ends = map((ps, m) -> Q.(ps.x[1]) .+ TIMES[m.+1] .* Q.(ps.v[1]), species, counts)
    early = [(TIMES[counts[s][p]+1], s, p) for s = 1:2 for p = 1:7 if counts[s][p] < 4]
    out, starts = ntuple(c -> zeros(T, c == 1 ? 5 : 6), 3), map(ps -> ps.x[1], species)
    H._yee_transverse_impulse!(out, species, species, g, shape, T(1), starts, ends; early)
    parts = map(1:4) do k
        flying = map(species, counts) do ps, number
            moving = deepcopy(ps)
            moving.weight[number.!=k] .= 0
            moving
        end
        across(flying, starts, ends, g, shape, TIMES[k+1])
    end
    @test [out[2], out[3]] == map(j -> T.(j), sum(parts))
end

@testset "A flight without a knot enters the sums once" begin
    g, shape = YeeGrid((5,), (3.3,)), YeeTriangularCloud(0.66)
    ps = ParticleSet{1,Float64}(2; q = 1, m = 1)
    # The second cloud passes the node at 1.98 in the last interval.
    ps.x[1] .= (1.7, 1.7)
    ps.v[1] .= (0.1, 0.5)
    ps.weight .= 1
    all_flights = H._YeeStraightFlights([ps], [[4, 4]], TIMES, g, shape)
    runs = reduce(vcat, all_flights.starting)
    @test [(run.slot, run.first, run.last) for run in runs] == [(1, 1, 4), (2, 1, 3)]
    @test [(piece.slot, k) for k = 1:4 for piece in all_flights.pieces[k]] == [(2, 4)]
end
