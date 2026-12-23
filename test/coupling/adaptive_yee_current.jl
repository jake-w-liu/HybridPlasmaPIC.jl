# Charges, currents and fields of point particles on a refined box. This file also covers
# `src/coupling/adaptive_yee_magnetic.jl`.
using HybridPlasmaPIC, Random, Test, Main.TestSupport
# The code of this file runs too rarely to be worth optimizing.
Base.Experimental.@compiler_options optimize = 0 compile = min infer = false
include("../support/adaptive_maxwell.jl")

const CHARGE = -5 // 4
# The first way crosses an interface, and the second one crosses the seams of a periodic box:
# two of the first axis, one of the second and none of the third.
const WAYS =
    (((3 / 4, 3 / 4, 1), (3 / 2, 5 / 8, 5 / 4)), ((11 / 4, 1 / 4, 3 / 4), (25 / 4, -1 / 8, 1 / 2)))
way(k) = AdaptiveYeeTrajectory(Float64.(WAYS[k][1]), Float64.(WAYS[k][2]), CHARGE)
travel(k) = Q.(WAYS[k][2]) .- Q.(WAYS[k][1])

@testset "A current moves the charge along its way" begin
    coupling = AdaptiveYeeCoupling(box())
    (; topology) = coupling
    rest = [Q(mod(3i, 7)) for i in eachindex(topology.vertices)]
    current = adaptive_yee_deposit_current(coupling, [way(1)]; stationary_charge = rest)
    @test current isa AdaptiveYeeCurrent
    for (charge, place) in zip((current.charge_before, current.charge_after), WAYS[1])
        @test sum(charge - rest) == CHARGE
        @test moment(topology, charge - rest) == CHARGE .* Q.(place)
    end
    # The charge leaves each node along its edges.
    left = zero(rest)
    for (edge, impulse) in zip(topology.edges, current.impulse)
        left[edge.vertices[1]] += impulse
        left[edge.vertices[2]] -= impulse
    end
    @test current.charge_before - current.charge_after == left
    for d = 1:3
        @test sum(along(topology, ntuple(==(d), 3)) .* current.impulse) == CHARGE * travel(1)[d]
    end

    # A particle at rest and one without charge drive no current.
    still = AdaptiveYeeTrajectory(WAYS[1][1], WAYS[1][1], 1)
    ghost = AdaptiveYeeTrajectory(WAYS[1]..., 0)
    @test all(iszero, adaptive_yee_deposit_current(coupling, [still, ghost]).impulse)
end

@testset "Particles feel the fields that their currents drive" begin
    coupling = AdaptiveYeeCoupling(box(; periodic = PERIODIC))
    (; topology) = coupling
    uniform = (3, -2, 5) .// 8
    e, b = along(topology, uniform), flux(topology, x -> uniform)
    places = ((1 / 4, 5 / 4, 3 / 8), (9 / 8, 11 / 16, 21 / 16), way(1), way(2))
    for place in places
        @test adaptive_yee_gather_electric(coupling, e, place) == uniform
        @test adaptive_yee_gather_magnetic(coupling, b, place) == uniform
    end
    # The mean field on a way does the work of the current, whatever the field is.
    e = [Q(mod(5i, 13) - 6) // 8 for i in eachindex(topology.edges)]
    rest = AdaptiveYeeTrajectory(WAYS[1][1], WAYS[1][1], 1)
    at_rest = adaptive_yee_gather_electric(coupling, e, rest)
    @test at_rest == adaptive_yee_gather_electric(coupling, e, WAYS[1][1])
    for k = 1:2
        impulse = adaptive_yee_deposit_current(coupling, [way(k)]).impulse
        mean = adaptive_yee_gather_electric(coupling, e, way(k))
        @test sum(e .* impulse) == CHARGE * sum(mean .* travel(k))
        for d = 1:3
            moved = sum(along(topology, ntuple(==(d), 3)) .* impulse)
            @test moved == CHARGE * travel(k)[d]
        end
    end
    # A way in ten parts has the same mean.
    b = [Q(mod(7i, 11) - 5) // 8 for i in eachindex(topology.faces)]
    for (gather, field) in ((adaptive_yee_gather_electric, e), (adaptive_yee_gather_magnetic, b))
        start = Q.(WAYS[1][1])
        parts = map(1:10) do k
            ends = [start .+ (j // 10) .* travel(1) for j in (k - 1, k)]
            gather(coupling, field, AdaptiveYeeTrajectory(ends..., 1))
        end
        @test reduce((x, y) -> x .+ y, parts) .// 10 == gather(coupling, field, way(1))
    end
end

@testset "The magnetic field has the divergence of its cell" begin
    coupling = AdaptiveYeeCoupling(box())
    (; topology, mesh) = coupling
    b = [Q(mod(7i, 11) - 5) // 8 for i in eachindex(topology.faces)]
    outflow = adaptive_yee_divergence(topology, b) ./ topology.cell_volumes
    # Three short steps from a place inside one of the tetrahedra of a cell.
    for cell in (1, length(outflow))
        size = mesh.upper[cell] .- mesh.lower[cell]
        place = mesh.lower[cell] .+ size .* (1 // 3, 2 // 5, 3 // 7)
        field(x) = adaptive_yee_gather_magnetic(coupling, b, x)
        step = 1 // 1000
        slope(d) = (field(place .+ ntuple(==(d), 3) .* step)[d] - field(place)[d]) / step
        @test sum(slope, 1:3) == outflow[cell]
    end
end

@testset "Invalid places, ways and currents" begin
    coupling = AdaptiveYeeCoupling(box())
    (; topology) = coupling
    e, b = zeros(length(topology.edges)), zeros(length(topology.faces))
    outside = (3.0, 1.0, 1.0)
    deposit(path...) =
        () -> adaptive_yee_deposit_current(coupling, [AdaptiveYeeTrajectory(path...)])
    charge, impulse = zeros(length(topology.vertices)), copy(e)
    impulse[1] = 1
    check_inputs(
        "coordinates and charge must be finite" => () -> AdaptiveYeeTrajectory(WAYS[1]..., Inf),
        "outside its admitted physical box" => deposit(WAYS[1][1], outside, 1),
        "outside its admitted physical box" => deposit(outside, WAYS[1][1], 0),
        "gather coordinates must be finite" =>
            () -> adaptive_yee_gather_electric(coupling, e, (NaN, 1, 1)),
        "magnetic gather coordinates must be finite" =>
            () -> adaptive_yee_gather_magnetic(coupling, b, (NaN, 1, 1)),
        "does not close exact nodal continuity" =>
            () -> AdaptiveYeeCurrent(topology, charge, charge, impulse),
    )
end

@testset "Certified fields and kicks agree with exact ones in $T" for T in (Float32, Float64)
    coupling = AdaptiveYeeCoupling(box(; periodic = PERIODIC))
    (; topology) = coupling
    e = [Q(mod(5i, 13) - 6, 8) for i in eachindex(topology.edges)]
    b = [Q(mod(7i, 11) - 5, 8) for i in eachindex(topology.faces)]
    (; certified) = H._aep_kick_fields(e, b)
    rng, factor, half = Xoshiro(7), Q(-3, 2), Q(1, 128)
    for _ = 1:20
        point = Q.(T.(topology.L) .* Tuple(rand(rng, T, 3)))
        velocity = Tuple(randn(rng, T, 3))
        leaf, place = H._ayc_point_place(coupling, point, false)
        exact = H._ayc_point_fields(coupling.tetrahedra[leaf][place], point, e, b)
        tet = coupling.certified[leaf][place]
        bounded = H._ayc_point_fields(tet, map(H._bounded, point), certified...)
        for (x, value) in zip((bounded[1]..., bounded[2]...), (exact[1]..., exact[2]...))
            @test abs(sum(Q, x.value) - value) <= Q(x.error) <= 1 // big(2)^80
        end
        expected, _ = H._boris_kick_parts(Q.(velocity)..., exact[1]..., exact[2]..., factor, half)
        kicked = H._boris_certified_kick(velocity, bounded..., H._bounded(factor), H._bounded(half))
        @test kicked === T.(expected)
    end
end
