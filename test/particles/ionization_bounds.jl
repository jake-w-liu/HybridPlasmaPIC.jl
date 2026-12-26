# Decisions of ionization from bounds. The exact rules of the same collisions are the reference.
using HybridPlasmaPIC, Random, Test
const H = HybridPlasmaPIC
# The code of this file runs too rarely to be worth optimizing.
Base.Experimental.@compiler_options optimize = 0 compile = min infer = false

const Q = Rational{BigInt}
holds(a, x) = a.lower <= x <= a.upper
width(a) = a.upper - a.lower

@testset "The bounds of a cross section follow its table" begin
    knots, areas = Q[1//5, 3//10, 9//10, 2], Q[1//4, 1, 0, 0]
    for above in (:hold, :zero)
        heights = above === :hold ? [areas[1:3]; Q(1 // 7)] : areas
        table = (energy = knots, cross_section = heights, above_table = above)
        bounds = H._ionization_law_bounds((; table..., energy_factor = Q(1 // 3)))
        for energy in Q[1//10, 1//4, 3//5, 1, 3, knots...]
            exact = H._ionization_cross_section_at(table, energy)
            bound = H._bounded_area(bounds, H._enclose(energy))
            @test holds(bound, exact)
            # Only next to a knot does the area stay open.
            energy in knots || @test width(bound) <= 16eps()
        end
        @test holds(H._largest_area(bounds), 1)
    end
end

@testset "A number selects the first sum above it" begin
    values = map(H._enclose, [0.25, 0.0, 0.5, 0.125])
    pick(x) = H._bounded_partition(values, eachindex(values), H._enclose(x))
    @test map(pick, (0.0, 0.2, 0.3, 0.7, 0.8)) == (1, 1, 3, 3, 4)
    # A number at a sum, or above all of them, stays open.
    @test map(pick, (0.25, 0.75, 0.9)) == (0, 0, 0)
    cells = [H._certain_cell(x, H._enclose(4.0), 4) for x in (0.3, 0.0, 0.5, 1.0, -0.1, NaN)]
    @test cells == [1, -1, -1, -1, -1, -1]
end

# Three streams of atoms. No comparison with NaN holds, so the exact rules decide everything in the
# second batch.
function batches(::Type{T}, table) where {T}
    streams = map(u -> T.(u), ((0.5, 0, 0), (0, -0.25, 0.1), (0.3, 0.3, 1)))
    frames, densities = map(u -> Q.(u), streams), (Q(1, 3), Q(2), Q(5, 7))
    law = table === nothing ? table : (; table..., energy_factor = Q(1, 2))
    threshold = Q(1, 4)
    bounds = H._ionization_target_bounds(threshold, law, streams, densities)
    foreach(j -> H._add_ionization_limit!(T, bounds, 1, j), 1:3)
    (; velocities, rates, hazards, limits) = bounds
    unknown = H._Enclosure(NaN, NaN)
    blind = H._IonizationTargetBounds(unknown, bounds.law, velocities, rates, hazards, limits)
    return map((bounds, blind)) do known
        rows = (frames, streams, densities, threshold, law, fill(Q(0), 3), Int[])
        H._IonizationStreamBatch(rows..., known)
    end
end

@testset "Bounds decide as the exact rules do, $T" for T in (Float32, Float64)
    table = (energy = Q[1//5, 1//2, 3], cross_section = Q[0, 2, 1], above_table = :zero)
    for law in (nothing, table)
        fast, exact = batches(T, law)
        reactions = 0
        for seed = 1:120
            draws = Xoshiro(seed)
            velocity = ntuple(_ -> T(0.8) * randn(draws, T), 3)
            hazards = [H._ionization_velocity_hazard(exact, Q.(velocity), j) for j = 1:3]
            # The step at which the first random number is the probability, and its neighbours.
            total = Float64(sum(hazards))
            side, distance = seed % 3 - 1, iseven(seed) ? 1e-3 : 2.0 * eps(T)
            draw = Float64(rand(copy(draws), T))
            dt = iszero(total) ? T(1) : T(-log1p(-draw) / total * (1 + side * distance))
            streams = copy(draws), copy(draws)
            select(batch, rng) =
                H._ionization_select_target!(batch, velocity, T(1), T(0), T(0), dt, rng, 1)
            reacts = select(fast, streams[1])
            @test reacts == select(exact, streams[2])
            @test streams[1] == streams[2]
            reactions += reacts
            iseven(seed) && !iszero(side) || continue
            group = (T, fast.bounds, 1:3, 1, velocity, dt)
            @test H._ionization_choice!(group..., copy(draws)).certain
        end
        @test fast.targets == exact.targets && length(fast.targets) == reactions
        @test sort(unique(fast.targets)) == 1:3 && 30 <= reactions <= 90
    end
end

@testset "The cooled velocity is rounded once, $T" for T in (Float32, Float64)
    rng = Xoshiro(5)
    for k = 1:40
        velocity, frame = ntuple(_ -> randn(rng, T), 3), ntuple(_ -> Q(randn(rng, T)) / 3, 3)
        k == 1 && (frame = (Q(velocity[1]), Q(velocity[2]) + 2, Q(0)))
        energy = sum(abs2, Q.(velocity) .- frame) / 2
        binding = T(energy * (k % 4 + 1) // 5)
        cooled = H._ionization_primary_after(frame, velocity, T(1), binding, T(0))
        @test isequal(cooled, H._ionization_exact_primary_after(frame, velocity, T(1), binding))
    end
end

@testset "A donor can move more slowly than a stored velocity" begin
    # An electron of mass one moves just below zero and an ion of mass three is at rest.
    # The atom moves at one quarter of the electron's velocity. Cooling the next electron
    # toward that atom gives a component strictly between the atom's velocity and zero.
    frame = (Q(-nextfloat(0.0)) / 4, Q(0), Q(0))
    v = (0.0, 2.0, 0.0)
    cooled = H._ionization_primary_after(frame, v, 1.0, 1.0, 0.0)
    @test cooled[1] === -0.0
    @test isequal(cooled, H._ionization_exact_primary_after(frame, v, 1.0, 1.0))
end

@testset "Cooling retains exact recoil, frame work and energy, $T" for T in (Float32, Float64)
    # Opposite changes in the fastest component cancel. The smallest component survives in
    # the recoil even though its product with the lightest weight cannot be stored in T.
    large, small = floatmax(T), nextfloat(zero(T))
    before = [(large, T(2), small), (-large, T(3), small), (T(0), T(1), small)]
    after = [(large / 2, T(1), T(0)), (-large / 2, T(2), T(0)), (T(0), T(0), -small)]
    velocities = [(T(1), T(0), T(2)), (T(1), T(1), T(0)), (T(0), small, T(1))]
    mass, weights = T(1.25), T[2, 2, small]
    sums = H._IonizingESBinaryCooling()
    recoil, work, loss = zeros(Q, 3), Q(0), Q(0)
    for (a, b, u, w) in zip(before, after, velocities, weights)
        H._record_ionization_cooling!(sums, a, b, mass, w, u)
        delta = Q(mass) * Q(w) .* (Q.(a) .- Q.(b))
        recoil .+= delta
        work += sum(Q.(u) .* delta)
        energy(v) = Q(mass) * Q(w) * sum(abs2, Q.(v) .- Q.(u)) / 2
        loss += energy(a) - energy(b)
    end
    receipt = H._ionizing_es_finish_cooling(sums, mass)
    @test receipt.recoil == Tuple(recoil)
    @test receipt.bath_work == work
    @test receipt.kinetic_loss == loss
end
