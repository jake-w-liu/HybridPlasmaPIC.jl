# Heating of the ions in a toroidal annulus. The energy waits at the nodes of the mesh until two
# particles are near, whose relative motion can take it.
using HybridPlasmaPIC, Random, Test, Main.TestSupport
const H = HybridPlasmaPIC
const Q = Rational{BigInt}
# The code of this file runs too rarely to be worth optimizing.
Base.Experimental.@compiler_options optimize = 0 compile = min infer = false
include("support/saved_states.jl")
include("support/heated_annulus.jl")

# The velocities at one node after their thermal part has gained the energy `work`.
function warmed(velocities, weights, mass, work)
    m = mass .* big.(weights)
    bulk = map(v -> sum(m .* v) / sum(m), velocities)
    thermal = sum(map((v, u) -> sum(m .* (v .- u) .^ 2), velocities, bulk)) / 2
    factor = sqrt(1 + BigFloat(work) / thermal)
    return map((v, u) -> u .+ factor .* (v .- u), velocities, bulk)
end

@testset "Ion grouping uses the exact nearest CIC node in $T" for T in (Float32, Float64)
    axis = H._tah_material_cic_axis
    x, hi = T(1 / 2), prevfloat(one(T))
    gap = one(T) - hi
    for lo in (prevfloat(gap), gap, nextfloat(gap))
        # The rounded distances agree in all three cases. The true
        # midpoint moves from below x to above it as lo increases.
        @test x - lo == hi - x
        lower = 2Q(x) <= Q(lo) + Q(hi)
        @test axis(T[0, lo, hi], x, hi, false, Val(:nearest)) == (lower ? 2 : 3)
        @test axis(T[0, lo], x, hi, true, Val(:nearest)) == (lower ? 2 : 1)
        without_subnormals() do
            @test axis(T[0, lo], x, hi, true, Val(:nearest)) == (lower ? 2 : 1)
        end
    end
    @test axis(T[0, x, 1], one(T), one(T), false, Val(:nearest)) == 3
    @test_throws "axis is unresolved" axis(T[0, x], one(T), one(T), true, Val(:nearest))
end

@testset "Ions near one node take its energy, $T" for T in (Float32, Float64)
    mesh = ring(T)
    drift = (1 / 4, -1 / 8, 1 / 2)
    # The node, the distance from it in cells, the weight and the velocity of each ion.
    rows = (
        # Warm ions at the node (2, 1, 1). A tie goes to the first node, and the angles wrap.
        ((2, 1, 1), (0, 0, 0), 1 / 2, (1 / 4, 0, 1 / 8)),
        ((2, 1, 1), (1 / 2, 1 / 4, 0), 1 / 4, (-1 / 2, 3 / 8, 0)),
        ((1, 1, 3), (3 / 4, 0, 3 / 4), 1, (1 / 8, -1 / 4, 1)),
        # Cold ions at (2, 2, 2). By falling weight they form the groups {4, 6} and {5, 7}.
        ((2, 2, 2), (0, 0, 0), 1 / 2, drift),
        ((2, 2, 2), (1 / 8, 0, 0), 1 / 2, drift),
        ((2, 2, 2), (0, 1 / 8, 0), 1 / 4, drift),
        ((2, 2, 2), (0, 0, 1 / 8), 1 / 8, drift),
        # One ion alone at (2, 3, 3), and one beside an ion without weight at (3, 2, 1).
        ((2, 3, 3), (0, 0, 0), 1, drift),
        ((2, 2, 1), (3 / 4, 0, 0), 1, drift),
        ((2, 2, 1), (3 / 4, 0, 0), 0, (0, 0, 0)),
        # Two ions on the inner wall at (1, 1, 2).
        ((1, 1, 2), (0, 0, 0), 1, drift),
        ((1, 1, 2), (0, 0, 0), 1, (0, 0, 0)),
        # Two ions at (1, 3, 1), whose energy is too small to change a velocity.
        ((1, 3, 1), (1 / 4, 0, 0), 1, drift),
        ((1, 3, 1), (1 / 4, 0, 0), 1, (1, 1, 1)),
    )
    ions = ParticleSet{3,T}(length(rows); q = 1, m = 3)
    for (p, (node, offset, weight, velocity)) in enumerate(rows), d = 1:3
        ions.x[d][p] = mesh.op.coordinates[d][node[d]] + T(offset[d]) * mesh.dx[d]
        ions.v[d][p] = velocity[d]
        ions.weight[p] = weight
    end
    before = map(copy, ions.v)
    power = Q[0 0 0 0 0; 1//4 1//2 1//8 0 0; 0 1//16 0 0 0]
    pending = zeros(Q, mesh.n)
    pending[2, 1, 1], pending[1, 1, 2] = 1 // 32, 1 // 64
    pending[1, 3, 1] = 1 // big(2)^200
    opening, exposure = copy(pending), Q(1 // 8)
    available = [pending[I] + exposure * power[I[1], I[2]] for I in CartesianIndices(pending)]

    left, opened, work = H._tah_ion_rf_apply!(ions, mesh, power, pending, exposure)
    @test pending == opening && isequal(opened, before)
    released = [CartesianIndex(2, 1, 1), CartesianIndex(2, 2, 2)]
    @test work.ideal == sum(available[released])
    available_after = copy(available)
    available_after[released] .= 0
    @test left == available_after
    @test map(v -> v[8:end], ions.v) == map(v -> v[8:end], before)

    hot = warmed(map(v -> v[1:3], before), ions.weight[1:3], 3, available[2, 1, 1])
    @test map(v -> v[1:3], ions.v) == map(v -> T.(v), hot)
    # The masses 9/4 and 15/8 of the groups part along the axis with the relative speed
    # sqrt(2W/mu).
    first_mass, second_mass = big(9 / 4), big(15 / 8)
    total = first_mass + second_mass
    speed = sqrt(2 * BigFloat(available[2, 2, 2]) * total / (first_mass * second_mass))
    expected = drift[3] .+ speed / total .* [second_mass, -first_mass, second_mass, -first_mass]
    @test ions.v[3][4:7] == T.(expected)
    @test map(v -> v[4:7], ions.v[1:2]) == map(v -> v[4:7], before[1:2])

    # The record holds the changes of the stored velocities, which are close to the ideal ones.
    masses = 3 .* Q.(ions.weight)
    change(f) = sum(masses .* (f(map(a -> Q.(a), ions.v)) .- f(map(a -> Q.(a), before))))
    @test work.stored == change(v -> sum(a -> a .^ 2, v)) / 2
    @test work.momentum == ntuple(d -> change(v -> v[d]), 3)
    @test abs(work.stored - work.ideal) <= 32 * eps(T)
    @test maximum(abs, work.momentum) <= 32 * eps(T)
end

@testset "The stored work has no systematic error in $T" for T in (Float32, Float64)
    rng = Xoshiro(11)
    for thermal in (0, 1 / 8)
        p = ParticleSet{3,T}(6; q = 1, m = 2)
        p.weight .= T[1, 2, 3, 1, 2, 3] ./ 4
        foreach(v -> v .= T(0.1) .+ T(thermal) .* randn(rng, T, 6), p.v)
        work = Q(1 // 10)
        receipt = H._tah_ion_rf_deposit!(p, collect(1:6), work, Q(p.m), map(copy, p.v))
        @test receipt.ideal == work
        # Correct rounding left less than 0.4 eps in an exact calculation over 300 seeds.
        errors = Float64.(abs.([receipt.stored - work; receipt.momentum...]) ./ 4eps(T))
        @test all(<=(1), errors)
    end
end

const STEP, SITE = 1 / 1024, (2, 2, 2)
# The launch lasts one and a half steps. All its power in the annulus goes to one ring of nodes.
const RATE, LIMIT = Q(1 // 16), 3Q(STEP) / 2
function source(envelope = nothing)
    power = zeros(Q, 3, 5)
    power[2, 2] = RATE
    # The third population, with the charge 3 and the mass 5, is the second one of the ray.
    receiver, shares = (3, 2, 3.0, 5.0), (Q(1 // 4), 3RATE, Q(1 // 64))
    geometry = H._tah_rf_geometry(ring())
    return H._TAHIonRFHeating{Float64}(geometry, receiver..., power, shares..., 1, envelope, LIMIT)
end
# One ion waits at the site. The other crosses into it along the torus in the third step.
function pair()
    mesh, markers = ring(), ParticleSet{3,Float64}(2; q = 3, m = 5)
    node = ntuple(d -> mesh.op.coordinates[d][SITE[d]], 3)
    foreach(d -> markers.x[d] .= node[d] + mesh.dx[d] / 8, 1:3)
    edge = (markers.x[1][1], markers.x[2][1], node[3] + mesh.dx[3] / 2)
    reach = mesh.dx[3] / 1024
    chord = to_cartesian(mesh, edge .+ (0, 0, reach)) .- to_cartesian(mesh, edge)
    speed = 1 / 4
    markers.x[3][2] = edge[3] + 5 / 2 * STEP * speed * reach / hypot(chord...)
    foreach((v, c) -> v .= (0, -speed * c / hypot(chord...)), markers.v, chord)
    markers.weight .= (2.0^-10, 2.0^-9)
    markers.id .= 101:102
    return markers
end
function stepped(count, ion_rf_heating = source())
    run = annulus(; others = [pair()], ion_rf_heating)
    foreach(_ -> step!(run..., STEP), 1:count)
    return run
end
report(run) = toroidal_annulus_diagnostics(run...).ion_rf_heating

@testset "The energy of a spent launch waits for a second ion" begin
    run, cold = stepped(0), stepped(0, nothing)
    moved((st, species)) = contents(st.beta, st.fields, species)
    for k = 1:2
        foreach(r -> step!(r..., STEP), (run, cold))
        # A single ion cannot take heat, so it moves as without heating.
        @test isempty(differences(moved(run), moved(cold)))
        result, exposure = report(run), min(k * Q(STEP), LIMIT)
        waiting = zeros(Q, 3, 5, 3)
        waiting[2, 2, :] .= exposure * RATE
        @test result.pending_energy == waiting
        @test iszero(result.cumulative_work.ideal)
        @test result.launch_reservoir.remaining_energy == (LIMIT - exposure) / 4
        partition = result.cumulative_partition
        @test partition.mapped_absorption == 3 * RATE * exposure
        @test partition.outside_absorption == exposure / 64
        @test partition.launched == exposure / 4
    end
    # No energy arrives in the third step, which releases the waiting share.
    foreach(r -> step!(r..., STEP), (run, cold))
    result, ions, twin = report(run), run[2][3], cold[2][3]
    @test iszero(result.last_exposure)
    @test result.last_work.ideal == result.cumulative_work.ideal == RATE * LIMIT
    @test iszero(result.pending_energy[SITE...]) && result.total_pending == 2 * RATE * LIMIT
    @test ions.x == twin.x
    @test map(p -> p.v, run[2][1:2]) == map(p -> p.v, cold[2][1:2])
    @test ions.v == map(v -> Float64.(v), warmed(twin.v, twin.weight, 5, RATE * LIMIT))
    @test iszero(toroidal_annulus_diagnostics(run...).accounting_defect)
end

@testset "Pending ion heat cannot move between sites before release" begin
    run = stepped(2)
    st = first(run)
    waiting = st.ion_rf_phase.pending
    intact = saved_state(run...)
    # In the next step only SITE has two ions. Moving its entire
    # balance to another valid site would suppress their thermal kick
    # while closing the same energy ledger.
    amount = waiting[SITE...]
    @test amount == RATE * LIMIT
    other = CartesianIndex(1, 1, 1)
    @test iszero(waiting[other])
    waiting[other], waiting[SITE...] = amount, 0
    @test sum(waiting) == 3amount
    for operation in (
        () -> step!(run..., zero(STEP)),
        () -> step!(run..., STEP),
        () -> report(run),
        () -> H._checkpoint_state(run...),
    )
        @test_throws "differs from the accepted receipt" operation()
    end
    waiting[other], waiting[SITE...] = 0, amount
    @test isempty(differences(saved_state(run...), intact))
    step!(run..., STEP)
    @test report(run).last_work.ideal == amount
    @test isempty(differences(saved_state(run...), saved_state(stepped(3)...)))
end

@testset "An opening balance must have reached its site" begin
    run = stepped(2)
    function move_heat(saved)
        changed = deepcopy(saved)
        phase = changed.ion_rf_phase
        amount = phase.opening_pending[SITE...]
        # Changing both grids keeps their totals and the latest kick intact.
        # The new site was never illuminated by the prescribed ray.
        for grid in (phase.opening_pending, phase.pending)
            grid[SITE...] -= amount
            grid[1, 2, 2] += amount
        end
        return changed
    end
    check_damage(run, "pending heat exceeds the site's supply" => move_heat)
    step!(run..., STEP)
    @test report(run).last_work.ideal == RATE * LIMIT

    # A live trace can change its map, but every sector received the
    # same supply at each site. Here a different sector retains each peak.
    grid = zeros(Q, 3, 5, 3)
    grid[1, 1, 1], grid[2, 2, 2] = 1, 2
    @test H._tah_ion_rf_pending_bounds(grid, Q(9)) === nothing
    @test_throws "toroidal sector supply" H._tah_ion_rf_pending_bounds(grid, Q(8))
end

@testset "Pending ion heat can only survive whole releases" begin
    # In sector 1 two markers take the first dose, then the fourth
    # marker crosses a radial cell boundary. The original pair first
    # takes heat in sector 2 at the end of the third step.
    function first_kick(heat = source(), dt = STEP)
        mesh, entering = ring(), pair()
        ions = ParticleSet{3,Float64}(4; q = 3, m = 5)
        for d = 1:3
            ions.x[d][1:2] .= entering.x[d]
            ions.v[d][1:2] .= entering.v[d]
            ions.x[d][3:4] .= mesh.op.coordinates[d][(2, 2, 1)[d]]
            ions.v[d][3:4] .= 0
        end
        ions.weight[1:2] .= entering.weight
        ions.weight[3:4] .= 1 / 128
        ions.id .= 101:104
        edge = (ions.x[1][4] + mesh.dx[1] / 2, ions.x[2][4], ions.x[3][4])
        reach = mesh.dx[1] / 1024
        chord = to_cartesian(mesh, edge .+ (reach, 0, 0)) .- to_cartesian(mesh, edge)
        speed = 1 / 4
        ions.x[1][4] = edge[1] - 1.5 * STEP * speed * reach / hypot(chord...)
        for d = 1:3
            ions.v[d][4] = speed * chord[d] / hypot(chord...)
        end
        run = annulus(; others = [ions], ion_rf_heating = heat)
        step!(run..., dt)
        return run
    end
    function split_dose(saved)
        changed = deepcopy(saved)
        phase = changed.ion_rf_phase
        dose = RATE * Q(STEP)
        @test phase.opening_pending[2, 2, :] == [0, dose, dose]
        @test iszero(phase.last_work.ideal)
        for grid in (phase.opening_pending, phase.pending)
            grid[2, 2, 1] += dose / 2
            grid[2, 2, 2] -= dose / 2
        end
        return changed
    end
    message = "pending heat needs more release intervals"
    # Each edit uses an even number of marker lattice ticks. Keep the
    # global ledger and most recent kick intact. The first kick's
    # post-rounding kinetic energy is still known at the next step.
    function change_work(delta)
        return function (saved)
            changed = put(x -> x + delta, :ion_rf_phase, :opening_work, :stored)(saved)
            return put(x -> x - delta, :rk_defect)(changed)
        end
    end
    small = Q(5 // 2^27)
    prior_momentum = put(x -> x + small, :ion_rf_phase, :opening_work, :momentum, 1)
    check_restart(
        first_kick,
        (st, species) -> step!(st, species, STEP);
        refused = [
            message => split_dose,
            "stored work exceeds" => change_work(Q(5)),
            "first work exceeds" => change_work(small),
            "first momentum exceeds" => prior_momentum,
        ],
    )
    # Replace one first-step release by three others of the same
    # combined energy. Four markers can serve at most two sites.
    power = zeros(Q, 3, 5)
    power[2, 2], power[1, 1] = RATE, RATE / 3
    heat = H._TAHIonRFHeating{Float64}(
        H._tah_rf_geometry(ring()),
        3,
        2,
        3.0,
        5.0,
        power,
        Q(1),
        4RATE,
        Q(1 // 64),
        Q(1),
        nothing,
        LIMIT,
    )
    early = first_kick(heat)
    step!(early..., STEP)
    function three_sites(saved)
        changed = deepcopy(saved)
        phase = changed.ion_rf_phase
        @test iszero(phase.last_work.ideal)
        for grid in (phase.opening_pending, phase.pending)
            total = sum(grid)
            grid[2, 2, 1] += RATE * Q(STEP)
            grid[1, 1, :] .-= (RATE / 3) * Q(STEP)
            @test minimum(grid) >= 0 && sum(grid) == total
        end
        return changed
    end
    check_damage(early, "more pairs of weighted markers" => three_sites)
    # With two previous steps there are four pairs in total. The
    # three partial doses still force all three releases into step one.
    step!(early..., STEP / 8)
    check_damage(early, "more pairs of weighted markers" => three_sites)
    run = first_kick()
    step!(run..., STEP)
    step!(run..., STEP)
    @test report(run).last_work.ideal == RATE * LIMIT

    # After two doses, keeping the totals and sharing the waiting heat
    # equally across two sectors would halve the first release. For the
    # ramp g(t) = t/STEP this would require a clock of STEP / sqrt(2).
    # For constant gain the first duration would fit but the second
    # would have to be STEP + prevfloat(STEP)/2, between two Float64s.
    ramp = H._tah_rf_envelope((times = (0, 2STEP), gains = (0, 2)), Float64)
    for (envelope, dt, reason) in (
        (ramp, STEP, "off the scheduled clock"),
        (nothing, prevfloat(STEP), "cannot fit two durations"),
    )
        function two_doses()
            run = first_kick(source(envelope), dt)
            step!(run..., STEP)
            return run
        end
        function average_sectors(saved)
            changed = deepcopy(saved)
            phase = changed.ion_rf_phase
            @test phase.opening_pending == phase.pending
            for grid in (phase.opening_pending, phase.pending)
                a, b = grid[2, 2, 1], grid[2, 2, 2]
                @test a < b == RATE * LIMIT
                grid[2, 2, 1] = grid[2, 2, 2] = (a + b) / 2
            end
            return changed
        end
        # Write after a short third step, before the next pair meets.
        check_restart(
            two_doses,
            (st, species) -> step!(st, species, st.step == 2 ? STEP / 4 : STEP);
            refused = [reason => average_sectors],
        )
    end

    # With three previous steps, two different partial balances identify
    # both boundaries. Moving half an ulp of dose puts them at δ and
    # prevfloat(STEP). Each is representable. The first two durations
    # are fixed, leaving 9STEP/8 + δ for the third, between two floats.
    flat = H._tah_rf_envelope((times = (0, 4STEP), gains = (1, 1)), Float64)
    for envelope in (nothing, flat)
        function three_doses()
            run = first_kick(source(envelope))
            step!(run..., STEP)
            step!(run..., STEP / 8)
            return run
        end
        function displace_boundaries(saved)
            changed = deepcopy(saved)
            phase = changed.ion_rf_phase
            δ = Q(STEP) - Q(prevfloat(STEP))
            @test phase.opening_pending == phase.pending
            @test Q(phase.opening) == 17Q(STEP) / 8
            for grid in (phase.opening_pending, phase.pending)
                grid[2, 2, 1] += RATE * δ
                grid[2, 2, 2] -= RATE * δ
            end
            return changed
        end
        check_restart(
            three_doses,
            (st, species) -> step!(st, species, st.step == 3 ? STEP / 8 : STEP);
            refused = ["releases cannot fit the saved clock" => displace_boundaries],
        )
    end

    # Three unequal positive balances cannot arise in two live doses.
    grid = zeros(Q, 3, 5, 3)
    grid[2, 2, :] = RATE * Q(STEP) .* [1 // 4, 1 // 2, 1]
    @test_throws message H._tah_ion_rf_pending_bounds(grid, 3RATE * Q(STEP), 2)
    @test H._tah_ion_rf_pending_bounds(grid, 3RATE * Q(STEP), 3) === nothing
    prescribed(steps) = H._tah_ion_rf_pending_bounds(grid, source(), Q(STEP), steps, Q(STEP))
    @test_throws message prescribed(2)
    @test prescribed(3) === nothing
    grid[2, 2, 1] /= 3
    @test_throws "off the timestep grid" prescribed(3)
end

@testset "Each live ion release requires its own marker pair" begin
    sites = H._tah_ion_rf_site_limit
    population = (; weight = [1.0, 0.0, 1.0, 1.0, 1.0, 0.0])
    @test sites(population, typemax(Int)) == 2big(typemax(Int))
    message = "more pairs of weighted markers"
    waiting = zeros(Q, 1, 1, 3)
    check(limit) = H._tah_ion_rf_pending_bounds(waiting, Q(3), 1; site_limit = limit)
    # With no waiting heat, the entire ring released.
    @test_throws message check(sites(population, 1))
    @test check(3) === nothing
    # Two sectors still hold their share, so only one pair is needed.
    waiting[1, 1, 2:3] .= 1
    @test_throws message check(0)
    @test check(1) === nothing
end

@testset "An excess live dose requires an unused suffix on the same ring" begin
    limit = H._tah_ion_rf_pending_bounds
    message = "more release intervals"
    for steps = 1:3
        waiting = zeros(Q, 1, 1, 3)
        waiting[1, 1, 1:steps] .= 1:steps
        @test limit(waiting, Q(3steps), steps) === nothing
        @test_throws message limit(waiting, Q(3steps + 3), steps)
        @test limit(waiting, Q(3steps + 3), steps + 1) === nothing
    end

    # The first ring retains its only dose at one sector. The other
    # two sectors released it. Any excess must go to the empty ring,
    # where all three sectors require their own marker pairs.
    waiting = zeros(Q, 1, 2, 3)
    waiting[1, 1, 3] = 1
    @test limit(waiting, Q(3), 1; site_limit = 2) === nothing
    @test_throws "more pairs" limit(waiting, Q(6), 1; site_limit = 4)
    @test limit(waiting, Q(6), 1; site_limit = 5) === nothing
    @test limit(waiting, Q(6), 2; site_limit = 3) === nothing
end

@testset "A plateau can spread one release dose over several steps" begin
    message = "more pairs of weighted markers"
    waiting = zeros(Q, 3, 5, 3)
    function check(profile, steps, elapsed, dose)
        heat = source(H._tah_rf_envelope(profile, Float64))
        return H._tah_ion_rf_pending_bounds(
            waiting,
            heat,
            Q(dose),
            steps,
            Q(elapsed),
            elapsed;
            pairs = 1,
        )
    end
    # Every sector released the final dose. A single pair must have
    # received that same dose at three different boundaries.
    constant = (times = (0, 4STEP), gains = (1, 1))
    for profile in (nothing, constant)
        @test_throws message check(profile, 3, STEP, STEP)
        @test check(profile, 3, 4STEP, LIMIT) === nothing
    end
    # The first three steps can end at STEP, 3STEP/2 and 2STEP.
    # All sectors must then take the final half dose in step four.
    plateau = (times = (0, STEP, 2STEP, 3STEP), gains = (1, 0, 0, 1))
    waiting[2, 2, :] .= RATE * Q(STEP) / 2
    @test_throws message check(plateau, 3, 3STEP, STEP)
    @test check(plateau, 4, 3STEP, STEP) === nothing
end

@testset "A release can fall anywhere on a zero-gain plateau, $T" for T in (Float32, Float64)
    pulse = (times = (0, 1, 2, 3), gains = (2, 0, 0, 1))
    schedule = H._tah_rf_envelope(pulse, T)
    times(dose) = H._tah_ion_rf_release_times(T, schedule, Q(dose))
    @test times(3 // 4) == (1 // 2, 1 // 2)
    @test times(1) == (1, 2)
    @test times(9 // 8) == (5 // 2, 5 // 2)
    @test_throws "off the scheduled clock" times(1 // 2)
    # A rational root may itself lie between two clock values.
    @test_throws "off the scheduled clock" times(5 // 9)
    @test H._tah_ion_rf_release_pair(T, Q(3), times(1)...)
    @test !H._tah_ion_rf_release_pair(T, Q(2) + Q(nextfloat(zero(T))), Q(2), Q(2))
    boundaries = [times(1), times(9 // 8)]
    @test H._tah_ion_rf_release_clock(T, boundaries, Q(3), T(3), true)
    # Accumulated duration and the represented clock can legitimately
    # differ. Here the second step advances the clock by one full spacing.
    tiny = 3Q(eps(T)) / 4
    t = Q(nextfloat(one(T)))
    boundaries = [(Q(1), Q(1)), (t, t)]
    @test H._tah_ion_rf_release_clock(T, boundaries, Q(3 // 2) + tiny, T(3 / 2) + eps(T), true)
end

@testset "A restart keeps the waiting energy" begin
    advance!(st, species) = step!(st, species, STEP)
    phase(new, path...) = put(new, :ion_rf_phase, path...)
    tick = Q(nextfloat(0.0))
    clock = "differs from the represented clock"
    check_damage(stepped(2), clock => phase(x -> x + tick, :elapsed))
    # The first file is written before the release, and the second one after it.
    check_restart(() -> stepped(1), advance!)
    check_restart(
        () -> stepped(2),
        advance!;
        refused = [
            "schema/phase" => put(raise, :schema),
            "ion RF phase differs" => phase(nothing),
            clock => phase(raise, :elapsed),
            clock => phase(x -> x + tick / 2, :elapsed),
            "invalid annular ion RF pending grid" => phase(-, :pending),
            "invalid annular ion RF endpoint work" => phase(-, :last_work, :ideal),
            "differ from mapped absorption" => phase(raise, :last_work, :ideal),
            "velocity differs from its population" => phase(nothing, :before),
            "ledger is inconsistent" => phase(raise, :last_work, :stored),
            "differ from replay" => phase(raise, :before, 1, 1),
        ],
    )
    unused = phase(map(copy, stepped(0)[2][3].v), :before)
    check_damage(stepped(1), "has an unused opening velocity" => unused)
end

@testset "Both RF sources share one clock" begin
    mesh = ring()
    geometry = H._tah_rf_geometry(mesh)
    density = fill(RATE, 3, 5)
    power = H._tah_rf_integrated_power(mesh, density)
    schedule = H._tah_rf_envelope((times = (0, 1), gains = (0, 0)), Float64)
    for envelope in (nothing, schedule)
        electron = H._AnnulusRFHeat{Float64}(geometry, density, 1, power, power, envelope, LIMIT)
        run = annulus(; others = [pair()], rf_heating = electron, ion_rf_heating = source())
        foreach(_ -> step!(run..., STEP), 1:3)
        @test iszero(toroidal_annulus_diagnostics(run...).accounting_defect)
        # A spent or silent launch cannot reveal the changed duration through its work.
        message = "electron and ion RF clocks differ"
        tick = Q(nextfloat(0.0))
        check_damage(run, message => put(x -> x + tick, :rf_elapsed))
        envelope === nothing && continue
        # Each opening rounds to the same endpoint after adding the last step.
        @test prevfloat(2STEP) + STEP == 3STEP
        check_damage(run, message => put(prevfloat, :rf_opening))
    end
end

@testset "A cold pair can approach the ion impulse bound in $T" for T in (Float32, Float64)
    ions = ParticleSet{3,T}(2; q = 1, m = 1)
    ions.weight .= (nextfloat(one(T)), one(T))
    fill!.(ions.v, zero(T))
    fill!(ions.v[3], T(-1.5))
    before = map(copy, ions.v)
    # Split one velocity spacing between two almost equal weights.
    # Only the lighter marker crosses its rounding midpoint.
    gap = Q(eps(T(1.5)))
    a = Q(ions.weight[1])
    dose = a * gap^2 / (2(a + 1))
    work = H._tah_ion_rf_deposit!(ions, [1, 2], dose, Q(1), before)
    @test work.ideal == dose
    @test work.momentum == (0, 0, -gap)
    @test sum(abs2, work.momentum) * a == 2(a + 1) * work.ideal
    twice = H._TAHIonRFWork(2dose, 2work.stored, map(x -> 2x, work.momentum))
    @test H._tah_ion_rf_opening_work(ions, work, 1) === nothing
    @test H._tah_ion_rf_opening_work(ions, twice, 2) === nothing
    @test_throws "momentum exceeds" H._tah_ion_rf_opening_work(ions, twice, 1)
end

@testset "Earlier ion work must come from represented marker velocities" begin
    # Step three released the heat. The latest kick in step four is zero.
    run = stepped(4)
    @test report(run).cumulative_work.ideal > 0 == report(run).last_work.ideal
    tick = Q(nextfloat(0.0))
    impulse = 5tick / 1024
    kinetic = impulse * tick / 2
    message = "differs from the marker velocity grid"
    prior(delta, field...) = put(x -> x + delta, :ion_rf_phase, :opening_work, field...)
    # Keep the full plasma energy ledger balanced after changing the work.
    function shifted(delta)
        compensate = put(x -> x - delta, :rk_defect)
        return saved -> compensate(prior(delta, :stored)(saved))
    end
    for delta in (1, 1 // 3, impulse / 2, impulse)
        check_damage(run, message => prior(delta, :momentum, 1))
    end
    for delta in (1, 1 // 3, kinetic / 2, kinetic)
        check_damage(run, message => shifted(delta))
    end
    # A change by five is an even integer number of momentum ticks.
    # It passes the velocity lattice but exceeds the energy budget.
    check_restart(
        () -> stepped(4),
        (st, species) -> step!(st, species, STEP);
        refused = ["momentum exceeds" => prior(5, :momentum, 1)],
    )
end

@testset "The ion exposure also uses two halves at material walls" begin
    run = annulus(; others = [pair()], ion_rf_heating = source(), particle_boundary = :specular)
    foreach(_ -> step!(run..., STEP), 1:3)
    change = put(x -> x + Q(nextfloat(0.0)), :ion_rf_phase, :elapsed)
    check_damage(run, "material half steps" => change)

    # The pair releases the middle sector's dose. Claim a further
    # release of one clock tick in sector one. Both maps, the opening
    # ideal work and the endpoint kick still balance, but such a first
    # step could not split into two represented halves.
    function odd_release(saved)
        dose = RATE * Q(nextfloat(0.0))
        changed = put(x -> x + dose, :ion_rf_phase, :opening_work, :ideal)(deepcopy(saved))
        phase = changed.ion_rf_phase
        for grid in (phase.opening_pending, phase.pending)
            grid[2, 2, 1] -= dose
        end
        return changed
    end
    flat = H._tah_rf_envelope((times = (0, 4STEP), gains = (1, 1)), Float64)
    scheduled =
        annulus(; others = [pair()], ion_rf_heating = source(flat), particle_boundary = :specular)
    for trial in (run, scheduled)
        while first(trial).step < 5
            step!(trial..., STEP)
        end
        check_damage(trial, "release differs from the material half steps" => odd_release)
    end

    # The plateau's endpoints cannot split, but a release at its
    # midpoint follows two represented half steps of two ticks each.
    tick = nextfloat(0.0)
    pulse = (times = (0, 3tick, 5tick, 8tick), gains = (2, 0, 0, 2))
    heat = source(H._tah_rf_envelope(pulse, Float64))
    waiting = zeros(Q, 3, 5, 3)
    waiting[2, 2, 1] = RATE * Q(3tick)
    @test H._tah_ion_rf_pending_bounds(
        waiting,
        heat,
        Q(6tick),
        2,
        Q(8tick),
        8tick;
        material = true,
    ) === nothing
end

@testset "Scheduled release intervals must split at a material wall, $T" for T in (Float32, Float64)
    # Near twice the smallest normal, the spacing is two ticks.
    # Two successive additions of three ticks round up to four ticks
    # each. Both projected clocks and the total are even, but neither
    # individual three-tick step can split at a material wall.
    tick = Q(nextfloat(zero(T)))
    first = Q(2floatmin(T))
    times = [(t, t) for t in (first, first + 4tick)]
    total, opening = first + 6tick, T(first + 8tick)
    clock = H._tah_ion_rf_release_clock
    @test clock(T, times, total, opening, true)
    @test !clock(T, times, total, opening, true; material = true)
    @test clock(T, times, Q(opening), opening, true; material = true)
end

@testset "The receiver must be the population of the ray" begin
    heavier = pair()
    heavier.m = 6
    heated(others...) = annulus(; others, ion_rf_heating = source())
    check_inputs(
        "requires a selected population" => () -> heated(),
        "charge and mass differ" => () -> heated(heavier),
    )
end
