# The time at which a particle changes its nearest grid node, and the jump of the longitudinal
# field when it takes its charge there.
using HybridPlasmaPIC, Test, Main.TestSupport
# The code of this file runs too rarely to be worth optimizing.
Base.Experimental.@compiler_options optimize = 0 compile = min infer = false
include("support/planar_ngp.jl")

# The largest part of the Fourier coefficients with the wave numbers k. The coefficient 1 and
# its conjugate are the only ones that have a derivative on three or four cells.
function amplitude(f, k = 1)
    n = length(f)
    coefficients = [sum(f .* cis.(-2pi / n * j .* (0:n-1))) / n for j in k]
    return maximum(c -> largest(reim(c)), coefficients)
end

@testset "A transfer of charge changes only the field in Gauss's law" begin
    transfers = (
        ([1, -1 / 2, -1 / 2], [-1 / 4, 1, -3 / 4]),
        ([1, -1 / 2, 1 / 4, -3 / 4], [0, 3 / 4, 1 / 2, -5 / 4]),
    )
    # Cells of size 2 double the field. Two of the scales lie at the ends of the number range.
    for (before, after) in transfers, scale in (1.0, 2.0^-1015, 2.0^1016)
        n = length(before)
        old, new = 2 .* field(before) .+ 1 / 2, 2 .* field(after) .+ 1 / 2
        input = (old, before, after)
        jump = empic1d_charge_jump(grid(n; cell = 2), map(f -> scale .* f, input)...)
        @test largest(jump.electric_after ./ scale .- new) <= 16eps()
        @test largest(jump.impulse ./ scale .- (old .- new)) <= 16eps()
        receipts = (
            jump.gauss.before => amplitude(before),
            jump.gauss.after => amplitude(after),
            jump.continuity => amplitude(after .- before),
            jump.excluded.impulse => amplitude(old .- new),
            jump.excluded.field => max(amplitude(old, 0:n-1), amplitude(new, 0:n-1)),
            jump.realness => largest(old .- new),
            jump.dc_charge.admission => max(largest(before), largest(after)),
        )
        for (receipt, size) in receipts
            @test Float64(receipt.scale / Q(scale)) ≈ size rtol = 16eps()
            @test receipt.residual <= 16eps() * receipt.scale
            @test receipt.bound == 64Q(eps()) * receipt.scale
        end
        work = map(value -> Float64(value / Q(scale)^2), jump.work)
        @test work.field_before ≈ sum(abs2, old)
        @test work.used ≈ sum(abs2, old) - sum(abs2, new) atol = 64eps()
        @test work.field_change ≈ -work.used atol = 64eps()
    end

    # An alternating density has no field on an even grid. The transform of 14 cells has rounding
    # errors, but they do not appear.
    jump = empic1d_charge_jump(grid(14), fill(0.3, 14), zeros(14), repeat([1.0, -1], 7))
    @test jump.electric_after == fill(0.3, 14) && jump.impulse == zeros(14)
    @test [(mode.index, mode.charge_delta) for mode in jump.excluded.modes] == [(1, 0), (8, 1)]
    # The record contains the change of the total charge, and what rounding leaves of the mean and
    # of the alternating part of the impulse.
    still, change = zeros(14), [1; 2; -2; zeros(11)]
    jump = empic1d_charge_jump(grid(14), still, still, change; charge_atol = 1)
    means = [sum(Q, jump.impulse), sum(Q, repeat([1, -1], 7) .* jump.impulse)] ./ 14
    @test jump.dc_charge.change == 1 // 14
    @test [mode.impulse for mode in jump.excluded.modes] == means
    @test jump.excluded.impulse.residual == largest(means) > 0
end

# One particle of unit charge and mass in uniform fields. Its acceleration is E + w*B. Lengths
# count cells of size 2, also in the velocities and in E.
function first_change(x, u, T = Float64; w = 0, E = 0, B = 0, h = 1, owners = nothing, options...)
    species = [particles([x], [u]; w = [w], T, cell = 2)]
    fields = fill(T(2 * E), 4), fill(T(B), 4)
    return empic1d_ngp_localize(grid(4, T; cell = 2), species, owners, fields..., h; options...)
end

# The same for an interval of the length 1/2 whose exact end is not a number.
function inexact_change(source_gap; E = 0.0)
    fields, budget = (fill(E, 4), zeros(4)), H._EMPIC1DNGPLocalizationBudget(100, 1)
    return H._empic1d_ngp_localize(
        grid(),
        [particles([0], [1])],
        nothing,
        fields...,
        1 / 2,
        budget;
        mobile = [true],
        h_min = 1 / 2,
        position_atol = 0,
        position_rtol = 8eps(),
        clock_atol = 0,
        clock_rtol = 8eps(),
        source_gap,
    )
end

@testset "The first change of a node is found to the last bit" begin
    # The end of the cell, the time to reach it, and how often the search needs a position.
    # Only a particle that slows down could reach both ends of its cell.
    exact = [
        (0, 1, (;), 1 // 2, 1 // 2, 1),
        (0, -3, (;), -1 // 2, 1 // 6, 1),
        (0, 0, (; E = 4), 1 // 2, 1 // 2, 1),
        (0, 0, (; w = -2, B = 2), -1 // 2, 1 // 2, 1),
        (0, 3 / 2, (; E = -2), 1 // 2, 1 // 2, 2),
        (0, 1 / 2, (;), 1 // 2, 1 // 1, 1),
        (1 / 2, 1, (; owners = [[1]]), 1 // 2, 0 // 1, 0),
    ]
    for (x, u, options, cut, time, evaluations) in exact
        plan = first_change(x, u; max_evaluations = max(evaluations, 1), options...)
        low, high = plan.phase.bracket
        @test only(plan.phase.roots).exact == time && plan.duration == low
        @test low <= time <= high <= nextfloat(low) && (low == high) == (Float64(time) == time)
        @test only(plan.crossings).direction == sign(cut)
        @test plan.phase.evaluations == evaluations
        position = only(only(plan.phase.positions).heun)
        lifted = (position.wrapped, position.lifted, position.winding)
        @test lifted == (2mod(cut, 4), 2cut, fld(cut, 4))
    end
    # The particle starts at rest or slows down, and the time is irrational.
    for T in (Float32, Float64), (u, E) in ((0, 2), (2, -2))
        plan = first_change(0, u, T; E)
        low, high = plan.phase.bracket
        travel(t) = u * Q(t) + E * Q(t)^2 / 2
        @test high == nextfloat(low) && travel(low) < 1 // 2 < travel(high)
        position = only(only(plan.phase.positions).heun)
        @test position.wrapped == 1 && position.pin == 1 - 2travel(low)
    end
    # The interval ends 2^-60 after t = 1/2, and the change occurs at half of this time.
    plan = inexact_change(1 // 2 + Q(2)^-60; E = -2.0^-58)
    @test plan.phase.bracket == (1 / 2, nextfloat(1 / 2))
    # The particle turns round before the end of its cell.
    plan = first_change(0, 1; E = -2, h = 3 / 4)
    @test isempty(plan.crossings) && plan.phase.bracket === nothing && plan.duration == 3 / 4
    euler, heun = map(only, only(plan.phase.positions))
    @test (euler.ideal, heun.ideal) == (3 // 2, 3 // 8) && heun.wrapped == 3 / 8

    # Two particles change their nodes at the same irrational time and the first one later.
    species, E = [particles([2, 0, 5 / 4], [1 / 2, 0, 0])], [2.0, 1, 0, 0]
    plan = empic1d_ngp_localize(grid(), species, nothing, E, zeros(4), 1; max_crossings = 3)
    @test [(row.particle, row.direction) for row in plan.crossings] == [(2, 1), (3, 1)]
    @test plan.phase.root_candidates == 3
end

crossing(particle, id, direction; population = 1) =
    (; population, particle, id = UInt64(id), direction)

# In cells of size 2 all densities are half of the charges, and a field is the same as in unit
# cells that hold these charges.
@testset "A particle takes its charge to the next node" begin
    g, mobile = grid(; cell = 2), [true, false]
    pair, fixed = charged_pair()
    pair.id .= [11, 12]
    plan = empic1d_ngp_localize(g, [pair, fixed], nothing, zeros(4), zeros(4), 2; mobile)
    @test plan.duration == 1 && plan.crossings == [crossing(1, 11, 1), crossing(2, 12, -1)]
    pair.x[1] .= [1, 7]
    jump = empic1d_charge_jump(g, zeros(4), [pair, fixed], plan)
    @test jump.owners_after == [[2, 4], [1]] && 2 .* jump.ideal_charge_delta == [-2, 1, 0, 1]
    @test [(row.from, row.to) for row in jump.crossings] == [(1, 2), (1, 4)]
    @test (jump.charge_before, 2 .* jump.charge_after) == (zeros(4), [-2, 1, 0, 1])
    @test largest(jump.electric_after .- field([-2, 1, 0, 1])) <= 4eps()

    # Both markers reached a cut at the same time. Either single crossing
    # would satisfy the charge and field checks by itself.
    partial = deepcopy(plan)
    pop!(partial.crossings)
    @test_throws "crossing group differs" empic1d_charge_jump(g, zeros(4), [pair, fixed], partial)
    pop!(partial.phase.roots)
    @test_throws "crossing group differs" empic1d_charge_jump(g, zeros(4), [pair, fixed], partial)
    wrong = deepcopy(plan)
    wrong.crossings[2] = first(wrong.crossings)
    @test_throws "crossing group differs" empic1d_charge_jump(g, zeros(4), [pair, fixed], wrong)
    reordered = deepcopy(plan)
    reverse!(reordered.crossings)
    again = empic1d_charge_jump(g, zeros(4), [pair, fixed], reordered)
    @test again.owners_after == jump.owners_after && again.electric_after == jump.electric_after
    @test reordered.crossings == reverse(plan.crossings)

    # A uniform background or a zero total can replace the fixed charge, or nothing does.
    choices = (((; background_charge = -1 / 4), 1 / 2), ((; neutralize = true), 1 / 2), ((;), 0))
    for (options, uniform) in choices
        E, owners = field([2, 0, 0, 0]), [[1, 1]]
        jump = empic1d_charge_jump(g, E, [pair], owners, reverse(plan.crossings); options...)
        @test 2 .* jump.charge_before == [2, 0, 0, 0] .- uniform
        @test [row.particle for row in jump.crossings] == [1, 2]
        @test largest(jump.electric_after) <= 4eps()
    end
    # The sum 2^53 + 1 is no number. The other cells take what its rounding removes.
    crowd = particles([0, 0, 1, 2, 3], zeros(5); weight = [2.0^53, 1, 1, 1, 1])
    density, none = [2.0^53, 5 / 4, 5 / 4, 5 / 4], empty(plan.crossings)
    jump = empic1d_charge_jump(grid(), field(density), [crowd], nothing, none)
    @test jump.charge_before == density

    # Between two nodes a particle belongs to the upper one unless its owner is known.
    E, change = field([-1, 1, 0, 0]), [crossing(2, 12, -1)]
    jump = empic1d_charge_jump(g, E, [pair, fixed], nothing, change; mobile)
    @test jump.owners_after == [[2, 4], [1]]
    @test largest(jump.electric_after .- field([-2, 1, 0, 1])) <= 4eps()
end

@testset "Ambiguous events, inconsistent charges and invalid input are rejected" begin
    change(x, u; options...) = () -> first_change(x, u; options...)
    # The last pair of events differs by less than the spacing of the numbers.
    group(x, u, E; options...) =
        () -> empic1d_ngp_localize(grid(), [particles(x, u)], nothing, E, zeros(4), 1; options...)
    check_inputs(
        "reached a grazing event" => change(0, 2; E = -4),
        "reached a grazing event" => change(1 / 2, 0; E = 1, owners = [[1]]),
        "reverses or lacks an outgoing velocity" => change(0, -1 / 8; E = 4),
        "events overlap at grid time precision" => group([0, 2], [0, sqrt(1 / 2)], [2.0, 0, 0, 0]),
        "crossing budget exhausted" => group([0, 0], [1, 1], zeros(4); max_crossings = 1),
        "event is below h_min" => change(0, 3; h_min = 1 / 4),
        "exceeds its clock bound" => change(0, 3; clock_rtol = 0),
        "pin exceeds its position bound" => change(0, 3; position_rtol = 0),
        "not uniquely lifted for population 1 row 1" => change(1 / 2, 1),
        "localization budgets must be positive" => change(0, 1; max_crossings = 0),
        "horizon requires dt = 0 or" => change(0, 1; h = floatmin()),
        "before conversion" =>
            change(0, 1; h = prevfloat(BigFloat(2floatmin())), h_min = 2floatmin()),
        "accepted time bounds" => change(0, 1; h = 1 / 8, h_min = 1 / 4),
        "h_min requires dt = 0 or" => change(0, 1; h_min = floatmin()),
        "before conversion" => change(0, 1; h_min = prevfloat(BigFloat(2floatmin()))),
        "exceeds its exact source gap" => () -> inexact_change(Q(1 // 4)),
        "horizon cannot be enclosed" => () -> inexact_change(Q(2)^1024),
        "horizon cannot be enclosed" => () -> inexact_change(Q(floatmax()) + 1),
        "mobility rows differ" => change(0, 1; mobile = [true, true]),
        "fields must match the grid" => group([0], [1], zeros(3)),
        "fields must be finite" => change(0, 1; B = NaN),
        "position atol must remain represented" => change(0, 1; position_atol = big"1e-400"),
        "relative tolerances must be below one" => change(0, 1; clock_rtol = 1),
        "planar velocities and fixed rows" => change(0, 1; mobile = [false]),
        "periodic half-open box" => change(4, 1),
        "owner populations differ" => change(0, 1; owners = [[1], [1]]),
        "owner rows differ" => change(0, 1; owners = [[1, 1]]),
        "does not touch its represented position" => change(0, 1; owners = [[3]]),
    )
    exhausted = ArgumentError("planar NGP localization evaluation budget exhausted")
    @test_throws exhausted first_change(0, 3 / 2; E = -2, max_evaluations = 1)

    pair, fixed = particles([1 / 2, 7 / 2], [1, -1]), particles([0], [0]; q = -2)
    pair.id .= [11, 12]
    both, moving, nodes = [pair, fixed], [true, false], [[1, 1], [1]]
    event(rows...; g = grid(), owners = nodes, sets = both, mobile = moving) =
        () -> empic1d_charge_jump(g, zeros(g.n), sets, owners, collect(rows); mobile)
    single(ps, g = grid()) = event(; g, owners = nothing, sets = [ps], mobile = [true])
    start, still, short, tilted = charged_pair(), zeros(4), deepcopy(both), deepcopy(both)
    resize!(short[1].x[1], 1)
    fill!(tilted[1].v[3], 1)
    localize(horizon) =
        empic1d_ngp_localize(grid(), start, nothing, still, still, horizon; mobile = moving)
    complete(plan, sets = both; g = grid()) = () -> empic1d_charge_jump(g, still, sets, plan)
    check_inputs(
        "a population, row, ID and signed direction" => event(crossing(1, 11, 2)),
        "does not select a mobile particle" => event(crossing(1, 1, 1; population = 2)),
        "repeats a particle" => event(crossing(1, 11, 1), crossing(1, 11, 1)),
        "particle identity differs" => event(crossing(1, 12, 1)),
        "an exact cut and outgoing velocity" => event(crossing(1, 11, -1)),
        "disagrees with the incoming owner" => event(crossing(1, 11, 1); owners = [[2, 1], [1]]),
        "mobility rows differ" => event(; mobile = [true]),
        "species vector must use one-based axes" =>
            event(; sets = view([pair, pair, fixed], Base.IdentityUnitRange(2:3))),
        "charges must be finite" => single(particles([0], [0]; q = Inf)),
        "weights must be finite and nonnegative" => single(particles([0], [0]; weight = -1)),
        "event density cannot be stored" => single(particles([0], [0]; q = 2, weight = floatmax())),
        "at least two finite periodic cells" => single(particles([0], [0]), grid(1)),
        "power-of-two periodic spacing" => single(particles([0], [0]), grid(; cell = 3 / 4)),
        "jump grid differs" => complete(localize(1); g = grid(; cell = 2)),
        "jump requires a crossing" => complete(localize(1 / 4)),
        "jump populations differ" => complete(localize(1), [pair]),
        "particle array x1 must use one-based axes" => complete(localize(1), short),
        "particle array x1 must use one-based axes" => event(; sets = short),
        "planar velocities and fixed rows" => complete(localize(1), tilted),
        "differ from the accepted endpoint" => complete(localize(1), [fixed, pair]),
    )

    function transfer(after; before = zeros(4), E = zeros(4), g = grid(), options...)
        return () -> empic1d_charge_jump(g, E, before, after; options...)
    end
    huge, step, leaking = floatmax(), [1e300, -1e300, 0, 0], grid()
    leaking.ik[1][1] = 1im
    check_inputs(
        "failed DC charge" => transfer([1.0, 0, 0, 0]),
        "failed range continuity" => transfer([1.0, -1, 0, 0]; rtol = 0),
        "failed incoming electric Gauss" => transfer(zeros(4); E = [1.0, 0, 0, 0]),
        # The large field hides the impulse, or rounds it to a change of its mean.
        "failed outgoing electric Gauss" => transfer([1.0, -1, 0, 0]; E = fill(2.0^60, 4)),
        "failed null field" =>
            transfer([1.1, 0, -1.1, 0]; E = fill(2.0^53, 4), charge_atol = 10, rtol = 2.0^-60),
        "charge spectrum cannot be stored" =>
            transfer([huge, 0, -huge, 0]; before = [-huge, 0, huge, 0]),
        "impulse spectrum cannot be stored" => transfer(step; g = grid(; cell = 2.5e9)),
        "jump field cannot be stored" => transfer(step; E = fill(huge, 4)),
        "must match the planar grid" => transfer(zeros(3)),
        "jump inputs must be finite" => transfer(fill(NaN, 4)),
        "tolerances must remain represented" => transfer(zeros(4); charge_atol = big"1e-400"),
        "rtol must be below one" => transfer(zeros(4); rtol = 1),
        "a finite planar Fourier operator" => transfer(zeros(4); g = leaking),
    )
    without_subnormals() do
        check_inputs(
            "NGP localization requires nearest rounding" => change(0, 1),
            "NGP events require nearest rounding" => event(),
            "charge jump requires nearest rounding" => transfer(zeros(4)),
        )
    end
end
