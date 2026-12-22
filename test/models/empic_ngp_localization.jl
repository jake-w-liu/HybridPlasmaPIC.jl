# The time at which a particle changes its nearest grid node, and the jump of the longitudinal
# field when it takes its charge there.
using HybridPlasmaPIC, Test, Main.TestSupport
# The code of this file runs too rarely to be worth optimizing.
Base.Experimental.@compiler_options optimize = 0 compile = min infer = false

const Q = Rational{BigInt}
grid(n = 4, T = Float64) = FourierGrid((n,), (T(n),))
largest(f) = maximum(abs, f)

function particles(x, u; w = zero(u), q = 1, T = Float64)
    ps = ParticleSet{1,T}(length(x); q)
    foreach(copyto!, (ps.x[1], ps.v[1], ps.v[2]), (x, u, w))
    return ps
end

# On three or four cells of unit size, a central difference divided by 2*sin(2pi/n) is the
# derivative of every mode, except for the mean and the alternating part, which it cannot see.
# It also inverts itself, so this is the field of a density.
function field(density)
    n = length(density)
    return (circshift(density, 1) .- circshift(density, -1)) ./ (4pi / n * sin(2pi / n))
end

# The larger part of the only other Fourier coefficient on such a grid.
function amplitude(density)
    n = length(density)
    c = sum(density .* cis.(-2pi / n .* (0:n-1))) / n
    return max(abs(real(c)), abs(imag(c)))
end

@testset "A transfer of charge changes only the field in Gauss's law" begin
    transfers = (
        ([1, -1 / 2, -1 / 2], [-1 / 4, 1, -3 / 4]),
        ([1, -1 / 2, 1 / 4, -3 / 4], [0, 1 / 2, 1 / 2, -1]),
    )
    # Two of the scales lie at the ends of the number range.
    for (before, after) in transfers, scale in (1.0, 2.0^-1015, 2.0^1016)
        n = length(before)
        old, new = field(before) .+ 1 / 2, field(after) .+ 1 / 2
        jump = empic1d_charge_jump(grid(n), scale .* old, scale .* before, scale .* after)
        @test largest(jump.electric_after ./ scale .- new) <= 8eps()
        @test largest(jump.impulse ./ scale .- field(before .- after)) <= 8eps()
        receipts = (jump.gauss.before, jump.gauss.after, jump.continuity)
        for (receipt, density) in zip(receipts, (before, after, after .- before))
            @test Float64(receipt.scale / Q(scale)) ≈ amplitude(density) rtol = 8eps()
            @test receipt.residual <= 16eps() * receipt.scale
        end
        work = map(value -> Float64(value / Q(scale)^2), jump.work)
        @test work.used ≈ (sum(abs2, old) - sum(abs2, new)) / 2 atol = 8eps()
        @test work.field_change ≈ -work.used atol = 8eps()
    end

    # An alternating density has no field on an even grid.
    jump = empic1d_charge_jump(grid(), fill(0.3, 4), zeros(4), [1.0, -1, 1, -1])
    @test jump.electric_after == fill(0.3, 4) && jump.impulse == zeros(4)
    @test [(mode.index, mode.charge_delta) for mode in jump.excluded.modes] == [(1, 0), (3, 1)]
end

# One particle of unit charge and mass in uniform fields. Its acceleration is E + w*B.
function first_change(x, u, T = Float64; w = 0, E = 0, B = 0, h = 1, owners = nothing, options...)
    species, fields = [particles([x], [u]; w = [w], T)], (fill(T(E), 4), fill(T(B), 4))
    return empic1d_ngp_localize(grid(4, T), species, owners, fields..., h; options...)
end

@testset "The first change of a node is found to the last bit" begin
    # The end of the cell and the time to reach it.
    exact = [
        (0, 1, (;), 1 // 2, 1 // 2),
        (0, -3, (;), -1 // 2, 1 // 6),
        (0, 0, (; E = 4), 1 // 2, 1 // 2),
        (0, 0, (; w = -2, B = 2), -1 // 2, 1 // 2),
        (0, 3 / 2, (; E = -2), 1 // 2, 1 // 2),
        (0, 1 / 2, (;), 1 // 2, 1 // 1),
        (1 / 2, 1, (; owners = [[1]]), 1 // 2, 0 // 1),
    ]
    for (x, u, options, cut, time) in exact
        plan = first_change(x, u; options...)
        low, high = plan.phase.bracket
        @test only(plan.phase.roots).exact == time && plan.duration == low
        @test low <= time <= high <= nextfloat(low) && (low == high) == (Float64(time) == time)
        @test only(plan.crossings).direction == sign(cut)
        position = only(only(plan.phase.positions).heun)
        lifted = (position.wrapped, position.lifted, position.winding)
        @test lifted == (mod(cut, 4), cut, fld(cut, 4))
    end
    # The particle starts at rest or slows down, and the time is irrational.
    for T in (Float32, Float64), (u, E) in ((0, 2), (2, -2))
        plan = first_change(0, u, T; E)
        low, high = plan.phase.bracket
        travel(t) = u * Q(t) + E * Q(t)^2 / 2
        @test high == nextfloat(low) && travel(low) < 1 // 2 < travel(high)
        position = only(only(plan.phase.positions).heun)
        @test position.wrapped == 1 / 2 && position.pin == 1 // 2 - travel(low)
    end
    # The particle turns round before the end of its cell.
    plan = first_change(0, 1; E = -2, h = 3 / 4)
    @test isempty(plan.crossings) && plan.phase.bracket === nothing && plan.duration == 3 / 4
    euler, heun = map(only, only(plan.phase.positions))
    @test (euler.ideal, heun.ideal) == (3 // 4, 3 // 16) && heun.wrapped == 3 / 16

    # Two particles change their nodes at the same irrational time and a third one later.
    species = [particles([0, 5 / 4, 2], [0, 0, 1 / 2])]
    plan = empic1d_ngp_localize(grid(), species, nothing, [2.0, 1, 0, 0], zeros(4), 1)
    @test [(row.particle, row.direction) for row in plan.crossings] == [(1, 1), (2, 1)]
    @test plan.phase.root_candidates == 3
end

crossing(particle, id, direction; population = 1) =
    (; population, particle, id = UInt64(id), direction)

@testset "A particle takes its charge to the next node" begin
    g, mobile = grid(), [true, false]
    pair, fixed = particles([0, 0], [1, -1]), particles([0], [0]; q = -2)
    pair.id .= [11, 12]
    plan = empic1d_ngp_localize(g, [pair, fixed], nothing, zeros(4), zeros(4), 1; mobile)
    @test plan.duration == 1 / 2 && plan.crossings == [crossing(1, 11, 1), crossing(2, 12, -1)]
    pair.x[1] .= [1 / 2, 7 / 2]
    jump = empic1d_charge_jump(g, zeros(4), [pair, fixed], plan)
    @test jump.owners_after == [[2, 4], [1]] && jump.ideal_charge_delta == [-2, 1, 0, 1]
    @test [(row.from, row.to) for row in jump.crossings] == [(1, 2), (1, 4)]
    @test (jump.charge_before, jump.charge_after) == (zeros(4), [-2, 1, 0, 1])
    @test largest(jump.electric_after .- field([-2, 1, 0, 1])) <= 4eps()

    # A uniform background or a zero total can replace the fixed charge.
    for options in ((; background_charge = -1 / 2), (; neutralize = true))
        E, owners = field([2, 0, 0, 0]), [[1, 1]]
        jump = empic1d_charge_jump(g, E, [pair], owners, plan.crossings; options...)
        @test jump.charge_before == [3 / 2, -1 / 2, -1 / 2, -1 / 2]
        @test largest(jump.electric_after) <= 4eps()
    end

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
        "reached a grazing event" => change(0, 1; E = -1),
        "reached a grazing event" => change(1 / 2, 0; E = 1, owners = [[1]]),
        "reverses or lacks an outgoing velocity" => change(0, -1 / 8; E = 4),
        "events overlap at grid time precision" => group([0, 2], [0, sqrt(1 / 2)], [2.0, 0, 0, 0]),
        "crossing budget exhausted" => group([0, 0], [1, 1], zeros(4); max_crossings = 1),
        "evaluation budget exhausted" => change(0, 0; E = 2, max_evaluations = 1),
        "event is below h_min" => change(0, 3; h_min = 1 / 4),
        "exceeds its clock bound" => change(0, 3; clock_rtol = 0),
        "pin exceeds its position bound" => change(0, 3; position_rtol = 0),
        "not uniquely lifted for population 1 row 1" => change(1 / 2, 1),
        "localization budgets must be positive" => change(0, 1; max_crossings = 0),
        "horizon requires dt = 0 or" => change(0, 1; h = floatmin()),
        "accepted time bounds" => change(0, 1; h = 1 / 8, h_min = 1 / 4),
        "h_min requires dt = 0 or" => change(0, 1; h_min = floatmin()),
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

    pair, fixed = particles([1 / 2, 7 / 2], [1, -1]), particles([0], [0]; q = -2)
    pair.id .= [11, 12]
    both, moving, nodes = [pair, fixed], [true, false], [[1, 1], [1]]
    event(rows...; g = grid(), owners = nodes, sets = both, mobile = moving) =
        () -> empic1d_charge_jump(g, zeros(g.n), sets, owners, collect(rows); mobile)
    heavy, spoiled = particles([0], [0]; q = 2), particles([0], [0]; q = Inf)
    heavy.weight .= floatmax()
    negative = particles([0], [0])
    negative.weight .= -1
    single(ps, g = grid()) = event(; g, owners = nothing, sets = [ps], mobile = [true])
    start, still = [particles([0, 0], [1, -1]), fixed], zeros(4)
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
        "charges must be finite" => single(spoiled),
        "weights must be finite and nonnegative" => single(negative),
        "event density cannot be stored" => single(heavy),
        "at least two finite periodic cells" => single(particles([0], [0]), grid(1)),
        "power-of-two periodic spacing" => single(particles([0], [0]), FourierGrid((4,), (3.0,))),
        "jump grid differs" => complete(localize(1); g = FourierGrid((4,), (8.0,))),
        "jump requires a crossing" => complete(localize(1 / 4)),
        "jump populations differ" => complete(localize(1), [pair]),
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
        "impulse spectrum cannot be stored" => transfer(step; g = FourierGrid((4,), (1e10,))),
        "jump field cannot be stored" => transfer(step; E = fill(huge, 4)),
        "must match the planar grid" => transfer(zeros(3)),
        "jump inputs must be finite" => transfer(fill(NaN, 4)),
        "tolerances must remain represented" => transfer(zeros(4); charge_atol = big"1e-400"),
        "rtol must be below one" => transfer(zeros(4); rtol = 1),
        "a finite planar Fourier operator" => transfer(zeros(4); g = leaking),
    )
end
