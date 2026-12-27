# Walls that reflect ions, take a part of their weight, or act behind a thin potential step.
using HybridPlasmaPIC, Random, Test, Main.TestSupport
const H = HybridPlasmaPIC
const Q = H._exact_rational
# The code of this file runs too rarely to be worth optimizing.
Base.Experimental.@compiler_options optimize = 0 compile = min infer = false

const LENGTHS, STEP, CHARGE, MASS = (2.0, 3.0), 1 / 8, 2.0, 3.0
once(law, x) = H._from_exact(law.T, x)

# Follow one ion from wall to wall. At each arrival the wall keeps the fraction f of the
# weight, and the ion returns with the rest, rounded once. An ion whose normal energy does
# not exceed the potential energy of the step turns around in front of the wall.
function follow(x, u, w, law)
    events, left = NamedTuple[], Q(STEP)
    while !iszero(u)
        side = u > 0 ? 2 : 1
        flight = ((side == 2 ? Q(LENGTHS[1]) : Q(0)) - x) / u
        flight <= left || break
        blocked = Q(MASS) * u^2 / 2 <= Q(CHARGE) * law.potential[side]
        kept = blocked ? w : Q(once(law, w * (1 - law.fraction[side])))
        push!(events, (; side, u, w, kept, blocked))
        iszero(kept) && return (; events, side, x, u, w)
        x, u, w, left = x + u * flight, -u, kept, left - flight
    end
    return (; events, side = 0, x = x + u * left, u, w)
end

# What some events took from the ions: their number, mass, charge, momentum and energy.
function taken(events, v)
    mass(e) = Q(MASS) * (e.w - e.kept)
    total(f) = sum(f, events; init = Q(0))
    lost, vy, vz = total(mass), Q(v[2]), Q(v[3])
    momentum = (total(e -> mass(e) * e.u), lost * vy, lost * vz)
    kinetic = total(e -> mass(e) * (e.u^2 + vy^2 + vz^2) / 2)
    return [length(events), lost, Q(CHARGE) / Q(MASS) * lost, momentum..., kinetic]
end

# The receipts of one wall in the order of the stored records. First the reflections, then
# the absorbed parts of the reflected ions, and last the energies on both sides of the step.
function receipt(side, path, v, law)
    own = filter(e -> e.side == side, path.events)
    total(f, list) = sum(f, list; init = Q(0))
    fraction, back = law.fraction[side], filter(e -> e.kept > 0, own)
    blocked = filter(e -> e.blocked, own)
    struck = filter(e -> 0 < fraction < 1 && !e.blocked, back)
    rounding(e) = Q(MASS) * abs(e.kept - e.w * (1 - fraction))
    landed = path.side == 0 && !isempty(own) && last(path.events).side == side
    shift = landed ? Q(once(law, path.x)) - path.x : Q(0)
    collected = taken(own, v)
    normal = total(e -> Q(MASS) * (e.w - e.kept) * e.u^2 / 2, own)
    work = -law.potential[side] * collected[3]
    return [
        length(back),
        total(e -> 2 * Q(MASS) * e.kept * e.u, back),
        shift,
        abs(shift),
        taken(filter(e -> e.kept < e.w, back), v)...,
        total(e -> Q(MASS) * e.w, struck),
        total(rounding, struck),
        0 < fraction < 1 ? length(own) - length(back) : 0,
        length(blocked),
        total(e -> Q(CHARGE) * e.w, blocked),
        total(e -> Q(MASS) * e.w * e.u^2 / 2, blocked),
        normal,
        normal + work,
        collected[end] + work,
        work,
    ]
end

# Positions and speeds on a coarse lattice start on a wall, or arrive at it exactly at the end
# of the step or exactly with the energy of the potential step. The other ions need rounding,
# because many of them start with more binary places than their last position can hold. The
# smallest weight vanishes if half of it is absorbed and stays if a quarter is absorbed. A few
# ions leave the lower edge so slowly that their last position is rounded to the upper edge,
# and a few others start on the right wall with a small speed.
function ion(rng, T, k)
    lattice = iseven(k)
    x = lattice ? (rand(rng, 0:8) / 4, rand(rng, 0:11) / 4) : (2rand(rng, T)^2, 3rand(rng, T))
    v = lattice ? 2 .* rand(rng, -20:20, 3) : 24 .* randn(rng, T, 3)
    k % 16 == 0 && ((x, v) = ((x[1], 0), (v[1], -1e-30, v[3])))
    k % 16 == 1 && ((x, v) = ((2, x[2]), (1 / 2, v[2], v[3])))
    return T.(x), Tuple(T.(v)), k % 5 == 0 ? nextfloat(zero(T)) : rand(rng, T)
end

# All numbers of a record in the order of its fields.
numbers(x::Number) = [x]
numbers(x) = reduce(vcat, (numbers(getfield(x, i)) for i = 1:nfields(x)))

exact(value) = value === :absorbing ? Q(1) : value in (:specular, nothing) ? Q(0) : Q(value)

# Send ions of the second of two species through one step and compare each of them, the
# receipts of all walls and the total loss with the sums over the single arrivals.
function check_law(boundary, potential = (nothing, nothing); T = Float64, numbered = 1:100)
    walls = H._open_hall_ion_boundary(boundary, T, 64; sheath_potential = potential)
    law = (; T, fraction = map(exact, boundary), potential = map(exact, potential))
    rng, ions = Xoshiro(17), ParticleSet{2,T}(0; q = CHARGE, m = MASS)
    box = (T(STEP), Q(STEP), T.(LENGTHS), walls)
    ledger, exits = H._open_hall_empty_ion_wall(walls, 4), [H._OpenHallExchange() for _ = 1:4]
    expected, lost = [zeros(Rational{BigInt}, 21) for _ = 1:4], zeros(Rational{BigInt}, 7)
    for k in numbered
        x, v, w = ion(rng, T, k)
        path = follow(Q(x[1]), Q(v[1]), Q(w), law)
        moved = H._open_hall_advance_ion!(ledger, 2, ions, x, v, w, box...)
        @test moved.face == path.side && moved.weight == path.w
        @test moved.velocity == (path.u, v[2], v[3])
        if path.side == 0
            y = once(law, mod(Q(x[2]) + Q(v[2]) * Q(STEP), Q(LENGTHS[2])))
            @test moved.position == (once(law, path.x), y == LENGTHS[2] ? 0 : y)
        else
            event = H._open_hall_event(ions, moved.weight, moved.velocity)
            exits[2+path.side] = H._open_hall_exchange_add(exits[2+path.side], event)
        end
        foreach(side -> expected[2+side] += receipt(side, path, v, law), 1:2)
        lost += taken(path.events, v)
    end
    if ledger !== nothing
        for (row, sums) in zip(ledger, expected)
            @test numbers(row) == sums[eachindex(numbers(row))]
        end
    end
    exited = foldl(H._open_hall_exchange_add, exits)
    loss = H._open_hall_wall_loss(exited, ledger)
    @test loss.count == exited.count && numbers(loss)[2:end] == lost[2:end]
    run = (; walls, ledger, exits, count = length(numbered), extent = T(LENGTHS[1]))
    @test validate(run) === nothing
    return run
end

validate(run, scalars = [(1.0, 1.0), (CHARGE, MASS)]) =
    H._open_hall_validate_ion_wall(run.walls, run.ledger, run.exits, run.extent, run.count, scalars)

@testset "Compact only the old ions, in order, after the kick" for T in (Float32, Float64)
    walls = H._open_hall_ion_boundary((:specular, :absorbing), T, 64)
    box = (T(STEP), Q(STEP), T.(LENGTHS), walls)
    ledger = H._open_hall_empty_ion_wall(walls, 4)
    exits = [H._OpenHallExchange() for _ = 1:4]
    old = ParticleSet{2,T}(5; q = CHARGE, m = MASS)
    old.x[1] .= (1.875, 0.125, 0.5, 2, 0.25)
    old.x[2] .= (1, 1, 2.875, 1, 1)
    old.weight .= 1:5
    old.tag .= 11:15
    before = contents(old)
    # The sixth slot is reserved for a birth. Reading it as an ion would give an extra exit.
    kicked = ParticleSet{2,T}(6; q = CHARGE, m = MASS)
    for (dest, src) in
        zip((kicked.x..., kicked.weight, kicked.tag), (old.x..., old.weight, old.tag))
        copyto!(dest, src)
    end
    kicked.x[1][6], kicked.x[2][6] = 2, 1
    kicked.v[1] .= (2, -2, 1, 8, 0, 4)
    kicked.v[2][3] = 2
    n = H._open_hall_compact_ions!(kicked, exits, ledger, 2, old, box...)
    @test contents(old) == before
    @test n == 3
    @test kicked.id[1:n] == kicked.weight[1:n] == [2, 3, 5]
    @test kicked.tag[1:n] == [12, 13, 15]
    @test kicked.x[1][1:n] == [0.125, 0.625, 0.25]
    @test kicked.x[2][1:n] == [1, 0.125, 1]
    @test kicked.v[1][1:n] == [2, 1, 0]
    @test kicked.v[2][1:n] == [0, 2, 0]
    @test map(r -> r.contacts, ledger) == [0, 0, 1, 0]
    @test ledger[3].normal_impulse == -24
    @test map(r -> r.count, exits) == [0, 0, 0, 2]
    @test numbers(exits[4]) == [2, 15, 10, 102, 0, 0, 390]

    # The interior path should not box per-particle tuples or dispatch on the wall law.
    interior = ParticleSet{2,T}(128; q = CHARGE, m = MASS)
    fill!(interior.x[1], 0.25)
    fill!(interior.x[2], 0.375)
    fill!(interior.v[1], 0.5)
    candidate = deepcopy(interior)
    @test allocations(H._open_hall_compact_ions!, candidate, exits, ledger, 2, interior, box...) ==
          0
    @test all(==(0.375), candidate.x[1])
end

@testset "Every wall law equals the sum over its single contacts" begin
    check_law((:absorbing, :absorbing))
    check_law((:specular, :specular))
    check_law((:absorbing, 0))
    check_law((:specular, 1))
    check_law((1 / 4, :specular))
    check_law((:absorbing, 1 / 2))
    check_law((1 / 4, 1 / 2))
    # A potential of 3v^2/4 turns ions up to the normal speed v.
    check_law((:absorbing, :absorbing), (12, 48))
    check_law((1 / 4, 1 / 2), (108, -30))
    # This small potential turns only the slow ions.
    check_law((1 / 2, :specular), (nothing, 1 / 4))
    check_law((:specular, :absorbing), (-60, 0))
    # Every fifth ion has the smallest weight, so these receipts are tiny.
    check_law((1 / 4, 1 / 2), (108, -30); numbered = 5:5:200)
    check_law((:specular, :specular); T = Float32)
    check_law((1 / 4, 1 / 2), (108, -30); T = Float32)
end

# Replace some fields of a record.
with(x::NamedTuple; changes...) = typeof(x)(merge(x, (; changes...)))
with(x; changes...) =
    typeof(x)((get((; changes...), f, getfield(x, f)) for f in fieldnames(typeof(x)))...)

@testset "Receipts that no wall can produce are refused" begin
    mirror, half = check_law((:specular, :specular)), check_law((:absorbing, 0))
    partial, single = check_law((1 / 4, 1 / 2)), check_law((1 / 4, :specular))
    sheath, repelling = check_law((1 / 4, 1 / 2), (108, 108)), check_law((1, 0), (108, -12))
    tiny = check_law((1, 1), (12, 48); numbered = 5:5:200)
    replaced(list, slot, value) = [i == slot ? value : list[i] for i in eachindex(list)]
    function damaged(run, slot, change)
        row = run.ledger[slot]
        return merge(run, (; ledger = replaced(run.ledger, slot, with(row; change(row)...))))
    end
    absorbed(row; changes...) = (; absorbed = with(row.absorbed; changes...))
    # Ions with the total mass m and the total momentum p have at least the energy p^2/(2m), along
    # the normal and also across it. Leave only p^2/(2.5m) in one of the two directions.
    function divided(row, axes)
        ions = row.wall.absorbed
        least = 2 // 5 * sum(abs2, ions.momentum[axes]) / ions.mass
        normal = axes == 1:1 ? least : ions.kinetic - least
        return (collected_normal_energy = normal, material_normal_energy = normal + row.sheath_work)
    end
    # Ions push a wall outwards, also if it takes a part of them. This impulse pulls the right one.
    pulled(wall) = (; reflection = with(wall.reflection; normal_impulse = -1))
    infinite, face_law = big(1) // 0, "violates its face law"
    barrier, balance = "violates its normal energy barrier", "reversible work do not close"
    rows = [
        ("scalar must be finite", mirror, 4, row -> (; normal_impulse = infinite)),
        ("invalid impulse", mirror, 3, row -> (; normal_impulse = 1)),
        ("invalid impulse", mirror, 4, row -> (; normal_impulse = -1)),
        ("invalid impulse", partial, 4, pulled),
        ("invalid impulse", sheath, 4, row -> (; wall = with(row.wall; pulled(row.wall)...))),
        ("invalid impulse", mirror, 4, row -> (; normal_position_rounding = 1)),
        ("invalid impulse", mirror, 4, row -> (; absolute_normal_position_rounding = 1)),
        ("requires a specular contact", half, 3, row -> (; contacts = 1)),
        ("imbalance exceeds", mirror, 4, row -> (; contacts = row.contacts + 200)),
        ("scalar must be finite", partial, 4, row -> (; incident_mass = infinite)),
        ("exchange has invalid", partial, 4, row -> absorbed(row; kinetic = 0)),
        (face_law, partial, 4, row -> (; incident_mass = row.incident_mass + 1)),
        # One rounding of the kept half loses at most eps/4 of the incident weight.
        (face_law, partial, 4, row -> (; absolute_mass_rounding = eps() / 3 * row.incident_mass)),
        (face_law, partial, 4, row -> (; depletions = row.depletions + 1)),
        (face_law, partial, 4, row -> absorbed(row; charge = 0)),
        (face_law, partial, 4, row -> absorbed(row; count = 1000)),
        (face_law, partial, 3, row -> absorbed(row; momentum = (0, 0, 0))),
        (face_law, partial, 4, row -> absorbed(row; momentum = (0, 0, 0))),
        ("requires a fractional face", single, 4, row -> (; incident_mass = 1)),
        (face_law, sheath, 4, row -> (; wall = with(row.wall; depletions = 1000))),
        ("scalar must be finite", sheath, 4, row -> (; material_energy = infinite)),
        (barrier, sheath, 4, row -> (; blocked_contacts = 1000)),
        (barrier, sheath, 4, row -> (; blocked_normal_energy = 109 * row.blocked_charge)),
        (barrier, sheath, 4, row -> (; blocked_normal_energy = 0)),
        (barrier, repelling, 3, row -> (; blocked_charge = 0, blocked_normal_energy = 0)),
        (
            barrier,
            repelling,
            3,
            row -> (; blocked_normal_energy = row.blocked_normal_energy / 1000),
        ),
        (barrier, repelling, 3, row -> (; blocked_contacts = row.blocked_contacts - 1)),
        (barrier, repelling, 4, row -> (; blocked_charge = 1)),
        (balance, sheath, 4, row -> (; sheath_work = 0)),
        (balance, sheath, 4, row -> (; material_normal_energy = row.material_energy)),
        (balance, sheath, 4, row -> (; material_energy = row.material_energy + 1)),
        (balance, sheath, 4, row -> divided(row, 1:1)),
        (balance, sheath, 4, row -> divided(row, 2:3)),
    ]
    for (message, run, slot, change) in rows
        @test_throws message validate(damaged(run, slot, change))
    end
    # With one contact for each ion and one ion for each reflection, none is left for the exits.
    function crowded(run, potential)
        walls = H._open_hall_ion_boundary((1 / 4, 1 / 2), Float64, 1; sheath_potential = potential)
        return merge(run, (; walls, count = sum(row -> first(numbers(row)), run.ledger)))
    end
    # Ions that leave through a wall move towards it.
    function reversed(run, slot)
        exit = with(run.exits[slot]; momentum = .-run.exits[slot].momentum)
        return merge(run, (; exits = replaced(run.exits, slot, exit)))
    end
    without(run) = merge(run, (; ledger = run.ledger[1:3]))
    escaped = replaced(mirror.exits, 4, H._OpenHallExchange(1, 0, 0, (0, 0, 0), 0))
    check_inputs(
        "requires an ion boundary" => () -> validate(merge(mirror, (; walls = nothing))),
        "wall receipt per species and x face" => () -> validate(without(mirror)),
        "partial-absorption receipt per species" => () -> validate(without(partial)),
        "sheath receipt per species" => () -> validate(without(sheath)),
        "cannot carry an ion exit" => () -> validate(merge(mirror, (; exits = escaped))),
        "at least one supplied ion" => () -> validate(merge(mirror, (; count = 0))),
        "material receipts exceed" => () -> validate(crowded(partial, nothing)),
        "sheath receipts exceed" => () -> validate(crowded(sheath, (108, 108))),
        face_law => () -> validate(reversed(partial, 4)),
        balance => () -> validate(reversed(tiny, 3)),
        balance => () -> validate(reversed(tiny, 4)),
        "ion wall layouts differ" =>
            () -> H._open_hall_ion_wall_add(mirror.ledger, without(mirror).ledger),
        "partial ion wall layouts differ" =>
            () -> H._open_hall_ion_wall_add(partial.ledger, without(partial).ledger),
    )
end

@testset "The number of contacts is limited, and invalid wall laws are refused" begin
    function law(boundary; limit = 8, T = Float64, potential = nothing)
        return H._open_hall_ion_boundary(boundary, T, limit; sheath_potential = potential)
    end
    @test law((:absorbing, 1)) === nothing
    @test law((0, :absorbing); potential = (0, nothing)) == (:specular, :absorbing)
    # Starting at 1/4, an ion reaches the left wall after 1/4 and every other wall after 2. Its
    # charge and mass are one. Its receipt must be valid even if it uses all allowed contacts.
    function fly(walls, speed, weight = 1.0; start = 1 / 4)
        ions, ledger = ParticleSet{2,Float64}(0), H._open_hall_empty_ion_wall(walls, 2)
        ion, exits = ((start, 0.0), (speed, 0.0, 0.0), weight), [H._OpenHallExchange() for _ = 1:2]
        box = (STEP, Q(STEP), LENGTHS, walls)
        moved = H._open_hall_advance_ion!(ledger, 1, ions, ion..., box...)
        event = H._open_hall_event(ions, moved.weight, moved.velocity)
        moved.face == 0 || (exits[moved.face] = event)
        receipt = (; walls, ledger, exits, count = 1, extent = LENGTHS[1])
        @test validate(receipt, [(1.0, 1.0)]) === nothing
        return moved
    end
    partial(limit) = law((1 / 2, 1 / 2); limit)
    sheath(limit, drop = 1) = law((1 / 2, :absorbing); limit, potential = (drop, 0))
    @test fly(partial(3), -40.0).weight == 1 / 8
    @test fly(sheath(1), -8.0).weight == 1 / 2 && fly(sheath(2), -20.0).face == 2
    # At the end of the step this ion arrives with exactly the energy 2 of the potential step.
    turned = fly(sheath(1, 2), -2.0)
    @test (turned.weight, turned.velocity[1]) == (1, 2)
    # Walls that take a part of the weight do not remove ions without weight.
    for (walls, speed) in ((partial(3), -40.0), (sheath(1), -8.0), (sheath(1, 2), -2.0))
        @test fly(walls, speed, 0.0).face == 0
    end
    # The last position 3/2 - 2^-53 and the kept weights 1/2 + 2^-54 and 3/2 of the smallest
    # number lie halfway between two numbers. So these receipts hold the largest possible errors.
    quarter, tiny = law((1 / 4, 1 / 4)), nextfloat(0.0)
    @test fly(law((0, 0)), -12.0; start = 2.0^-53).position[1] == 3 / 2
    @test fly(quarter, -8.0, nextfloat(2 / 3)).weight == 1 / 2
    @test fly(quarter, -8.0, 2tiny).weight == 2tiny
    pair, fraction = "one left and one right face law", "or a fraction in [0, 1]"
    check_inputs(
        "partial ion absorption exceeds" => () -> fly(partial(2), -40.0),
        "ion sheath exceeds" => () -> fly(sheath(1), -20.0),
        pair => () -> law((:absorbing,)),
        pair => () -> law(:absorbing),
        fraction => () -> law((:open, 0)),
        fraction => () -> law((0, 3 / 2)),
        fraction => () -> law((0, NaN)),
        "inside (0, 1) at grid precision" => () -> law((0, prevfloat(1.0)); T = Float32),
        "partial ion absorption requires a positive" => () -> partial(0),
        "ion sheath requires a positive" => () -> sheath(0),
        "nonnegative Int-sized integer" => () -> partial(-1),
        "requires a left/right pair" => () -> law((0, 0); potential = (1,)),
        "must be finite and real" => () -> law((0, 0); potential = (Inf, 0)),
        "potential disappears" => () -> law((0, 0); potential = (0, 1e-60), T = Float32),
    )
end
