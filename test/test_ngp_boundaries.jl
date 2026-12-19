module NGPBoundaryTests
using HybridPlasmaPIC, Test, Random, LinearAlgebra
include("empic_controller_replay_fixture.jl")
using .EMPICControllerReplayFixture: control
const H = HybridPlasmaPIC
const Q = Rational{BigInt}
# NGP rounding is generic in the float type; Float64 covers every tie policy.
const T = Float64
exact_node(s) = floor(Int, Q(s) + Q(1, 2))

@testset "NGP nearest-node rounding boundaries" begin
    rng = MersenneTwister(918211)
    points = T[zero(T), -zero(T), nextfloat(zero(T)), -nextfloat(zero(T))]
    for center = -32:32
        tie = T(center) + T(0.5)
        append!(points, (prevfloat(tie), tie, nextfloat(tie)))
    end
    # Cover transitions where fractional nodes cease to be representable.
    for exponent = 0:precision(T)
        x = ldexp(one(T), exponent)
        append!(points, (prevfloat(x), x, nextfloat(x), -prevfloat(x), -x, -nextfloat(x)))
    end
    for _ = 1:1024
        push!(points, ldexp(T(2rand(rng) - 1), rand(rng, -32:32)))
    end
    @test all(s -> H._stencil1d(NGP(), s) === (exact_node(s), (one(T),)), points)
    for invalid in (T(Inf), T(-Inf), T(NaN), floatmax(T))
        @test_throws InexactError H._stencil1d(NGP(), invalid)
    end
    # A tie at an even cell distinguishes upward ties from nearest-even.
    @test exact_node(T(0.5)) != round(Int, T(0.5))
    @test exact_node(prevfloat(T(0.5))) != floor(Int, prevfloat(T(0.5)) + T(0.5))
end

@testset "NGP public coupling shares nearest-node policy" begin
    for D = 1:3
        cells = ntuple(d -> 4d, D)
        g = FourierGrid(cells, T.(cells)) # Unit cell volume makes moment oracles exact.
        ps = ParticleSet{D,T}(2; q = T(-2), m = T(2))
        ps.weight .= one(T)
        field = reshape(T.(1:prod(cells)), cells)
        vector_field = ntuple(c -> T(c) .* field, 3)
        out = zeros(T, 2)
        vector_out = ntuple(_ -> zeros(T, 2), 3)
        deposited = zeros(T, cells)
        expected = zeros(T, cells)
        moment = ntuple(_ -> zeros(T, cells), 3)
        pressure = ntuple(_ -> zeros(T, cells), 6)
        values = T[1, 2]
        for center = 0:3, neighbor in (-1, 0, 1)
            tie = T(center) + T(0.5)
            s = neighbor < 0 ? prevfloat(tie) : neighbor > 0 ? nextfloat(tie) : tie
            foreach(x -> fill!(x, s), ps.x)
            foreach(c -> fill!(ps.v[c], T(c)), 1:3)
            before = (map(copy, ps.x), map(copy, ps.v), copy(ps.weight), copy(field), copy(values))
            index = CartesianIndex(ntuple(d -> mod(exact_node(s), cells[d]) + 1, D))
            fill!(expected, zero(T))
            expected[index] = T(3)
            deposit_scalar!(deposited, ps, values, g, NGP())
            @test deposited == expected
            @test sum(deposited) == sum(values)
            deposit_scalar_threaded!(deposited, ps, values, g, NGP())
            @test deposited == expected
            gather_scalar!(out, field, ps, g, NGP())
            @test out == fill(field[index], 2)
            @test dot(vec(field), vec(deposited)) == dot(values, out)
            gather_vector!(vector_out, vector_field, ps, g, NGP())
            @test all(c -> vector_out[c] == fill(T(c) * field[index], 2), 1:3)
            density!(deposited, ps, g, NGP())
            expected[index] = T(2)
            @test deposited == expected
            momentum!(moment, ps, g, NGP())
            @test all(c -> moment[c] == T(c) .* expected, 1:3)
            current!(moment, ps, g, NGP())
            @test all(c -> moment[c] == ps.q * T(c) .* expected, 1:3)
            @test isequal(before, (ps.x, ps.v, ps.weight, field, values))
            foreach(c -> setindex!(ps.v[c], -T(c), 2), 1:3)
            pressure_tensor!(pressure, ps, g, NGP())
            for (component, (i, j)) in enumerate(((1, 1), (2, 2), (3, 3), (1, 2), (1, 3), (2, 3)))
                @test pressure[component] == T(2i * j) .* expected
            end
        end
    end
end

# Non-finite NGP rejection is covered with the other shapes in test_deposit.jl.
@testset "NGP half-cell ties translate by one cell" begin
    for D = 1:3
        n = ntuple(_ -> 4, D)
        g = FourierGrid(n, ntuple(_ -> T(4), D))
        ps = ParticleSet{D,T}(1)
        foreach(x -> fill!(x, T(0.5)), ps.x)
        out = zeros(T, n)
        values = T[1]
        original = copy(deposit_scalar!(out, ps, values, g, NGP()))
        for axis = 1:D
            ps.x[axis][1] += one(T)
            deposit_scalar!(out, ps, values, g, NGP())
            @test out == circshift(original, ntuple(d -> d <= axis ? 1 : 0, D))
        end
    end
end

# Two unit charges leave node 1 in opposite directions over a fixed charge of -2.
# The density change (-2, 1, 0, 1) is -cos(pi*x/2) plus a Nyquist part, and only the
# first part drives a current, so the impulse is sin(pi*x/2)/(pi/2).
@testset "A planar NGP node crossing has a closed-form field jump" begin
    for T in (Float32, Float64)
        g, field, half = FourierGrid((4,), (T(4),)), zeros(T, 4), T(1 / 2)
        pair, fixed = ParticleSet{1,T}(2), ParticleSet{1,T}(1; q = -2)
        foreach(ps -> fill!(ps.x[1], 0), (pair, fixed))
        pair.v[1] .= (1, -1)
        pair.id .= (11, 12)
        species, mobile = [pair, fixed], [true, false]
        plan = empic1d_ngp_localize(g, species, nothing, field, field, one(T); mobile)
        # At unit speed both cross the half-node cuts after half a time unit.
        @test plan.duration == half && [row.exact for row in plan.phase.roots] == [1 // 2, 1 // 2]
        @test all(iszero, pair.x[1])

        pair.x[1] .= (half, T(7 / 2))
        jump = empic1d_charge_jump(g, field, species, plan)
        @test jump.owners_after == [[2, 4], [1]] && jump.charge_delta == [-2, 1, 0, 1]
        @test maximum(abs, jump.impulse .- [0, 2 / pi, 0, -2 / pi]) <= 8eps(T)
        @test jump.electric_after == -jump.impulse
        energy = sum(x -> Rational{BigInt}(x)^2, jump.electric_after) / 2
        @test jump.work.field_change == energy == -jump.work.used

        # The same crossings by hand, then the same charges without particles.
        crossing(particle, id, direction) = (; population = 1, particle, id = UInt64(id), direction)
        rows, owners = [crossing(2, 12, -1), crossing(1, 11, 1)], [[1, 1], [1]]
        @test isequal(empic1d_charge_jump(g, field, species, owners, rows; mobile), jump)
        @test_throws "repeats a particle" empic1d_charge_jump(
            g,
            field,
            species,
            owners,
            [rows[1], rows[1]];
            mobile,
        )
        direct = empic1d_charge_jump(g, field, zeros(T, 4), T[-2, 1, 0, 1])
        @test direct.impulse == jump.impulse && direct.electric_after == jump.electric_after

        # Without a field the charges coast to the cuts, so a trial ends in this jump.
        fill!(pair.x[1], 0)
        fields = (Ex = field, Ey = field, Bz = field)
        proposal = merge(control(T; hmax = one(T)), (domain = :ngp_planar_one_sided_v1,))
        trial = empic1d_ngp_trial(g, species, nothing, fields, one(T), proposal; mobile)
        @test trial.smooth.dt == half && trial.jump.impulse == jump.impulse
        @test trial.phase.fields.Ex == jump.electric_after
        @test trial.phase.owners == jump.owners_after && trial.phase.charge == jump.charge_after
        @test trial.phase.time == trial.phase.source_time == half
        @test trial.phase.species[1].x[1] == [half, T(7 / 2)]
        @test all(iszero, pair.x[1]) && all(iszero, field)

        # The jump field 2/pi then slows both charges evenly for another eighth.
        macro_step(args...; keys...) = empic1d_ngp_macro(g, args..., proposal; mobile, keys...)
        whole = macro_step(species, nothing, fields, T(5 / 8))
        x, v = 5 / 8 - 1 / 64pi, 1 - 1 / 4pi
        moved = whole.phase.species[1]
        @test maximum(abs, moved.x[1] .- [x, 4 - x]) <= 8eps(T)
        @test maximum(abs, moved.v[1] .- [v, -v]) <= 8eps(T)
        @test isapprox(Float64(whole.work.kinetic_after), v^2; atol = 16eps(T))
        @test isempty(whole.rejected) && whole.phase.source_time == whole.source_finish == 5 // 8

        # Stopping at the jump and continuing from the returned phase changes nothing.
        phase = macro_step(species, nothing, fields, half).phase
        clock = (; phase.time, phase.source_time, phase.elapsed, phase.next_h)
        rest = (phase.species, phase.owners, phase.fields, T(1 / 8))
        last_phase = macro_step(rest...; clock..., charge_before = phase.charge).phase
        @test last_phase.species[1].x == moved.x && last_phase.species[1].v == moved.v
        @test isequal(last_phase.fields, whole.phase.fields)
        @test last_phase.source_time == last_phase.elapsed == 5 // 8
    end
end
end
