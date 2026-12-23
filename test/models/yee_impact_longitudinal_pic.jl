# Clouds that bounce between the ends of a closed line.
using HybridPlasmaPIC, Test, Main.TestSupport
# The code of this file runs too rarely to be worth optimizing.
Base.Experimental.@compiler_options optimize = 0 compile = min infer = false
include("support/yee_longitudinal.jl")

function start(ps; left = 0, walls = (1, 1), contacts = 1, options...)
    st = YeeImpactLongitudinalPIC(
        YeeGrid((4,), (1.0,));
        shape = YeeTriangularCloud(1 / 8),
        left_plate_charge = left,
        normal_restitution = walls,
        max_contact_clusters = contacts,
        options...,
    )
    return init!(st, ps), ps
end

"Place and velocity of a free particle after `t`, and what each wall got: hits, momentum, heat."
function bounce(x, v, t, walls)
    hits, momentum, heat = [0, 0], [Q(0), Q(0)], [Q(0), Q(0)]
    while true
        side = v < 0 ? 1 : 2
        until = iszero(v) ? t : v < 0 ? -x / v : (1 - x) / v
        until < t || return x + v * t, v, hits, momentum, heat
        out = -Q(walls[side]) * v
        hits[side] += 1
        momentum[side] += v - out
        heat[side] += (v^2 - out^2) / 2
        x, v, t = Q(side - 1), out, t - until
    end
end

@testset "Free particles bounce, $(case.contacts) contacts in a step" for case in (
    (; v = (-1, 1, 0), dt = 0.5, walls = (1, 1), contacts = 1),
    (; v = (-1, 1, 0), dt = 0.5, walls = (0.5, 0.75), contacts = 1),
    (; v = (-4, 1, 0), dt = 1.0, walls = (0.5, 1), contacts = 3),
    # The third particle hits the right wall and then the left one. The first contact of the
    # other wall comes at the middle of a wide bracket.
    (; v = (-1, 0.25, 5), dt = 0.5, walls = (0.75, 1), contacts = 5),
)
    (; v, dt, walls, contacts) = case
    x = (0.25, 0.75, 0.5)
    st, ps = start(population(Float64, x, v); walls, contacts)
    before = deepcopy([ps])
    ends = [bounce(Q(a), Q(b), Q(dt), walls) for (a, b) in zip(x, v)]
    hits, momentum, heat = (Tuple(sum(e -> e[k], ends)) for k = 3:5)
    step!(st, ps, dt)
    @test ps.x[1] ≈ Float64.(first.(ends)) rtol = 32eps()
    @test ps.v[1] == getindex.(ends, 2)
    d = check_energies(
        st,
        ps,
        before,
        zeros(4);
        work = Q(0),
        defect = kinetic(ps) - kinetic(before) + sum(heat),
        received = sum(heat),
    )
    @test (d.last_wall_count, d.cumulative_wall_count) == (hits, hits)
    @test (d.last_wall_impulse, d.cumulative_wall_impulse) == (momentum, momentum)
    @test (d.wall_work_transfer, d.cumulative_wall_heat) == (heat, heat)
    @test iszero(d.last_electric_impulse) && all(iszero, d.wall_charge_transfer)
    @test all(iszero, d.gauss_residual)
end

@testset "Every particle feels the exact field of its cloud" begin
    # Places on the walls, beside a wall, near a node, where a cloud reaches a wall, and between.
    places = ([0, nextfloat(0.0), 0.7 / 3, 0.1], [0.3, 0.6, 0.65, 0.7])
    species = [population(Float64, x) for x in places]
    line = (; g = YeeGrid((3,), (0.7,)), shape = YeeTriangularCloud(0.1))
    for Ex in ([0.1, -3, 7e5], [floatmin(), 0, 2], zeros(3))
        gathered = zeros(Q, 8)
        H._yee_cloud_gather!(gathered, Ex, species, line.g, line.shape)
        @test gathered == pull.(Ref(line), Ref(Ex), reduce(vcat, places))
    end
end

@testset "A contact early in a step is resolved" begin
    st, ps = start(population(Float64, [3 / 64], [-3.875]))
    step!(st, ps, 0.25)
    @test ps.x[1] ≈ [3.875 / 4 - 3 / 64] rtol = 32eps()
end

@testset "A charged particle bounces, restitution $e" for e in (1, 0.5)
    charged = population(Float64, [1 / 128, 0.5], [-1, 0]; q = 1, weight = (1, 1 / 128))
    st, ps = start(charged; left = -2, walls = (e, 1))
    before, E0 = deepcopy([ps]), copy(st.fields.E[1])
    step!(st, ps, 1 / 64)
    stage = st._stage[]
    s = stage.roots[only(stage.contacts).bracket].hi
    # The time of the contact solves the quadratic law of the first interval.
    @test 0 < s < 1 // 64
    @test abs(1 // 128 - s + pull(st, E0, 1 / 128) * s^2 / 2) <= Q(eps()) / 8
    turned, E1, I1 = interval(st, before, E0, s)
    @test turned[1].x[1][1] == 0
    incoming = Q(turned[1].v[1][1])
    outgoing = Q(Float64(-e * incoming))
    turned[1].v[1][1] = outgoing
    after, E2, I2 = interval(st, turned, E1, 1 // 64 - s)
    @test same([ps], after)
    @test st.fields.E[1] == E2
    @test st.last_impulse[1] == Float64.(Q.(I1) .+ Q.(I2))
    given = work(st, E0, E1, I1) + work(st, E1, E2, I2)
    heat = (incoming^2 - outgoing^2) / 2
    gain = kinetic(ps) - kinetic(before)
    defect = gain + heat - given
    d = check_energies(st, ps, before, E0; work = given, defect, received = heat)
    @test d.last_wall_count == (1, 0)
    @test d.last_wall_impulse == (incoming - outgoing, 0)
    @test d.wall_work_transfer == (heat, 0)
    momentum(ps) = sum(Q.(ps.weight) .* Q.(ps.v[1]))
    @test d.last_electric_impulse == momentum(ps) - momentum(before[1]) + incoming - outgoing
    @test d.gauss_residual == Float64.(gauss(st, [ps], E2, Q(-2), 2 - sum(Q, ps.weight)))
    # The next step has no contact.
    step!(st, ps, 1 / 64)
    d = diagnose(st, ps)
    @test (d.last_wall_count, d.cumulative_wall_count) == ((0, 0), (1, 0))
    @test (d.wall_work_transfer, d.cumulative_wall_heat) == ((0, 0), (heat, 0))
end

@testset "The field returns a particle to the wall it left, side $side" for side = 1:2
    # A weightless particle beside a wall feels half the field of the plates, which is 2 here. It
    # falls for the time t, returns after another t with half the speed and leaves again.
    t = 2.0^-12
    x, q = side == 1 ? (t^2, 1) : (1 - t^2, -1)
    ps = population(Float64, [x], [0]; q, weight = 0)
    st, ps = start(ps; left = -4, walls = (0.5, 0.5), contacts = 2)
    step!(st, ps, 9t / 4)
    # The force grows by less than 16 t^2 of itself over the distance t^2 from the wall.
    @test abs(ps.x[1][1] - (side - 1)) ≈ t^2 / 16 rtol = 2.0^-18
    @test abs(ps.v[1][1]) < 2.0^-18 * t
    @test diagnose(st, ps).last_wall_count == (side == 1 ? (2, 0) : (0, 2))
end

@testset "Contacts keep the second order, and the error stays below its bound" begin
    # Both particles reach the left wall, at different times.
    charged() = population(Float64, [1, 3] ./ 128, [-1, -1]; q = 1, weight = (1, 0.25))
    both() = start(charged(); left = -2, walls = (0.75, 1), contacts = 2)
    one, coarse..., fine = finals(both, 1 / 32, (1, 4, 8, 16, 64))
    errors = [maximum(abs, x .- fine) for x in coarse]
    @test errors[1] / errors[2] > 3.4
    @test errors[2] / errors[3] > 3.4
    st, ps = both()
    step!(st, ps, 1 / 32)
    @test st.last_wall_count[1][] == 2
    @test maximum(abs, (one.-fine)[1:2]) < st.last_position_error_bound[] < 0.1
    @test maximum(abs, (one.-fine)[3:4]) < st.last_velocity_error_bound[]
end

@testset "A run continues from a file" begin
    charged() = population(Float64, [1, 3] ./ 128, [-1, -1]; q = 1, weight = (1, 0.25))
    advance!(st, ps) = step!(st, ps, 1 / 64)
    cases = (
        1 => (; left = -2),
        2 => (; left = -2, walls = (0.5, 1)),
        3 => (; left = -2, walls = (0.5, 1), contacts = 2),
    )
    for (schema, options) in cases
        @test H._checkpoint_state(start(charged(); options...)...).schema_version == schema
        check_restart(() -> start(charged(); options...), advance!)
    end
    elastic, lossy, repeated = map(cases) do (_, options)
        st, ps = start(charged(); options...)
        advance!(st, ps)
        return st, ps
    end
    check_damage(
        elastic,
        "wall schema does not match" => _ -> H._checkpoint_state(lossy...),
        "root budget does not match" => put(raise, :max_root_refinements),
        "policy or version" => put(raise, :endpoint_policy_version),
        "rational history last_max_snap" => put(Q(-1), :last_max_snap),
        "exceed completed step scope" => put(9, :cumulative_wall_count, 1),
    )
    check_damage(
        lossy,
        "restitution does not match" => put(reverse, :normal_restitution),
        "cumulative impact wall heat" => put(zero, :cumulative_wall_heat, 1),
    )
    check_damage(repeated, "cluster budget does not match" => put(raise, :max_contact_clusters))
end

@testset "Contacts that cannot be resolved are refused" begin
    free(v; options...) = start(population(Float64, [0.25], [v]); options...)
    light = (; q = 2 / floatmin(), m = floatmin(), weight = 0)
    fast = population(Float64, [BESIDE], [-prevfloat(floatmax())]; light...)
    for (message, run, dt) in (
        ("terminal quadratic contact", free(-1), 0.25),
        ("contains another wall event", free(-3), 1),
        ("budget is exhausted", free(-3; contacts = 2), 1),
        ("within its finite budget", free(-3; max_root_refinements = 1), 0.25),
        ("cannot depart the wall", free(-0.5; walls = (SHORT, 1)), 1),
        # The particle has turned at the wall when its last kick overflows.
        ("does not produce finite", start(fast; left = 16), SHORT),
    )
        check_rejected(() -> step!(run..., dt), message, run...)
    end
    root(c...) = H._yi_first_root(Q.(c), Q(2), 1, 1)
    @test root(1, -4, 4).hi <= 1
    @test_throws "grazing" root(1, -2, 2)
    walls(values) = () -> start(population(Float64, [0.5]); walls = values)
    check_inputs(
        "must be in (0, 1]" => walls((0, 1)),
        "must be in (0, 1]" => walls((1, 1.01)),
        "must be in (0, 1]" => walls((NaN, 1)),
        "distinct from one" => walls((1 - big(2.0)^-90, 1)),
        "must be a pair" => walls(0.5),
    )
end
