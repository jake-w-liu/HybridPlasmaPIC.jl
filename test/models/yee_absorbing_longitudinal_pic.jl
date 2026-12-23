# Clouds on a closed line whose ends take the particles that arrive.
using HybridPlasmaPIC, Test, Main.TestSupport
# The code of this file runs too rarely to be worth optimizing.
Base.Experimental.@compiler_options optimize = 0 compile = min infer = false
include("support/yee_longitudinal.jl")

function start(species; left = 0, width = 1 / 16, options...)
    st = YeeAbsorbingLongitudinalPIC(
        YeeGrid((4,), (1.0,));
        shape = YeeTriangularCloud(width),
        left_plate_charge = left,
        options...,
    )
    return init!(st, species), species
end

# The first particle reaches a wall. The others stay, one of them without weight.
function falling(side)
    x, v = [1 / 128, 1 / 8, 0.5], [-1, 0, 0.25]
    side == 2 && ((x, v) = (1 .- x, -v))
    return population(Float64, x, v; q = 1.5, m = 2, weight = (0.5, 0, 1 / 128))
end
plate(side) = side == 1 ? -2 : 1.25

@testset "Wall $side takes a charged particle" for side in (1, 2)
    st, ps = start(falling(side); left = plate(side))
    ps.tag .= (7, 8, 9)
    init!(st, ps)
    arrays = (ps.x[1], ps.v[1], ps.weight, ps.id)
    before, E0 = deepcopy([ps]), copy(st.fields.E[1])
    left, right = Q(st.left_plate_charge), st.right_plate_charge[]
    step!(st, ps, 1 / 64)
    record = st.last_capture[]
    s = record.elapsed
    turn = side == 1 ? 1 : -1
    fall = turn * Q(1.5) / 2 * pull(st, E0, before[1].x[1][1])
    @test 0 < s < 1 // 64
    @test abs(1 // 128 - s + fall * s^2 / 2) <= 8Q(eps())

    arrived, E1, I1 = interval(st, before, E0, s)
    @test arrived[1].x[1][1] == side - 1
    speed, q = Q(arrived[1].v[1][1]), Q(1.5) / 2
    # The whole cloud goes to the plate, and with it the current of its inner half.
    reached = [(side == 2) - above(Q(side - 1), e, Q(1 // 4), Q(1 // 16)) for e = 0:3]
    I2 = Float64.(q .* reached)
    E2 = Float64.(Q.(E1) .- Q.(I2))
    for ps in arrived
        foreach(a -> deleteat!(a, 1), (ps.x..., ps.v..., ps.weight, ps.id, ps.tag))
    end
    after, E3, I3 = interval(st, arrived, E2, 1 // 64 - s)
    @test same([ps], after)
    @test all(map(===, arrays, (ps.x[1], ps.v[1], ps.weight, ps.id)))
    @test ps.id == [2, 3] && ps.tag == [8, 9]
    @test st.fields.E[1] == E3
    @test st.last_impulse[1] == Float64.(Q.(I1) .+ Q.(I2) .+ Q.(I3))
    # The field follows the exact current up to the rounding of three currents and three fields.
    @test 0 < st.last_source_invariant_error[] <= 6 * Q(eps(maximum(abs, E0)))

    moved, taken = work(st, E0, E1, I1) + work(st, E2, E3, I3), work(st, E1, E2, I2)
    brought = speed^2 / 2
    received = brought + taken
    gain = kinetic(ps) - kinetic(before)
    d = check_energies(
        st,
        ps,
        before,
        E0;
        work = moved + taken,
        defect = gain + brought - moved,
        received,
    )
    at(value) = side == 1 ? (value, 0) : (0, value)
    totals = (at(1), at(speed), at(q), at(brought), at(taken), at(received))
    @test totals == (
        d.last_wall_count,
        d.last_wall_impulse,
        d.last_wall_charge,
        d.last_wall_kinetic,
        d.last_wall_work,
        d.last_wall_energy,
    )
    @test totals == (
        d.cumulative_wall_count,
        d.cumulative_wall_impulse,
        d.cumulative_wall_charge,
        d.cumulative_wall_kinetic,
        d.cumulative_wall_work,
        d.cumulative_wall_energy,
    )
    @test d.last_transport_work == moved
    @test received > d.last_passivity_error > 0
    stored = field_energy(st, E3) - field_energy(st, E0)
    @test d.last_field_energy_defect == stored + moved + taken
    plates = (left, right) .+ at(q)
    @test (d.left_plate_charge, d.right_plate_charge) == plates
    @test (d.initial_counts, d.current_counts) == ([3], [2])
    @test d.initial_charges == [q + Q(1.5) / 128]
    @test d.gauss_residual == Float64.(gauss(st, [ps], E3, plates...))
    @test (record.species, record.side, record.external_step) == (1, side, 1)
    @test (record.id, record.tag, record.weight) == (1, 7, 0.5)
    @test (record.q, record.m, record.velocity) == (1.5, 2, speed)

    # The next step takes nothing.
    step!(st, ps, 1 / 64)
    d = diagnose(st, ps)
    @test isnothing(d.last_capture)
    @test (d.last_wall_count, d.cumulative_wall_count) == ((0, 0), at(1))
    @test d.cumulative_wall_energy == at(received)
end

@testset "A capture keeps the second order, and the error stays below its bound" begin
    # Only the particles that stay can be compared.
    run() = start(falling(1); left = -2)
    one, coarse..., fine = finals(run, 1 / 64, (1, 4, 8, 16, 64))
    errors = [maximum(abs, x .- fine) for x in coarse]
    @test errors[1] / errors[2] > 3.4
    @test errors[2] / errors[3] > 3.4
    st, ps = run()
    step!(st, ps, 1 / 64)
    @test maximum(abs, (one.-fine)[1:2]) < st.last_position_error_bound[] < 0.1
    @test maximum(abs, (one.-fine)[3:4]) < st.last_velocity_error_bound[]
end

@testset "A run continues from a file" begin
    advance!(st, species) = step!(st, species, 1 / 64)
    check_restart(() -> start(falling(1); left = -2), advance!)
    # The first kind loses its only particle.
    kinds() = [population(Float64, [1 / 128], [-1]), population(Float64, [0.5]; q = 1)]
    check_restart(() -> start(kinds()), advance!)
    st, ps = run = start(falling(2); left = 1.25)
    advance!(run...)
    check_damage(
        run,
        "policy or version" => put(raise, :capture_policy_version),
        "root budget does not match" => put(raise, :max_root_refinements),
        "does not agree with passive" => put(-, :last_wall_charge, 2),
        "loss count is inconsistent" => put([4], :initial_counts),
        "signed captured charge are inconsistent" => put(raise, :free_left_plate_charge),
        "double-counts or omits death work" => put(raise, :cumulative_wall_energy, 2),
        "capture record type" => put(nothing, :last_capture),
    )
    saved = H._checkpoint_state(st, ps)
    @test_throws "ordinary Vector leaves" H._restore_checkpoint_state!(st, viewed(ps), saved)
end

@testset "Captures that cannot be certified are refused" begin
    free(x, v; options...) = start(population(Float64, x, v); options...)
    # The field of the plate turns back most of what this particle brings.
    slow = start(population(Float64, [2.0^-12], [-0.25]; q = 1); left = 16)
    # The captured particle is gone when the last kick of the other one overflows.
    light = (; m = floatmin(), weight = floatmin())
    gone = population(Float64, [BESIDE], [-floatmax()]; light...)
    fast = (; light..., q = 1 / floatmin(), weight = 0)
    other = population(Float64, [0.5], [prevfloat(floatmax(), 4)]; fast...)
    for (message, run, dt) in (
        ("terminal quadratic contact", free([0.25], [-1]), 0.25),
        ("within its finite budget", free([0.25, 0.75], [-1, 1]; max_root_refinements = 4), 0.5),
        ("wall energy", slow, 1 / 512),
        ("does not produce finite", start([gone, other]; left = 16, width = 1 / 8), SHORT),
    )
        check_rejected(() -> step!(run..., dt), message, run...)
    end
    @test_throws "ordinary Vector leaves" start(viewed(falling(1)))
end
