# Heating of the electrons in a toroidal annulus by a prescribed power, which a schedule or a
# limited launch energy can vary in time.
using HybridPlasmaPIC, Test, Main.TestSupport
const H = HybridPlasmaPIC
const Q = Rational{BigInt}
# The code of this file runs too rarely to be worth optimizing.
Base.Experimental.@compiler_options optimize = 0 compile = min infer = false
include("../models/support/saved_states.jl")
include("../models/support/heated_annulus.jl")

const STEP = 1 / 1024
# The power density grows along the radius and the angle. A part of the power misses the annulus.
function heat(T = Float64; scale = 1, envelope = nothing, limit = nothing)
    mesh = ring(T)
    density = [Q(i + j, 64) * scale for i = 1:3, j = 1:5]
    # The three toroidal cells have equal volumes.
    volume(I) = H._tah_volume(mesh, CartesianIndex(I, 1))
    inside = 3 * sum(I -> density[I] * volume(I), CartesianIndices(density))
    schedule = H._tah_rf_envelope(envelope, T)
    power = (inside + Q(1, 128) * scale, inside)
    return H._AnnulusRFHeat{T}(H._tah_rf_geometry(mesh), density, 1, power..., schedule, limit)
end
report(st, species) = toroidal_annulus_diagnostics(st, species).rf_heating

@testset "A step applies the mean power of its schedule" begin
    # Two steps with either source must give the same state in every bit.
    function twins(T, sources...)
        runs = map(rf_heating -> annulus(T; rf_heating), sources)
        foreach(run -> foreach(_ -> step!(run..., T(STEP)), 1:2), runs)
        states = map(((st, _),) -> contents(st.beta, st.fields, st.owners, st.stage_defect), runs)
        @test isempty(differences(states...))
        return runs
    end
    _, silent = twins(Float64, nothing, heat(; envelope = (times = (0, 1), gains = (0, 0))))
    rf = report(silent...)
    @test iszero(rf.cumulative_work) && iszero(rf.power_gain)
    # The gain rises from 1 to 2 in the first step and falls back in the second.
    tent = (times = (0, STEP, 2STEP), gains = (1, 2, 1))
    sources = heat(Float32; scale = Q(3 // 2)), heat(Float32; envelope = tent)
    constant, scheduled = map(run -> report(run...), twins(Float32, sources...))
    @test constant.cumulative_work == 2Q(STEP) * constant.annulus_power
    for name in (:last_work, :cumulative_work, :cumulative_outside_energy, :last_stage_defect)
        @test getproperty(scheduled, name) == getproperty(constant, name)
    end
end

# A schedule with a corner inside the second and the third step. With the time in steps, its gain
# is 4t/3 up to t = 3/2 and 2 - 3(t - 3/2)/2 from there to t = 5/2.
const PULSE = (times = (0, 3STEP / 2, 5STEP / 2), gains = (0, 2, 1 / 2))
function pulse(t::Q)
    t <= 3 // 2 && return (exposure = 2t^2 / 3, gain = 4t / 3)
    s = min(t, Q(5 // 2)) - 3 // 2
    return (exposure = 3 // 2 + 2s - 3s^2 / 4, gain = t > 5 // 2 ? Q(0) : 2 - 3s / 2)
end
steady(t::Q) = (exposure = t, gain = Q(1))

@testset "The work is the integral of the power, $name" for (name, envelope, law, limit) in (
    ("with a schedule", PULSE, pulse, nothing),
    ("with a schedule and a limit", PULSE, pulse, Q(2)),
    ("with a limit", nothing, steady, Q(3 // 2)),
)
    # The launch energy ends the heating after this exposure, given in steps.
    delivered(t) = limit === nothing ? law(t).exposure : min(law(t).exposure, limit)
    source = heat(; envelope, limit = limit === nothing ? nothing : limit * Q(STEP))
    st, species = annulus(; rf_heating = source)
    for k = 0:4
        k > 0 && step!(st, species, STEP)
        d = toroidal_annulus_diagnostics(st, species)
        rf, total = d.rf_heating, delivered(Q(k)) * Q(STEP)
        recent = total - delivered(Q(max(k - 1, 0))) * Q(STEP)
        @test (rf.cumulative_exposure, rf.last_exposure) == (total, recent)
        @test (rf.cumulative_work, rf.last_work) == (total, recent) .* rf.annulus_power
        @test rf.cumulative_outside_energy == total * Q(1, 128)
        @test rf.power_gain == (delivered(Q(k)) == limit ? 0 : law(Q(k)).gain)
        @test iszero(d.accounting_defect)
        limit === nothing && continue
        kept = (limit * Q(STEP) - total) * (rf.annulus_power + Q(1, 128))
        @test rf.launch_reservoir.remaining_energy == kept
    end
end

@testset "A restart continues the schedule" begin
    advance!(st, species) = step!(st, species, STEP)
    fresh() = annulus(; rf_heating = heat(; envelope = PULSE, limit = 2Q(STEP)))
    check_restart(
        fresh,
        advance!;
        refused = [
            "family/schema/phase" => put(raise, :schema),
            "source/closure/boundary policy differs" =>
                put(raise, :configuration, :rf_heating, :launch_energy),
            "opening time precision differs" => put(0.0f0, :rf_opening),
            "opening differs from the completed clock" => put(STEP / 2, :rf_opening),
            "exposure differs from the completed clock" => put(raise, :rf_elapsed),
        ],
    )
    check_damage(fresh(), "unadvanced annular RF phase has work" => put(raise, :rf_elapsed))
    check_damage(
        annulus(; rf_heating = heat(; envelope = PULSE)),
        "phase has an opening time" => put(STEP, :rf_opening),
    )
    # A schedule uses the displayed time. An edit below that resolution
    # changes neither the applied power nor its integrated work.
    run = fresh()
    advance!(run...)
    advance!(run...)
    tick = Q(nextfloat(0.0))
    message = "exposure differs from the completed clock"
    check_damage(run, message => put(x -> x + tick, :rf_elapsed))
    advance!(run...)
    check_damage(run, message => put(x -> x + tick / 3, :rf_elapsed))
end

@testset "A different exact sum can round to the same accepted RF clock" begin
    for T in (Float32, Float64)
        dt = T(STEP)
        run = annulus(T; rf_heating = heat(T; limit = 4Q(dt)))
        st = first(run)
        foreach(_ -> step!(run..., dt), 1:3)
        saved = H._checkpoint_state(run...)
        # (dt, nextfloat(dt), dt) and (dt, dt, dt) give the same public
        # clock, but they spend different amounts of launch energy.
        other = Q(dt) + Q(nextfloat(dt)) + Q(dt)
        @test dt + nextfloat(dt) + dt == st.time && other != st.rf_elapsed
        @test H._tah_rf_elapsed_valid(other, nothing, st.time, st.step, dt)
        st.rf_elapsed = other
        for operation in (
            () -> report(run...),
            () -> step!(run..., zero(T)),
            () -> step!(run..., dt),
            () -> H._checkpoint_state(run...),
        )
            @test_throws "RF clock differs from the accepted interval" operation()
        end
        H._restore_checkpoint_state!(run..., saved)
        @test report(run...).cumulative_exposure == 3Q(dt)
        step!(run..., dt)
        @test iszero(report(run...).launch_reservoir.remaining_energy)
    end
end

@testset "Material steps resolve RF events with two exact halves in $T" for T in (Float32, Float64)
    tick = nextfloat(zero(T))
    dt = T(STEP)
    for (ticks, first_step) in ((1, 2), (3, 2), (4, 4))
        stop = ticks * tick
        envelope = (times = (zero(T), stop), gains = (1, 1))
        rf_heating = heat(T; envelope)
        plain = annulus(T; rf_heating)
        @test raycon_annulus_timestep(first(plain), dt) == stop
        run = annulus(T; rf_heating, particle_boundary = :specular)
        st = first(run)
        @test_throws "two material half steps" raycon_annulus_timestep(st, tick)
        h = raycon_annulus_timestep(st, dt)
        @test h == first_step * tick && iszero(st.time)
        step!(run..., h)
        if ticks == 3
            h = raycon_annulus_timestep(st, dt)
            @test h == 2tick
            step!(run..., h)
        end
        @test report(run...).cumulative_exposure == Q(stop)
    end
    # The exact clock can keep two ticks that disappear from the displayed
    # time, but a single tick would require an unrepresentable half.
    fresh() = annulus(T; rf_heating = heat(T), particle_boundary = :specular)
    run = fresh()
    foreach(h -> step!(run..., h), (2tick, 2dt, dt))
    saved = H._checkpoint_state(run...)
    restored = fresh()
    H._restore_checkpoint_state!(restored..., saved)
    @test first(restored).time == 3dt
    receipt = report(restored...)
    @test receipt.cumulative_work == (3Q(dt) + 2Q(tick)) * receipt.annulus_power
    check_damage(run, "material half steps" => put(x -> x - Q(tick), :rf_elapsed))
end

@testset "The last RF step can cross into coarser clock spacing" begin
    for T in (Float32, Float64)
        dt = T(STEP)
        run = annulus(T; rf_heating = heat(T; limit = 5Q(dt)))
        foreach(_ -> step!(run..., dt), 1:4)
        # The earlier clock was below 4dt. The second and third
        # additions each cost at most a quarter of the final spacing.
        delta = 3Q(eps(4dt)) / 2
        message = "exposure differs from the completed clock"
        check_damage(run, message => put(x -> x + delta, :rf_elapsed))
        # The previous clock can only be 3dt or nextfloat(3dt). Two
        # earlier roundings cannot attain the full error at the odd one.
        for sign in (-1, 1)
            change = sign * Q(eps(4dt))
            check_damage(run, message => put(x -> x + change, :rf_elapsed))
        end
        @test report(run...).cumulative_exposure == 4Q(dt)
    end
end

@testset "The RF sum can retain a step hidden by clock rounding" begin
    for T in (Float32, Float64)
        tiny, h = nextfloat(zero(T)), one(T)
        elapsed = Q(tiny) + 1
        for opening in (tiny, nothing)
            @test H._tah_rf_elapsed_valid(elapsed, opening, h, 2, h)
        end
        # The sum of the first two steps can have more bits than a single step.
        @test H._tah_rf_elapsed_valid(elapsed + 1, h, T(2), 3, h)
        @test !H._tah_rf_elapsed_valid(elapsed + 1, nothing, T(2), 2, h)
        # The first two intervals must round to the opening of the third.
        opening, final = T(1.5), T(2)
        dt = final - opening
        offset = Q(eps(opening))
        @test !H._tah_rf_elapsed_valid(2 + offset, opening, final, 3, dt)
        @test H._tah_rf_elapsed_valid(2 + offset / 2, opening, final, 3, dt)
        # A sum too fine to have a represented rounding error is impossible
        # even if its nearest value is correct.
        impossible = 2 + offset / 4 + Q(tiny)
        for start in (opening, nothing)
            @test !H._tah_rf_elapsed_valid(impossible, start, final, 3, dt)
            # Subtracting a tiny tick gives a representable error, yet
            # no two positive represented durations can sum to it.
            @test !H._tah_rf_elapsed_valid(2 - Q(tiny), start, final, 3, dt)
        end
    end
end

@testset "Refused schedules" begin
    schedule(times, gains) = () -> H._tah_rf_envelope((; times, gains), Float32)
    check_inputs(
        "gains must be nonnegative" => schedule((0, 1), (1, -1)),
        "times must be nonnegative" => schedule((-1, 1), (1, 1)),
        "times must increase strictly at grid precision" => schedule((1, 1 + 1e-9), (1, 1)),
        "lists with at least two knots" => schedule((0,), (1,)),
        "requires times and gains" => () -> H._tah_rf_envelope((0, 1), Float32),
        "original annular mesh and precision" => () -> annulus(; rf_heating = heat(Float32)),
        "launch_energy must be nonnegative" => () -> H._tah_rf_launch_energy(-1, Float64),
    )
end

@testset "Exact RF histories through narrow clock spacings in $T" for T in (Float32, Float64)
    tick = nextfloat(zero(T))
    message = "exposure differs from the completed clock"
    for (material, count, h) in ((:reject, 4, tick), (:specular, 6, 2tick))
        run = annulus(T; rf_heating = heat(T), particle_boundary = material)
        foreach(_ -> step!(run..., h), 1:count)
        # Every duration is an integer number of ticks here. No rounding
        # can explain the extra interval, even if the material halves fit.
        check_damage(run, message => put(x -> x + Q(h), :rf_elapsed))
        rf = report(run...)
        @test rf.cumulative_work == count * Q(h) * rf.annulus_power
    end
    # A schedule retains the opening, which also has no rounding error here.
    @test !H._tah_rf_elapsed_valid(5Q(tick), 3tick, 4tick, 4, tick)
    # A valid nonzero rounding error remains admissible.
    dt = T(STEP)
    genuine = 3Q(dt) + Q(nextfloat(dt))
    @test dt + nextfloat(dt) + dt + dt == 4dt
    @test H._tah_rf_elapsed_valid(genuine, nothing, 4dt, 4, dt)
end

@testset "Three preceding RF durations must fit the clock in $T" for T in (Float32, Float64)
    dt, tick = T(STEP), nextfloat(zero(T))
    h = (dt / 2, dt / 2, dt, dt)
    # The first three end at 2dt. Only the third addition can incur
    # half the spacing there. The second has at most half that error.
    for envelope in (nothing, (times = (0, 1), gains = (1, 1)))
        run = annulus(T; rf_heating = heat(T; envelope, limit = 5Q(dt)))
        foreach(delta -> step!(run..., delta), h)
        @test first(run).time == 3dt
        message = "exposure differs from the completed clock"
        check_damage(run, message => put(x -> x + Q(eps(2dt)), :rf_elapsed))
        # 2dt minus a tick needs more than three positive binary durations.
        check_damage(run, message => put(x -> x - Q(tick), :rf_elapsed))
        @test report(run...).cumulative_exposure == 3Q(dt)
    end
    for opening in (nothing, 2dt)
        # A tick added at the beginning can be hidden by the second addition.
        @test H._tah_rf_elapsed_valid(3Q(dt) + Q(tick), opening, 3dt, 4, dt)
        # A genuine half-spacing tie can round to the even opening.
        @test H._tah_rf_elapsed_valid(3Q(dt) + Q(eps(dt)), opening, 3dt, 4, dt)
    end
end
