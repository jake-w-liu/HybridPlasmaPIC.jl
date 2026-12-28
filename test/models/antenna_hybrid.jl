# Hybrid plasma with an antenna: its work, its time profile and its finite source of energy.
# The wave in hybrid_pic.jl shows how the antenna acts on the plasma.
using HybridPlasmaPIC, Test, Main.TestSupport
include("../support/schedule_damage.jl")
const H = HybridPlasmaPIC
const Q = H._exact_rational
# The code of this file runs too rarely to be worth optimizing.
Base.Experimental.@compiler_options optimize = 0 compile = min infer = false

# On four nodes of a box of length 2pi, the antenna field (0, sin(x) - cos(x), 0)/8 has the
# curl (0, 0, PATTERN/8) without rounding. The ions of mass 2^60 stay at rest, and the Hall
# field of B_z(x) has no curl. Therefore only the antenna changes the field b*PATTERN along
# z, and the energy of that field is 2*dx*b^2.
const PATTERN, DX = [1, 1, -1, -1], 2pi / 4
stored(b) = 2Q(DX) * Q(b)^2

function driven(;
    closure = TransportElectrons(5 / 3),
    model = (;),
    field = 0,
    guide = 0,
    strength = 1,
    options...,
)
    g = FourierGrid((4,), (2pi,))
    ions = ParticleSet{1,Float64}(4; m = 2.0^60)
    load_lattice!(ions, (0.0,), g.L, g.n)
    set_density_weight!(ions, 1.0, g)
    antenna = (zeros(4), strength / 8 .* [-1, 1, 1, -1], zeros(4))
    st = AntennaHybridStepper(g, HybridModel(closure; model...), antenna; options...)
    fill!(antenna[2], NaN) # The stepper has its own copy.
    st.inner.fields.B[1] .= guide
    st.inner.fields.B[3] .= field .* PATTERN
    return init!(st, ions), ions
end

# A gain that falls from 2 through 1 to -3 at the times 1, 2 and 4 and is zero outside. Its
# integrals over the five steps are sums of trapezoids.
const STEPS = (1 / 2, 1, 2, 1, 1)
const PULSE = (times = [1, 2, 4], gains = [2, 1, -3])
const AREAS = (0, 7 // 8, -1 // 8, -5 // 4, 0)

@testset "The antenna changes the field and its energy by its time integral" begin
    for (options, areas) in (((;), STEPS), ((; envelope = PULSE), AREAS))
        st, ions = driven(; field = 1 / 8, options...)
        area, total = Q(0), Q(0)
        for n = 1:5
            @test step!(st, ions, STEPS[n]; NB = n) === st
            area += Q(areas[n])
            b = (1 - area) / 8
            @test st.inner.fields.B == (zeros(4), zeros(4), b .* PATTERN)
            last = stored(b) - stored(1 / 8) - total
            total += last
            work = (; last, total, reservoir_change = -total, time = sum(STEPS[1:n]), steps = n)
            isempty(options) || (work = (; work..., last_envelope_integral = areas[n]))
            @test antenna_work(st) == work
        end
    end
    # The work is exact even where the energies are out of range.
    st, ions = driven(; guide = 2.0^540, strength = 2.0^-532)
    step!(st, ions, 1 / 64)
    @test isinf(magnetic_energy(st.inner.fields.B, st.inner.g))
    @test antenna_work(st).last == stored(2.0^-541)
end

# This power rises from zero to 1/4 at the time 1 and falls to zero at the time 3.
const SCHEDULE = (times = (0, 1, 3), powers = (0, 1 // 4, 0))
const SUPPLIES = (1 // 32, 13 // 64, 9 // 64, 0, 0)

@testset "An antenna and its power supply keep independent schedules" begin
    reservoir = (energy = 1 // 64, polarity = 1)
    run = driven(; envelope = PULSE, reservoir, reservoir_power = SCHEDULE)
    st = first(run)
    pulse, power = st._envelope, st._reservoir.supply_power
    check_schedule_damage(
        run,
        () -> step!(run..., 1 / 2),
        () -> antenna_work(st),
        SCHEDULE_ERROR => (pulse.times, 2, 3),
        SCHEDULE_ERROR => (pulse.gains, 2, 4),
        SCHEDULE_ERROR => (pulse.prefix, 2, 0),
        SCHEDULE_ERROR => (power.prefix, 2, 1);
        idle = () -> step!(run..., 0),
    )
    step!(run..., 1 / 2)
    @test antenna_work(st).last_reservoir_supply == first(SUPPLIES)
end

# A source of amplitude a holds the energy a^2/2, and the field holds w*b^2/2 with w = 4dx.
# Their exchange a' = w*c*b and b' = -c*a with c = 1/8 turns z = a - i*sqrt(w)*b at the rate
# c*sqrt(w). The implicit midpoint turns it by 2*atan(s*c*sqrt(w)/2) in the interval s.
@testset "A finite source exchanges its energy with the field" begin
    root, none = sqrt(4DX), (0, 0, 0, 0, 0)
    constant, scheduled = (; reservoir_power = 1 // 32), (; reservoir_power = SCHEDULE)
    for (field, energy, start, options, supplies, intervals) in (
        # The amplitude of the first source passes through zero and changes its sign.
        (0, 1 // 8, 1, (;), none, STEPS),
        (1 / 8, 0, -1, constant, Q.(STEPS) ./ 32, STEPS),
        (1 / 8, 1 // 64, 1, (; scheduled..., envelope = PULSE), SUPPLIES, AREAS),
        # Nothing happens without energy and field.
        (0, 0, 1, (;), none, STEPS),
    )
        st, ions = driven(; field, reservoir = (; energy, polarity = start), options...)
        initial = antenna_work(st)
        @test Tuple(initial)[1:10] == (0, 0, 0, 0, 0, energy, start, 0, 0, false)
        z, polarity = complex(start * sqrt(2 * energy), -root * field), start
        total, supplied = Q(0), Q(0)
        for n = 1:5
            step!(st, ions, STEPS[n])
            old = imag(z)
            z = complex(polarity * sqrt(real(z)^2 + 2supplies[n]), old)
            z *= cis(2atan(intervals[n] * root / 16))
            polarity = real(z) < 0 ? -1 : 1
            B, work = st.inner.fields.B[3], antenna_work(st)
            @test B ≈ -imag(z) / root .* PATTERN atol = 64eps()
            before, total = total, Q(DX) * sum(x -> Q(x)^2, B) / 2 - stored(field)
            supplied += supplies[n]
            @test (work.last, work.total) == (total - before, total)
            @test work.reservoir_energy == energy + supplied - total
            @test work.reservoir_change == supplied - total
            @test work.reservoir_energy ≈ real(z)^2 / 2 atol = 64eps()
            @test work.reservoir_polarity == polarity
            @test work.last_magnetic_impulse ≈ 8(imag(z) - old) / root atol = 64eps()
            @test abs(work.last_rounding_work) <= 64eps() && !work.bounded_rounding
            if haskey(options, :reservoir_power)
                supply = (work.last_reservoir_supply, work.cumulative_reservoir_supply)
                @test supply == (supplies[n], supplied)
            end
            haskey(options, :envelope) && @test work.last_envelope_integral == intervals[n]
        end
        # A new start fills the source again.
        @test antenna_work(init!(st, ions)) == initial
    end
end

# The exact exchange moves the unit field outward by 3/4 of an eps and delivers 15/16 of the
# energy. The nearest field would cost 5/4 of it, so the field is rounded toward zero.
@testset "A nearly empty source never delivers more than it has" begin
    energy = 4 / 5 * 4DX * eps()
    st, ions = driven(; field = -1, reservoir = (; energy, polarity = 1))
    step!(st, ions, 3 / 4 * sqrt(2 * energy) / (DX / 2))
    work = antenna_work(st)
    @test st.inner.fields.B[3] == -PATTERN
    @test work.bounded_rounding && iszero(work.last) && work.reservoir_energy == Q(energy)
    @test work.last_rounding_work ≈ -15 / 16 * energy rtol = 0.01
end

@testset "A rejected step leaves the plasma and the antenna unchanged" begin
    huge = (energy = big(2)^2080, polarity = 1)
    for (message, options, h) in (
        # The Hall field of the new magnetic field overflows after the antenna has acted.
        ("electric field", (; strength = 2.0^600), 2.0^-602),
        ("magnetic field is not finite in Float64", (; reservoir = huge), 2.0^-1020),
    )
        st, ions = driven(; options...)
        check_rejected(() -> step!(st, ions, 1 / 64), message, st, ions)
        @test antenna_work(step!(st, ions, h)).steps == 1
    end
    st, ions = driven(; envelope = PULSE)
    step!(st, ions, 1)
    before = saved_state(st, ions)
    @test step!(st, ions, 0) === st && isempty(differences(saved_state(st, ions), before))
    for (message, h) in (
        "requires a finite advancing clock" => 1e-300,
        "nonzero antenna hybrid dt must survive" => big(2.0)^-2000,
        "before conversion" => prevfloat(BigFloat(2floatmin())),
        "antenna hybrid step! requires nonnegative dt" => -1,
    )
        check_rejected(() -> step!(st, ions, h), message, st, ions)
    end
    # The energy of the source is checked although no step can make it negative. No checkpoint
    # accepts such a state, so only the message shows that the step was rejected.
    source = (energy = 1, polarity = 1)
    for (message, options) in (
        "reservoir energy cannot be negative" => (;),
        "opening energy cannot be negative" => (; reservoir_power = 1),
    )
        st, ions = driven(; reservoir = source, options...)
        st._work[] = merge(st._work[], (; total = Q(2)))
        @test_throws message step!(st, ions, 1 / 64)
    end
    for operation in (() -> step!(st, ions, 1 / 64), () -> driven(; reservoir = source))
        @test_throws "gradual underflow" without_subnormals(operation)
    end
end

# The constant drive 1/8 removes the field 1/8 in a unit of time. A source of amplitude
# (1 - dx)/8 does the same in eight units, where the midpoint has the impulse one.
@testset "The antenna must not remove the direction of field-aligned conduction" begin
    source = (energy = Q((1 - DX) / 8)^2 / 2, polarity = -1)
    closure = FieldAlignedConductingElectrons(5 / 3; κ_parallel = 1, κ_perpendicular = 0)
    for (options, h) in ((;) => 1.0, (; reservoir = source) => 8.0)
        st, ions = driven(; field = 1 / 8, options...)
        step!(st, ions, h)
        @test all(iszero, st.inner.fields.B[3])
        st, ions = driven(; closure, field = 1 / 8, options...)
        @test_throws "nonzero magnetic direction" H._apply_hybrid_source!(st, ions, h)
    end
    # The second half would erase the remaining direction. A failure after
    # staging B must leave the first interval's replay field intact.
    st, ions = driven(; closure, field = 1 / 8)
    step!(st, ions, 1 / 2)
    check_rejected(() -> step!(st, ions, 1 / 2), "nonzero magnetic direction", st, ions)
    step!(st, ions, 1 / 4)
    @test H._checkpoint_state(st, ions).prescribed_before[3] == PATTERN ./ 16
end

# Replace the entry at a path of names in a saved state by f(entry).
alter(f, state) = f(state)
alter(f, state, name, path...) = merge(state, (; name => alter(f, state[name], path...)))
change(f, path...) = state -> alter(f, state, path...)
shifted(E) = map(a -> a .+ 1, E)

const FAULTS = [
    "missing required fields: work" => state -> Base.structdiff(state, (; work = 0)),
    "unsupported antenna hybrid checkpoint schema" => change(n -> n + 1, :schema_version),
    "profile must match" => change(a -> 2 .* a, :profile),
    "last_dt must be zero" => change(zero, :inner, :last_dt),
    "source clock differs" => change(clock -> (clock[1], 3, clock[3]), :source_clock),
    "envelope must match" => change(a -> 2a, :envelope, :gains),
    "matching CPU vectors" => change(a -> view(a, :), :envelope, :gains),
    "interval differs" => change(t -> t + 1 / 8, :source_time_before),
    "checkpoint n axes" => change(a -> a[1:3], :fields, :n),
    "field inventory differs" => change(f -> (; f..., extra = 0), :fields),
    "finite ordinary arrays" => change(a -> Inf .* a, :fields, :n),
    "field records disagree" => change(a -> a .+ 1, :fields, :pe),
    "checkpoint floor count" => change(n -> -1, :floor_count),
    "invalid exact antenna hybrid checkpoint work" => change(Tuple, :work),
    "work disagrees" => change(x -> x + 1, :work, :total),
    "endpoint density must be finite" => change(a -> 0 .* a, :fields, :n),
    "inactive density floor" => change(n -> 1, :floor_count),
    "source arrays must be independent" =>
        state -> alter(a -> state.fields.n, state, :fields, :ninv),
    "storage overlaps" => state -> alter(a -> state.fields.n, state, :inner, :weight),
    "disagrees with its carried ion force" =>
        state -> alter(shifted, alter(shifted, state, :fields, :E), :inner, :E),
    "missing required fields: last" =>
        change(record -> Base.structdiff(record, (; last = 0)), :reservoir),
    "stored curl differs" => change(x -> 2x, :reservoir, :initial_energy),
    "supply power differs" => change(t -> 2t, :reservoir, :supply_power, :times),
    "reservoir energy is negative" =>
        change(w -> merge(w, (; previous = w.previous + 1, total = w.total + 1)), :work),
    "finite pre-source fields" => change(B -> Inf .* B, :reservoir, :before),
    "source phase differs" => change(zero, :reservoir, :last, :polarity_before),
    "pre-source energy differs" => change(B -> 2 .* B, :reservoir, :before),
    "midpoint replay differs" => change(x -> x + 1, :reservoir, :last, :impulse),
]

@testset "A restart repeats the next step bit for bit" begin
    ideal = (; closure = EvolvingElectrons(5 / 3), model = (; nfloor = 2), field = 1 / 8)
    heated = (; model = (; η = 1 / 64), field = 1 / 8)
    timed, finite = (; envelope = PULSE), (; reservoir = (energy = 1 // 64, polarity = 1))
    powered = (; finite..., reservoir_power = 1 // 32)
    scheduled = (; finite..., timed..., reservoir_power = SCHEDULE)
    schema(st) = first(H._antenna_checkpoint_policy(st))
    # Work before the first step, work without a drive and a wrong initial polarity.
    early = change(w -> merge(w, (; previous = Q(1), total = w.total + 1)), :work)
    free = change(w -> merge(w, (; energy_before = Q(0), total = w.energy_after)), :work)
    turned = change(p -> -p, :reservoir, :last, :polarity_before)
    # An antenna without a field does no work and keeps no history.
    idle = [
        "inactive antenna work must be zero" => change(x -> x + 1, :work, :total),
        "must have empty history" =>
            state -> alter(a -> state.profile, state, :reservoir, :before),
    ]
    single, double = (5 / 4,), (3 / 4, 1 / 2)
    for (number, options, steps, refused) in (
        (1, ideal, single, ["work disagrees" => early]),
        (4, (; heated..., timed...), (1 / 2,), ["must deliver zero work" => free]),
        (6, (; heated..., finite..., strength = 0), single, idle),
        (8, (; heated..., powered...), single, ["source phase differs" => turned]),
        (10, (; heated..., scheduled...), double, FAULTS),
        # The antenna is still off, or it has neither a field nor energy.
        (10, (; heated..., scheduled...), (1 / 2,), []),
        (6, (; reservoir = (energy = 0, polarity = 1)), single, []),
    )
        @test schema(first(driven(; options...))) == number
        proceed!(st, ions) = foreach(h -> step!(st, ions, h), steps)
        check_restart(() -> driven(; options...), proceed!; refused)
    end
    # The other formats combine the same parts.
    for (number, options) in (
        2 => (; ideal..., timed...),
        3 => heated,
        5 => (; ideal..., finite...),
        7 => (; ideal..., powered...),
        9 => (; ideal..., scheduled...),
    )
        @test schema(first(driven(; options...))) == number
    end
end

@testset "Prescribed work replays the magnetic update before publication" begin
    # The imposed profile changes only Bz. Reversing the opening field
    # preserves its energy but cannot give the same closing field.
    reversed = change(B -> map(-, B), :prescribed_before)
    shared = change(B -> (B[1], B[1], B[3]), :prescribed_before)
    function shifted_work(w)
        return merge(w, (energy_before = w.energy_before + 1, total = w.total - 1))
    end
    faults = [
        "pre-source energy differs" => change(shifted_work, :work),
        "magnetic field replay differs" => reversed,
        "fields must be independent" => shared,
        "requires finite pre-source fields" => change(B -> Inf .* B, :prescribed_before),
        "unsupported antenna hybrid checkpoint schema" => change(n -> n - 10, :schema_version),
    ]
    # The second step of each timed case has negative signed area.
    function advance!(st, ions)
        step!(st, ions, 3 / 2)
        step!(st, ions, 2)
    end
    for (schema, closure, pulse) in (
        (11, EvolvingElectrons(5 / 3), nothing),
        (12, EvolvingElectrons(5 / 3), PULSE),
        (13, TransportElectrons(5 / 3), nothing),
        (14, TransportElectrons(5 / 3), PULSE),
    )
        fresh = () -> driven(; closure, envelope = pulse, field = 1 / 8)
        check_restart(fresh, advance!; refused = faults)
        original, resumed = fresh(), fresh()
        advance!(original...)
        record = H._checkpoint_state(original...)
        @test record.schema_version == schema
        b = pulse === nothing ? -1 / 16 : 1 / 64
        @test record.prescribed_before[3] == b .* PATTERN
        # A file written before the opening field was retained can still
        # be saved as-is. The next accepted step upgrades the record.
        old = Base.structdiff(record, (; prescribed_before = nothing))
        old = merge(old, (; schema_version = schema - 10))
        step!(resumed..., 1 / 4)
        damaged = change(shifted_work, :work)(old)
        check_rejected(
            () -> H._restore_checkpoint_state!(resumed..., damaged),
            "legacy antenna opening energy disagrees",
            resumed...,
        )
        H._restore_checkpoint_state!(resumed..., old)
        @test isempty(differences(contents(H._checkpoint_state(resumed...)), contents(old)))
        step!(original..., 1 / 8)
        step!(resumed..., 1 / 8)
        @test isempty(differences(saved_state(original...), saved_state(resumed...)))
    end
end

@testset "A reservoir receives supply only on accepted intervals" begin
    # Opposing gains cancel in a single step of length one. After that
    # interval the envelope is off, but the supply keeps charging.
    envelope = (times = (0, 1), gains = (1, -1))
    reservoir = (energy = 0, polarity = 1)
    fresh() = driven(; envelope, reservoir, reservoir_power = 1 // 4)
    st, ions = fresh()
    original = H._checkpoint_state(st, ions)
    late = alter(_ -> 1.0, original, :inner, :time)
    late = merge(late, (; source_clock = (1.0, 0, 0.0)))
    restore! = () -> H._restore_checkpoint_state!(st, ions, late)
    check_rejected(restore!, "interval differs", st, ions)
    @test iszero(antenna_work(st).reservoir_energy)
    # A positive step must also have a resolved half interval. A silent
    # profile leaves the same field and work at either claimed time.
    for (options, message) in (((;), "not resolved"), ((; reservoir), "interval differs"))
        run = driven(; strength = 0, options...)
        step!(run..., 1)
        state = H._checkpoint_state(run...)
        h = floatmin()
        inner = merge(state.inner, (time = h, last_dt = h))
        tiny = merge(state, (; inner, source_clock = (h, 1, h)))
        check_rejected(() -> H._restore_checkpoint_state!(run..., tiny), message, run...)
    end
    function charge!(st, ions)
        step!(st, ions, 1)
        step!(st, ions, 1)
        work = antenna_work(st)
        @test iszero(work.total) && work.reservoir_energy == Q(work.time) / 4
    end
    shift(w) = merge(w, (previous = w.previous - 1, total = w.total - 1))
    flipped(r) = merge(r, (polarity_before = Int8(-1), polarity_after = Int8(-1)))
    check_restart(
        fresh,
        charge!;
        refused = [
            "idle antenna has prior magnetic work" => change(shift, :work),
            "idle antenna changed the reservoir polarity" => change(flipped, :reservoir, :last),
        ],
    )
    # The same envelope split at its zero crossing couples twice.
    # A zero integral over both steps cannot rule out earlier exchanges.
    step!(st, ions, 1 / 2)
    step!(st, ions, 1 / 2)
    @test !iszero(antenna_work(st).total)
    step!(st, ions, 1)
    @test !isempty(saved_state(st, ions))
end

@testset "A silent interval cannot credit an impossible earlier magnetic exchange" begin
    pulse = (times = (0, 1, 2, 3), gains = (1, 0, 0, 1))
    reservoir = (energy = 1 // 8, polarity = 1)
    function after_drive()
        run = driven(; field = 1 / 8, envelope = pulse, reservoir)
        step!(run..., 1)
        return run
    end
    # The second step does nothing. Altering both cumulative entries
    # leaves its fields, work, signed impulse and polarity unchanged,
    # but changes the reservoir that will drive the third interval.
    credits = (1 // 3, 1 // 4, Q(DX) * Q(nextfloat(0.0))^2 / 4)
    function credited(amount)
        return change(
            w -> merge(w, (previous = w.previous - amount, total = w.total - amount)),
            :work,
        )
    end
    check_restart(
        after_drive,
        (st, ions) -> step!(st, ions, 1);
        refused = ["magnetic energy grid" => credited(q) for q in credits],
    )
    for T in (Float32, Float64)
        grid = FourierGrid((4,), (T(2pi),))
        quantum = Q(grid.dx[1]) * Q(nextfloat(zero(T)))^2 / 2
        valid = (energy_before = quantum, energy_after = 0, previous = -quantum, total = -2quantum)
        @test H._validate_antenna_magnetic_grid(grid, valid) === nothing
        @test_throws "magnetic energy grid" H._validate_antenna_magnetic_grid(grid, (quantum / 2,))
    end
end

@testset "Shared storage, a foreign clock and a second operation are rejected" begin
    mktempdir() do directory
        st, ions = driven(; envelope = PULSE)
        raw, archive = joinpath(directory, "raw"), joinpath(directory, "archive")
        save_checkpoint(raw, st, ions)
        archive_run(archive, st, ions; rng_seed = 1)
        starts(ions) = [
            () -> init!(st, ions),
            () -> load_checkpoint!(st, ions, raw),
            () -> load_archive!(st, ions, archive),
        ]
        others(ions) = [
            () -> step!(st, ions, 1),
            () -> save_checkpoint(joinpath(directory, "other"), st, ions),
            () -> archive_run(joinpath(directory, "other"), st, ions; rng_seed = 1),
        ]
        reports = [() -> antenna_work(st), () -> recommended_dt(st)]
        rejected(message, operations) = foreach(f -> @test_throws(message, f()), operations)
        st._busy[] = true
        rejected("has an active operation", [starts(ions); others(ions); reports])
        st._busy[] = false
        @test recommended_dt(st; NB = 3) == recommended_dt(st.inner; NB = 3) > 0
        # Every operation checks the storage of the particles and of the fields.
        weight, f = ions.weight, st.inner.fields
        replaced(w) = ParticleSet{1,Float64}(ions.x, ions.v, w, ions.id, ions.tag, 1, 2.0^60)
        rejected("must not alias fields or workspaces", starts(replaced(f.n)))
        rejected("must not alias fields or workspaces", others(replaced(st._profile[1])))
        constant = replaced(Base.Experimental.Const(weight))
        rejected("storage supporting ordinary writes", [() -> init!(st, constant)])
        n, ninv = f.n, f.ninv
        f.ninv = n
        rejected("field storage must be independent", starts(ions))
        f.ninv, f.n = ninv, st._profile[1]
        rejected("must not alias source or Fourier storage", starts(ions))
        f.n = n
        step!(st.inner, ions, 1)
        rejected("differs from its hybrid phase", [others(ions); reports[1:1]])
        st._work[] = nothing
        rejected("initialize the antenna hybrid state first", [others(ions); reports[1:1]])
        @test antenna_work(init!(st, ions)).steps == 0
    end
end

struct Unknown <: H.ShapeFunction end

@testset "Invalid antennas are rejected" begin
    g, model = FourierGrid((4,), (2pi / 256,)), HybridModel(EvolvingElectrons())
    source, uneven = (energy = 1, polarity = 1), (zeros(4), zeros(4), zeros(5))
    # Eight more powers of two in the wave number take the curl out of range.
    steep = (zeros(4), 2.0^1020 .* [0, 1, 0, -1], zeros(4))
    pulse(times, gains) = () -> driven(; envelope = (; times, gains))
    power(value) = () -> driven(; reservoir = source, reservoir_power = value)
    lost = big(2.0)^-2000
    check_inputs(
        "requires ideal evolving or scalar transport" =>
            () -> driven(; closure = IsothermalElectrons(1.0)),
        "unsupported antenna hybrid particle shape" => () -> driven(; shape = Unknown()),
        "profile must match the Fourier grid" => () -> AntennaHybridStepper(g, model, uneven),
        "profile must be finite" => () -> driven(; strength = Inf),
        "envelope requires times and gains" => () -> driven(; envelope = (times = [0, 1],)),
        "envelope requires equal time and gain lists" => pulse([0, 1], [1]),
        "envelope requires equal time and gain lists" => pulse([0], [1]),
        "envelope times must be nonnegative" => pulse([-1, 1], [1, 1]),
        "envelope gains must be real" => pulse([0, 1], [1, "1"]),
        "gains must be finite" => pulse([0, 1], [1, Inf]),
        "nonzero antenna envelope gains must survive" => pulse([0, 1], [1, lost]),
        "times must increase strictly at grid precision" => pulse([1, 1], [1, 1]),
        "requires energy and polarity" => () -> driven(; reservoir = (energy = 1,)),
        "reservoir energy must be finite and nonnegative" =>
            () -> driven(; reservoir = (energy = -1, polarity = 1)),
        "polarity must be 1 or -1" => () -> driven(; reservoir = (energy = 1, polarity = 2)),
        "power requires a finite reservoir" => () -> driven(; reservoir_power = 1),
        "power requires a finite reservoir" => () -> driven(; reservoir_power = SCHEDULE),
        "finite materialized curl" =>
            () -> AntennaHybridStepper(g, model, steep; reservoir = source),
        "reservoir power must be finite and nonnegative" => power(Inf),
        "schedule requires times and powers" => power((times = (0, 1),)),
        "schedule requires at least two matching knots" => power((times = (0,), powers = (1,))),
        "schedule times must be finite" => power((times = (-1, 1), powers = (1, 1))),
        "schedule powers must be finite" => power((times = (0, 1), powers = (1, -1))),
        "schedule times must increase strictly" => power((times = (1, 0), powers = (1, 1))),
    )
end

@testset "The antenna opening clock includes every earlier interval" begin
    h = 2floatmin()
    reservoir = (energy = 0, polarity = 1)
    reservoir_power = (times = (h, 2h), powers = (1 / h, 1 / h))
    run = driven(; strength = 0, reservoir, reservoir_power)
    for dt in (h, h, 1.0)
        step!(run..., dt)
    end
    st = first(run)
    @test antenna_work(st).last_reservoir_supply == 0
    @test antenna_work(st).cumulative_reservoir_supply == 1
    # Both h and 2h round away when added to the large final step.
    # Only 2h permits both earlier durations. Starting at h would
    # count the entire prior pulse as part of the final interval.
    record = H._checkpoint_state(run...)
    @test record.source_time_before == 2h
    damaged = merge(record, (source_time_before = h,))
    check_rejected(() -> H._restore_checkpoint_state!(run..., damaged), "interval differs", run...)
end
