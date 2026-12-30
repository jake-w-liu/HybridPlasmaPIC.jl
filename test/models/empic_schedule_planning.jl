# The cheapest division of one step into field intervals and species kicks.
using HybridPlasmaPIC, Test, Main.TestSupport
const H = HybridPlasmaPIC
# The code of this file runs too rarely to be worth optimizing.
Base.Experimental.@compiler_options optimize = 0 compile = min infer = false

const COUNTS, MOBILE = (2, 5, 3), (true, true, false)
const EQUAL = (field = 1, charge = 1, transport = 1, kick = 1)
const KICKS = merge(EQUAL, (; kick = 32))
const Q = Rational{BigInt}

function roster(D)
    return map(collect(COUNTS)) do count
        ps = ParticleSet{D,Float64}(count)
        foreach(x -> copyto!(x, (1:count) ./ 2), ps.x)
        return ps
    end
end
line() = FourierGrid((4,), (4.0,))

# A complete search. A step with n field intervals deposits all charges at the n+1 distinct
# endpoints and moves the mobile particles in each interval. The first step backs up the magnetic
# field and the mobile particles by half an interval. Later steps carry half of the
# preceding intervals, so the first kick spans the mean of the old and the new interval.
function cheapest(dt, longest, field_dt_max, cost; events = Inf, previous = nothing)
    best, moving, priming = nothing, sum(COUNTS .* MOBILE), previous === nothing
    for n = 1:12
        divisors = filter(d -> n % d == 0, 1:n)
        for strides in Iterators.product((active ? divisors : (0,) for active in MOBILE)...)
            kicks = map(stride -> stride == 0 ? 0 : n ÷ stride, strides)
            intervals = map(k -> k == 0 ? 0.0 : dt / k, kicks)
            old = priming ? (; fast = dt / n, species = intervals) : previous
            all(intervals .<= longest) &&
                all((old.species .+ intervals) ./ 2 .<= longest) &&
                max(dt / n, (old.fast + dt / n) / 2) <= field_dt_max || continue
            count = sum(kicks) + n + priming * (1 + sum(MOBILE))
            price = cost.field * (n + priming) + cost.charge * (n + 1) * sum(COUNTS)
            price += cost.transport * n * moving
            price += cost.kick * (sum(kicks .* COUNTS) + priming * moving)
            count <= events && (best === nothing || price < best[3]) || continue
            best = (n, strides, price, count)
        end
    end
    return best
end
choice(plan) = (plan.n_sub, plan.species_stride, plan.receipt.cost, plan.receipt.events)

@testset "A plan costs least among all divisions and the next step follows it" begin
    species, longest = roster(1), (0.34, 0.5, 0.0)
    plan(cost_weights; dt = 1, more...) = plan_empic_schedule(
        line(),
        species,
        dt;
        mobile = collect(MOBILE),
        species_dt_max = longest,
        n_sub_candidates = 1:12,
        cost_weights,
        more...,
    )
    # Expensive kicks pay for more field intervals: two and three kicks need six of them.
    @test choice(plan(KICKS)) == cheapest(1, longest, 1, KICKS)
    @test choice(plan(KICKS))[1:2] == (6, (2, 3, 0))
    @test choice(plan(EQUAL)) == cheapest(1, longest, 1, EQUAL)
    @test choice(plan(EQUAL)) != choice(plan(KICKS))
    # Three intervals cost 4 + 40 + 21 + 13*28 = 429. Six need only five kicks
    # across the two mobile rows and cost 7 + 70 + 42 + 13*23 = 418. Charging for
    # both ends of every interval would reverse the choice and reject a budget of 418.
    weighted = merge(EQUAL, (; kick = 13))
    priced(limit) = plan(weighted; n_sub_candidates = (3, 6), cost_budget = limit)
    @test choice(priced(nothing)) == (6, (2, 3, 0), 418, 14)
    @test priced(418).receipt.work.charge_marker_visits == 70
    @test_throws "no feasible dividing EMPIC schedule" priced(417)
    @test choice(plan(KICKS; event_budget = 13)) == cheapest(1, longest, 1, KICKS; events = 13)
    @test choice(plan(KICKS; field_dt_max = 0.15)) == cheapest(1, longest, 0.15, KICKS)
    @test choice(plan(KICKS; n_sub_candidates = (7, 3, 3)))[1] == 3
    # Twelve field intervals cost as much as six if only kicks count. The smaller number wins.
    free = map(zero, EQUAL)
    @test choice(plan((; free..., kick = 1))) == cheapest(1, longest, 1, (; free..., kick = 1))
    still = plan_empic_schedule(line(), species, 1; mobile = falses(3), species_dt_max = zeros(3))
    @test (still.n_sub, still.species_stride) == (1, (0, 0, 0))
    # The shortest step cannot be divided.
    shortest = plan(EQUAL; dt = 2floatmin(), species_dt_max = (1, 1, 0), field_dt_max = 1)
    @test shortest.n_sub == 1

    # A budget may be used up. Without limits on the intervals the step stays undivided.
    for limits in (longest, (1, 1, 0))
        best = cheapest(1, limits, 1, KICKS)
        budgets = (cost_budget = best[3], event_budget = best[4])
        spent = plan(KICKS; species_dt_max = limits, budgets...)
        @test choice(spent) == best
        es = EMPIC1D(line(), species, spent; neutrality = :neutralize)
        @test (es.n_sub, Tuple(es.collection.schedule.stride)) == best[1:2]
    end
    # The search examines three numbers. One interval is too long, so it only tries the
    # divisor 1 of three and the divisors 1 and 2 of six.
    searched = plan(KICKS; n_sub_candidates = (1, 3, 6), search_budget = 6).receipt.search
    @test searched == (candidates = 3, examined = 3, divisor_checks = 3)
    # The second of three numbers already costs more than the undivided step.
    quick = (species_dt_max = (1, 1, 0), n_sub_candidates = 1:3, search_budget = 3)
    @test plan(EQUAL; quick...).receipt.search == (candidates = 3, examined = 2, divisor_checks = 1)

    first_plan = plan(KICKS)
    es = EMPIC1D(line(), species, first_plan; neutrality = :neutralize)
    init_empic!(es, species)
    # Half of the first intervals still counts in the later steps. Without it, seven field
    # intervals or four kicks of each species would do in the third one.
    steps = ((KICKS, longest, 1 / 6), (KICKS, longest, 1 / 6), (EQUAL, 0.8 .* longest, 0.15))
    for (cost_weights, species_dt_max, field_dt_max) in steps
        carried = Tuple(es.collection.schedule.last_species_dt)
        previous = es.step[] == 0 ? nothing : (; fast = es.last_sub_dt[], species = carried)
        next = plan_empic_schedule(
            es,
            1;
            species_dt_max,
            n_sub_candidates = 1:12,
            field_dt_max,
            cost_weights,
        )
        @test choice(next) == cheapest(1, species_dt_max, field_dt_max, cost_weights; previous)
        receipt = next.receipt
        clock, before = receipt.clock, es.time[]
        set_empic1d_schedule!(es, next)
        step_empic!(es, species, next.dt)
        @test (es.time[], es.step[], es.n_sub) == (clock.next_time, clock.next_step, next.n_sub)
        @test clock.elapsed == Q(es.time[]) - Q(before)
        @test clock.represented_partition == next.n_sub * Q(es.last_sub_dt[])
        @test clock.partition_defect == clock.represented_partition - 1
        @test clock.clock_roundoff == clock.elapsed - clock.represented_partition
        kicks = electromagnetic_diagnostics(es, species).last_species_dt
        @test kicks == collect(receipt.species_dt)
        # The first field interval and kick are centered on the start of the step.
        old = something(previous, (; fast = es.last_sub_dt[], species = kicks))
        field, spans = Q(old.fast) + Q(es.last_sub_dt[]), Q.(old.species) .+ Q.(kicks)
        @test receipt.exact_first_field_interval == field / 2
        @test receipt.first_field_interval == Float64(field / 2)
        @test collect(receipt.exact_first_species_kick_dt) == spans ./ 2
        @test collect(receipt.first_species_kick_dt) == Float64.(spans ./ 2)
        @test receipt.represented_kick_spacing == next.species_stride .* Q(es.last_sub_dt[])
    end
    @test (es.n_sub, Tuple(es.collection.schedule.stride)) == (8, (1, 2, 0))
    # The plan belongs to the state for which it was made.
    @test_throws "completed boundary changed" set_empic1d_schedule!(es, first_plan)

    square, sheet = FourierGrid((4, 4), (4.0, 4.0)), roster(2)
    options = (; species_dt_max = longest, n_sub_candidates = 1:12)
    next = plan_empic_schedule(square, sheet, 1; mobile = collect(MOBILE), options...)
    es = EMPIC(square, sheet, next; neutrality = :neutralize)
    @test (es.n_sub, Tuple(es.collection.schedule.stride)) == choice(next)[1:2]
    next = plan_empic_schedule(es, sheet, 1; cost_weights = KICKS, options...)
    set_empic_schedule!(es, next; species = sheet)
    @test (es.n_sub, Tuple(es.collection.schedule.stride)) == (6, (2, 3, 0))
end

@testset "Equal particle counts cannot exchange population ceilings" begin
    for T in (Float32, Float64),
        (model, apply!) in ((EMPIC, set_empic_schedule!), (EMPIC1D, set_empic1d_schedule!))

        g = FourierGrid((4,), (T(4),))
        fast = ParticleSet{1,T}(1; q = -1, m = 1)
        slow = ParticleSet{1,T}(1; q = 1, m = 16)
        rows = [fast, slow]
        plan = plan_empic_schedule(
            g,
            rows,
            one(T);
            species_dt_max = (T(1 / 4), one(T)),
            n_sub_candidates = (4,),
        )
        @test plan.species_stride == (1, 4)
        # Copying the vector keeps the population identities and order.
        @test model(g, copy(rows), plan).n_sub == 4
        message = "roster or completed boundary changed"
        for changed in (reverse(rows), deepcopy(rows))
            @test_throws message model(g, changed, plan)
            target = model(g, changed; species_stride = [1, 1])
            init_empic!(target, changed)
            @test_throws message apply!(target, plan)
            @test target.n_sub == 1 && target.collection.schedule.stride == [1, 1]
        end
        fast.m = T(2)
        @test_throws message model(g, rows, plan)
    end
end

@testset "Infeasible requests and altered plans are rejected" begin
    species, longest, mobile = roster(1), (0.34, 0.5, 0.0), collect(MOBILE)
    ask(dt = 1; options...) =
        () -> plan_empic_schedule(
            line(),
            species,
            dt;
            mobile,
            species_dt_max = longest,
            n_sub_candidates = 1:12,
            options...,
        )
    good = ask()()
    collection(; options...) =
        EMPIC1D(line(), species; mobile, neutrality = :neutralize, options...)
    function advanced(dt = 1; time = 2.0, step = 1)
        state = collection()
        step_empic!(init_empic!(state, species), species, dt)
        state.time[], state.step[] = time, step
        return state
    end
    es, calendar = collection(), collection(; species_dt = [1, 1, 0], event_budget = 8)
    odd = collection(; n_sub = 2, species_stride = [2, 2, 0])
    odd.n_sub = 3
    follow(state, sets = species; limits...) =
        () -> plan_empic_schedule(state, sets, 1; species_dt_max = (1, 1, 0), limits...)
    function altered(; dt = good.dt, stride = good.species_stride, changes...)
        receipt = merge(good.receipt, changes)
        plan = EMPICSchedulePlan(dt, good.n_sub, stride, receipt, good._binding, good._history)
        return () -> set_empic1d_schedule!(es, plan; species)
    end
    single = EMPICSchedulePlan(1.0f0, 1, (1, 1, 0), good.receipt, good._binding, good._history)
    swapped = species[[2, 1, 3]]
    shifted(values) = view([1, values...], Base.IdentityUnitRange(2:4))
    # The mean of this interval and of the next one, 1, is a limit that its rounded value exceeds.
    long = 1 + 3eps()
    halfway = (species_dt_max = ((1 + Q(long)) / 2, 2, 0), field_dt_max = 2, n_sub_candidates = 1:1)
    check_inputs(
        "needs a positive represented macro duration" => ask(0),
        "macro duration requires dt = 0 or" => ask(floatmin()),
        "before conversion" => ask(prevfloat(BigFloat(2floatmin()))),
        "species must be a typed vector" =>
            () -> plan_empic_schedule(line(), [1, 2], 1; species_dt_max = (1, 1)),
        "one Boolean mobility flag per population" => ask(; mobile = [true]),
        "field_dt_max must be finite and nonnegative" => ask(; field_dt_max = -1),
        "field_dt_max must be positive" => ask(; field_dt_max = 0),
        "one entry per population" => ask(; species_dt_max = (1,)),
        "offset arrays are not supported" => ask(; species_dt_max = shifted(longest)),
        "positive on mobile rows and zero on fixed rows" => ask(; species_dt_max = (1, 1, 1)),
        "needs field, charge, transport and kick entries" => ask(; cost_weights = (; field = 1)),
        "at least one EMPIC cost weight" => ask(; cost_weights = map(zero, EQUAL)),
        "n_sub_candidates must be nonempty" => ask(; n_sub_candidates = ()),
        "n_sub_candidates must be nonempty and fit" => ask(; search_budget = 11),
        "offset arrays are not supported" => ask(; n_sub_candidates = shifted((3, 4, 6))),
        "n_sub candidate must be a positive integer" => ask(; n_sub_candidates = (0,)),
        "event_budget must be a positive integer" => ask(; event_budget = 0),
        # The two numbers and three divisors 1, 1 and 2 need five searches. In the other case
        # the second number is too dear at once, so two numbers and one divisor need three.
        "exhausted search_budget" =>
            ask(; cost_weights = KICKS, n_sub_candidates = (3, 6), search_budget = 4),
        "exhausted search_budget" =>
            ask(; species_dt_max = (1, 1, 0), n_sub_candidates = (1, 2), search_budget = 2),
        "no feasible dividing EMPIC schedule" => ask(; cost_budget = 1),
        "no feasible dividing EMPIC schedule" => ask(; event_budget = 5),
        "a prior kick interval has no admissible stride" => follow(advanced(; time = 2.0^60)),
        # A unit interval can reach 2^53 from below, but another cannot advance it.
        "no feasible dividing EMPIC schedule" => follow(advanced(; time = 2.0^53)),
        "no feasible dividing EMPIC schedule" => follow(advanced(long); halfway...),
        "cannot advance the completed step counter" => follow(advanced(; step = typemax(Int))),
        "inconsistent with its completed clock" => follow(advanced(; time = 1 / 2)),
        "population membership/order changed" => follow(advanced(), swapped),
        "population membership/order changed" =>
            () -> set_empic1d_schedule!(advanced(), good; species = swapped),
        "positive divisors of n_sub" => follow(odd),
        "requires a dividing collection" => follow(calendar),
        "pass the species roster" => () -> plan_empic_schedule(es, 1; species_dt_max = longest),
        "pass species when applying" => () -> set_empic1d_schedule!(es, good),
        "plan precision differs" => () -> set_empic1d_schedule!(es, single; species),
        "plan precision differs" => () -> EMPIC1D(line(), species, single),
        "use the EMPIC schedule plan" => () -> EMPIC1D(line(), species, good; n_sub = 2),
        "roster or completed boundary changed" => () -> EMPIC1D(line(), swapped, good),
        "duration or arithmetic mode differs" => altered(; dt = floatmin()),
        "positive divisors of n_sub" => altered(; stride = (2, 1, 0)),
        "field interval is infeasible" => altered(; dt = 100.0),
        "field cadence differs" => altered(; field_dt = 1.0),
        "species 1 exceeds its duration ceiling" =>
            altered(; stride = (good.n_sub, good.species_stride[2:3]...)),
        "species 1 cadence differs" => altered(; species_dt = (1.0, 1.0, 0.0)),
        "work, budget or clock differs" => altered(; cost = 1),
    )
    without_subnormals() do
        check_inputs(
            "requires nearest rounding and gradual underflow" => ask(),
            "duration or arithmetic mode differs" => altered(),
        )
    end
end
