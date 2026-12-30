"""
    EMPICSchedulePlan

A dividing EMPIC proposal for one represented macro duration. The chosen
`n_sub` and `species_stride` are constructor inputs. The `receipt` records
represented intervals, scheduled work, and the projected clock.
"""
struct EMPICSchedulePlan{T<:Union{Float32,Float64}}
    dt::T
    n_sub::Int
    species_stride::Tuple{Vararg{Int}}
    receipt::NamedTuple
    _binding::NamedTuple
    _history::NamedTuple
end

function _empic_planning_count(name, value)
    value isa Integer && !(value isa Bool) && 1 <= value <= typemax(Int) ||
        throw(ArgumentError("$name must be a positive integer fitting Int"))
    return Int(value)
end

function _empic_planning_exact(name, value)
    value isa Union{Integer,Rational,AbstractFloat} && isfinite(value) && value >= 0 ||
        throw(ArgumentError("$name must be finite and nonnegative"))
    return _exact_rational(value)
end

function _empic_planning_binding(g, species, mobile, plan = nothing)
    _espic_validate_collection_type(species, g)
    mobile isa AbstractVector{Bool} && axes(mobile, 1) == Base.OneTo(length(species)) || throw(
        ArgumentError("EMPIC schedule planning needs one Boolean mobility flag per population"),
    )
    # Ceilings follow the ordered populations. Equal marker counts do
    # not distinguish a fast species from a slow one. A retained plan
    # should not keep the particle arrays alive after a run.
    rows = Tuple(species)
    owners = if plan === nothing
        map(WeakRef, rows)
    else
        saved = get(plan._binding, :owners, ())
        length(saved) == length(rows) &&
            all(pair -> pair[1] isa WeakRef && pair[1].value === pair[2], zip(saved, rows)) ||
            throw(ArgumentError("EMPIC schedule plan roster or completed boundary changed; replan"))
        saved
    end
    return (
        n = g.n,
        lengths = g.L,
        mobile = Tuple(mobile),
        populations = map(nparticles, rows),
        charge_mass = map(ps -> (ps.q, ps.m), rows),
        owners = owners,
    )
end

function _empic_planning_history(es, work)
    work.schedule isa _EMPICSpeciesSchedule || throw(
        ArgumentError(
            "EMPIC schedule planning requires a dividing collection; opt in with species_stride",
        ),
    )
    _empic_collection_validate_schedule(es, work.schedule)
    _empic_collection_validate_phase(es)
    return (
        time = es.time[],
        step = es.step[],
        full = es.last_dt[],
        fast = es.last_sub_dt[],
        species = Tuple(work.schedule.last_species_dt),
    )
end

function _empic_planning_opening(::Type{T}, count) where {T}
    return (
        time = zero(T),
        step = 0,
        full = zero(T),
        fast = zero(T),
        species = ntuple(_ -> zero(T), count),
    )
end

function _empic_planning_ceilings(binding, field, species)
    field_cap = _empic_planning_exact("field_dt_max", field)
    field_cap > 0 || throw(ArgumentError("field_dt_max must be positive"))
    species isa Union{Tuple,AbstractVector} && length(species) == length(binding.mobile) ||
        throw(ArgumentError("species_dt_max must have one entry per population"))
    species isa AbstractVector && Base.require_one_based_indexing(species)
    row_caps = Tuple(_empic_planning_exact("species_dt_max", h) for h in species)
    for (active, cap) in zip(binding.mobile, row_caps)
        active == (cap > 0) || throw(
            ArgumentError("species_dt_max must be positive on mobile rows and zero on fixed rows"),
        )
    end
    return (field = field_cap, species = row_caps)
end

function _empic_planning_weights(weights)
    required = (:field, :charge, :transport, :kick)
    weights isa NamedTuple &&
        length(weights) == length(required) &&
        all(name -> haskey(weights, name), required) ||
        throw(ArgumentError("EMPIC cost_weights needs field, charge, transport and kick entries"))
    result = NamedTuple{required}(
        map(name -> _empic_planning_exact("cost weight $name", weights[name]), required),
    )
    any(>(0), result) || throw(ArgumentError("at least one EMPIC cost weight must be positive"))
    return result
end

function _empic_planning_candidates(candidates, search_budget)
    candidates isa Union{Tuple,AbstractVector} && 0 < length(candidates) <= search_budget ||
        throw(ArgumentError("n_sub_candidates must be nonempty and fit search_budget"))
    candidates isa AbstractVector && Base.require_one_based_indexing(candidates)
    return sort!(unique!(Int[_empic_planning_count("n_sub candidate", n) for n in candidates]))
end

function _empic_planning_divisors(n_sub, available)
    probes = isqrt(n_sub)
    probes <= available || throw(ArgumentError("EMPIC schedule search exhausted search_budget"))
    small, large = Int[], Int[]
    for d = 1:probes
        q, remainder = divrem(n_sub, d)
        iszero(remainder) || continue
        push!(small, d)
        q == d || push!(large, q)
    end
    append!(small, Iterators.reverse(large))
    return small, probes
end

function _empic_planning_field_interval(dt::T, n_sub, cap, history) where {T}
    fast = dt / n_sub
    isfinite(fast) && 2 * floatmin(T) <= fast <= dt && _exact_rational(fast) <= cap ||
        return nothing
    previous = iszero(history.step) ? fast : history.fast
    first = previous / 2 + fast / 2
    exact_first = (_exact_rational(previous) + _exact_rational(fast)) / 2
    isfinite(first) && _exact_rational(first) <= cap && exact_first <= cap || return nothing
    return (; fast, first, exact_first)
end

function _empic_planning_species_interval(
    dt::T,
    fast,
    n_sub,
    kicks,
    cap,
    previous,
    priming,
) where {T}
    interval = dt / kicks
    isfinite(interval) && fast <= interval <= dt || return nothing
    represented = _exact_rational(interval)
    represented <= cap || return nothing
    spacing = (n_sub ÷ kicks) * _exact_rational(fast)
    spacing <= cap || return nothing
    opening = priming ? interval : previous
    first = opening / 2 + interval / 2
    # The rounded kick can land exactly on the ceiling while the two
    # carried half levels span more than the caller allowed.
    exact_first = priming ? represented : (_exact_rational(previous) + represented) / 2
    exact_first <= cap || return nothing
    if !priming
        isfinite(first) && _exact_rational(first) <= cap || return nothing
    end
    return (; interval, first, exact_first, spacing)
end

function _empic_planning_row(dt, fast, n_sub, divisors, cap, previous, priming)
    lo, hi = 1, length(divisors) + 1
    best = nothing
    while lo < hi
        mid = lo + (hi - lo) ÷ 2
        trial =
            _empic_planning_species_interval(dt, fast, n_sub, divisors[mid], cap, previous, priming)
        if trial === nothing
            lo = mid + 1
        else
            best = (; kicks = divisors[mid], trial...)
            hi = mid
        end
    end
    return best
end

function _empic_planning_rows(dt::T, n_sub, fast, divisors, binding, ceilings, history) where {T}
    count = length(binding.mobile)
    kicks = zeros(Int, count)
    intervals, first = zeros(T, count), zeros(T, count)
    spacing = fill(zero(_EMPICEventQ), count)
    exact_first = copy(spacing)
    priming = iszero(history.step)
    for i in eachindex(kicks)
        binding.mobile[i] || continue
        row = _empic_planning_row(
            dt,
            fast,
            n_sub,
            divisors,
            ceilings.species[i],
            history.species[i],
            priming,
        )
        row === nothing && return nothing
        kicks[i], intervals[i], first[i], spacing[i] =
            row.kicks, row.interval, row.first, row.spacing
        exact_first[i] = row.exact_first
    end
    strides = map(k -> iszero(k) ? 0 : n_sub ÷ k, kicks)
    return (
        kicks = Tuple(kicks),
        strides = Tuple(strides),
        intervals = Tuple(intervals),
        first = Tuple(first),
        exact_first = Tuple(exact_first),
        spacing = Tuple(spacing),
    )
end

function _empic_planning_work(n_sub, kicks, binding, priming)
    populations = binding.populations
    all_markers = sum(big, populations; init = big(0))
    moving_markers =
        sum((big(n) for (n, active) in zip(populations, binding.mobile) if active); init = big(0))
    population_kicks = sum(big, kicks; init = big(0))
    marker_kicks = sum((big(n) * k for (n, k) in zip(populations, kicks)); init = big(0))
    return (
        field_steps = n_sub,
        magnetic_primes = Int(priming),
        population_kicks = population_kicks,
        population_primes = priming ? count(identity, binding.mobile) : 0,
        # Only the first interval deposits its opening charge. Subsequent
        # intervals reuse the preceding endpoint in _empic_collection_opening_charge!.
        charge_marker_visits = (big(n_sub) + 1) * all_markers,
        transport_marker_visits = big(n_sub) * moving_markers,
        marker_kicks = marker_kicks,
        marker_primes = priming ? moving_markers : big(0),
    )
end

function _empic_planning_cost(work, weights)
    return weights.field * (big(work.field_steps) + work.magnetic_primes) +
           weights.charge * work.charge_marker_visits +
           weights.transport * work.transport_marker_visits +
           weights.kick * (work.marker_kicks + work.marker_primes)
end

_empic_planning_events(work) =
    work.population_kicks + work.field_steps + work.magnetic_primes + work.population_primes

function _empic_planning_duration(dt, field, n_sub, history)
    next_time = try
        _fixed_step_replayed_time(field.fast, n_sub, history.time)
    catch error
        error isa ArgumentError || rethrow()
        return nothing
    end
    elapsed = _exact_rational(next_time) - _exact_rational(history.time)
    partition = n_sub * _exact_rational(field.fast)
    return (
        next_time = next_time,
        next_step = history.step + 1,
        elapsed = elapsed,
        represented_partition = partition,
        partition_defect = partition - _exact_rational(dt),
        clock_roundoff = elapsed - partition,
    )
end

function _plan_empic_schedule(
    ::Type{T},
    binding,
    history,
    dt;
    species_dt_max,
    field_dt_max = dt,
    n_sub_candidates = 1:64,
    cost_weights = (field = 1, charge = 1, transport = 1, kick = 1),
    event_budget = nothing,
    cost_budget = nothing,
    search_budget = 100_000,
) where {T<:Union{Float32,Float64}}
    _boris_accuracy_mode() || throw(
        ArgumentError("EMPIC schedule planning requires nearest rounding and gradual underflow"),
    )
    represented = _require_resolved_dt(
        "EMPIC planned macro duration",
        _validated_nonnegative_dt(T, dt; name = "EMPIC planned macro duration"),
    )
    represented > zero(T) ||
        throw(ArgumentError("EMPIC schedule planning needs a positive represented macro duration"))
    _require_original_dt("EMPIC planned macro duration", represented, dt)
    history.step < typemax(Int) ||
        throw(ArgumentError("EMPIC schedule planning cannot advance the completed step counter"))
    ceilings = _empic_planning_ceilings(binding, field_dt_max, species_dt_max)
    weights = _empic_planning_weights(cost_weights)
    limit = _empic_planning_count("search_budget", search_budget)
    candidates = _empic_planning_candidates(n_sub_candidates, limit)
    event_cap =
        event_budget === nothing ? nothing : _empic_planning_count("event_budget", event_budget)
    cost_cap = cost_budget === nothing ? nothing : _empic_planning_exact("cost_budget", cost_budget)
    minimum_kicks = map(Int, binding.mobile)
    priming = iszero(history.step)
    examined, divisor_checks = 0, 0
    best = nothing
    for n_sub in candidates
        examined < limit - divisor_checks ||
            throw(ArgumentError("EMPIC schedule search exhausted search_budget"))
        examined += 1
        minimum_work = _empic_planning_work(n_sub, minimum_kicks, binding, priming)
        event_cap !== nothing && _empic_planning_events(minimum_work) > event_cap && break
        lower_cost = _empic_planning_cost(minimum_work, weights)
        cost_cap !== nothing && lower_cost > cost_cap && break
        # Candidates increase by n_sub, so a later equal cost also loses the
        # fast-step-count tie break. The mandatory work cannot decrease.
        best !== nothing && lower_cost >= best.cost && break
        field = _empic_planning_field_interval(represented, n_sub, ceilings.field, history)
        field === nothing && continue
        fastest_ok = all(eachindex(binding.mobile)) do i
            !binding.mobile[i] ||
                _empic_planning_species_interval(
                    represented,
                    field.fast,
                    n_sub,
                    n_sub,
                    ceilings.species[i],
                    history.species[i],
                    priming,
                ) !== nothing
        end
        fastest_ok || continue
        divisors, probes = if any(binding.mobile)
            _empic_planning_divisors(n_sub, limit - divisor_checks - examined)
        else
            ((1,), 0)
        end
        divisor_checks += probes
        rows = _empic_planning_rows(
            represented,
            n_sub,
            field.fast,
            divisors,
            binding,
            ceilings,
            history,
        )
        rows === nothing && continue
        work = _empic_planning_work(n_sub, rows.kicks, binding, priming)
        events = _empic_planning_events(work)
        event_cap !== nothing && events > event_cap && continue
        cost = _empic_planning_cost(work, weights)
        cost_cap !== nothing && cost > cost_cap && continue
        best !== nothing && cost >= best.cost && continue
        clock = _empic_planning_duration(represented, field, n_sub, history)
        clock === nothing && continue
        best = (; n_sub, field, rows, work, events, cost, clock)
    end
    best === nothing && throw(
        ArgumentError(
            "no feasible dividing EMPIC schedule meets the durations, carried phase and budgets",
        ),
    )
    receipt = (
        field_dt = best.field.fast,
        first_field_interval = best.field.first,
        exact_first_field_interval = best.field.exact_first,
        species_dt = best.rows.intervals,
        first_species_kick_dt = best.rows.first,
        exact_first_species_kick_dt = best.rows.exact_first,
        represented_kick_spacing = best.rows.spacing,
        kicks_by_species = best.rows.kicks,
        work = best.work,
        events = best.events,
        cost = best.cost,
        clock = best.clock,
        ceilings = ceilings,
        cost_weights = weights,
        budgets = (events = event_cap, cost = cost_cap, search = limit),
        search = (
            candidates = length(candidates),
            examined = examined,
            divisor_checks = divisor_checks,
        ),
    )
    return EMPICSchedulePlan(represented, best.n_sub, best.rows.strides, receipt, binding, history)
end

"""
    plan_empic_schedule(grid, species, dt; mobile, species_dt_max, field_dt_max=dt,
                        n_sub_candidates=1:64, cost_weights, event_budget, cost_budget,
                        search_budget=100_000)
    plan_empic_schedule(state, dt; species_dt_max, kwargs...)
    plan_empic_schedule(state, species, dt; species_dt_max, kwargs...)

Select the least-cost feasible dividing schedule among the given fast step
counts. Use zero ceilings for fixed populations. The grid form plans an
opening step from time zero. The state form includes the accepted fast
and species half levels and uses the bound populations when omitted.
A plan refers to the ordered population objects and their charges and
masses. Replan after replacing, reordering or changing the populations.
Each candidate uses the actual represented division and smallest feasible
number of kicks dividing its fast step count. The cost is a weighted count
of scheduled work. A completed search or an infeasibility error leaves the
solver phase untouched.
"""
function plan_empic_schedule(
    g::FourierGrid{D,T},
    species::AbstractVector,
    dt::Real;
    mobile::AbstractVector{Bool} = trues(length(species)),
    kwargs...,
) where {D,T<:Union{Float32,Float64}}
    binding = _empic_planning_binding(g, species, mobile)
    history = _empic_planning_opening(T, length(mobile))
    return _plan_empic_schedule(T, binding, history, dt; kwargs...)
end

function plan_empic_schedule(es::Union{EMPIC,EMPIC1D}, species::AbstractVector, dt::Real; kwargs...)
    work = _empic_collection(es)
    history = _empic_planning_history(es, work)
    work.initialized[] && _empic_collection_bound(work, species)
    binding = _empic_planning_binding(es.g, species, work.mobile)
    return _plan_empic_schedule(eltype(es.rho_n), binding, history, dt; kwargs...)
end

function plan_empic_schedule(es::Union{EMPIC,EMPIC1D}, dt::Real; kwargs...)
    work = _empic_collection(es)
    work.initialized[] || throw(
        ArgumentError("pass the species roster to plan before initializing the EMPIC collection"),
    )
    return plan_empic_schedule(es, work.owners, dt; kwargs...)
end

function _empic_validate_planned_choice(plan::EMPICSchedulePlan{T}, binding, history) where {T}
    isequal(binding, plan._binding) && isequal(history, plan._history) ||
        throw(ArgumentError("EMPIC schedule plan roster or completed boundary changed; replan"))
    _boris_accuracy_mode() &&
        isfinite(plan.dt) &&
        plan.dt >= 2 * floatmin(T) &&
        history.step < typemax(Int) ||
        throw(ArgumentError("EMPIC schedule plan duration or arithmetic mode differs"))
    strides = collect(Int, plan.species_stride)
    _empic_validate_species_schedule(binding.mobile, plan.n_sub, strides)
    receipt = plan.receipt
    ceilings = _empic_planning_ceilings(binding, receipt.ceilings.field, receipt.ceilings.species)
    field = _empic_planning_field_interval(plan.dt, plan.n_sub, ceilings.field, history)
    field === nothing && throw(ArgumentError("EMPIC schedule plan field interval is infeasible"))
    isequal(
        (field.fast, field.first, field.exact_first),
        (receipt.field_dt, receipt.first_field_interval, receipt.exact_first_field_interval),
    ) || throw(ArgumentError("EMPIC schedule plan field cadence differs"))
    priming = iszero(history.step)
    kicks = ntuple(length(strides)) do i
        iszero(strides[i]) ? 0 : plan.n_sub ÷ strides[i]
    end
    for i in eachindex(strides)
        if binding.mobile[i]
            row = _empic_planning_species_interval(
                plan.dt,
                field.fast,
                plan.n_sub,
                kicks[i],
                ceilings.species[i],
                history.species[i],
                priming,
            )
            row === nothing &&
                throw(ArgumentError("EMPIC schedule plan species $i exceeds its duration ceiling"))
            actual = (row.interval, row.first, row.exact_first, row.spacing)
        else
            actual = (zero(T), zero(T), zero(_EMPICEventQ), zero(_EMPICEventQ))
        end
        isequal(
            actual,
            (
                receipt.species_dt[i],
                receipt.first_species_kick_dt[i],
                receipt.exact_first_species_kick_dt[i],
                receipt.represented_kick_spacing[i],
            ),
        ) || throw(ArgumentError("EMPIC schedule plan species $i cadence differs"))
    end
    work = _empic_planning_work(plan.n_sub, kicks, binding, priming)
    weights = _empic_planning_weights(receipt.cost_weights)
    events, cost = _empic_planning_events(work), _empic_planning_cost(work, weights)
    clock = _empic_planning_duration(plan.dt, field, plan.n_sub, history)
    isequal(
            (work, kicks, events, cost, clock),
            (receipt.work, receipt.kicks_by_species, receipt.events, receipt.cost, receipt.clock),
        ) &&
        clock !== nothing &&
        (receipt.budgets.events === nothing || events <= receipt.budgets.events) &&
        (receipt.budgets.cost === nothing || cost <= receipt.budgets.cost) ||
        throw(ArgumentError("EMPIC schedule plan work, budget or clock differs"))
    return strides
end

function _apply_empic_schedule_plan!(es, plan::EMPICSchedulePlan{T}, species) where {T}
    T === eltype(es.rho_n) || throw(ArgumentError("EMPIC schedule plan precision differs"))
    work = _empic_collection(es)
    if species === nothing
        work.initialized[] ||
            throw(ArgumentError("pass species when applying a plan before initializing EMPIC"))
        species = work.owners
    end
    work.initialized[] && _empic_collection_bound(work, species)
    binding = _empic_planning_binding(es.g, species, work.mobile, plan)
    history = _empic_planning_history(es, work)
    strides = _empic_validate_planned_choice(plan, binding, history)
    return _set_empic_collection_schedule!(es, plan.n_sub, strides)
end

function _empic_construct_from_schedule(
    constructor,
    g::FourierGrid{D,T},
    species,
    plan,
    mobile,
    kwargs,
) where {D,T}
    plan isa EMPICSchedulePlan{T} || throw(ArgumentError("EMPIC schedule plan precision differs"))
    all(name -> !haskey(kwargs, name), (:n_sub, :species_stride, :species_dt, :error_control)) ||
        throw(ArgumentError("use the EMPIC schedule plan as the constructor's schedule proposal"))
    binding = _empic_planning_binding(g, species, mobile, plan)
    history = _empic_planning_opening(T, length(mobile))
    strides = _empic_validate_planned_choice(plan, binding, history)
    return constructor(g, species; mobile, n_sub = plan.n_sub, species_stride = strides, kwargs...)
end

EMPIC(
    g::FourierGrid,
    species::AbstractVector,
    plan::EMPICSchedulePlan;
    mobile = Bool[plan._binding.mobile...],
    kwargs...,
) = _empic_construct_from_schedule(EMPIC, g, species, plan, mobile, kwargs)

EMPIC1D(
    g::FourierGrid{1},
    species::AbstractVector,
    plan::EMPICSchedulePlan;
    mobile = Bool[plan._binding.mobile...],
    kwargs...,
) = _empic_construct_from_schedule(EMPIC1D, g, species, plan, mobile, kwargs)

set_empic_schedule!(es::EMPIC, plan::EMPICSchedulePlan; species = nothing) =
    _apply_empic_schedule_plan!(es, plan, species)

set_empic1d_schedule!(es::EMPIC1D, plan::EMPICSchedulePlan; species = nothing) =
    _apply_empic_schedule_plan!(es, plan, species)
