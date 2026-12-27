include("empic_ngp_nominal.jl")
include("empic_ngp_continuity.jl")

# A macro attempt consumes its resources even if its private fields and
# particles are discarded. Only the accepted candidate replaces the origin.
function _empic1d_ngp_macro_h(::Type{T}, gap, minimum) where {T}
    represented = _from_exact(T, gap)
    if _exact_rational(represented) > gap
        represented = prevfloat(represented)
    end
    represented >= minimum ||
        throw(ArgumentError("one-sided NGP macro source gap is below its represented h_min"))
    return represented
end

_empic1d_ngp_localization_cost(budget) =
    (evaluations = budget.evaluations[], root_candidates = budget.roots[])
_empic1d_ngp_localization_delta(after, before) = map(-, after, before)

function _empic1d_ngp_attempt_totals(rows)
    costs = _ec_zero_costs()
    evaluations = candidates = 0
    for row in rows
        costs = _ec_cost_add(costs, row.costs)
        evaluations = Base.checked_add(evaluations, row.localization.evaluations)
        candidates = Base.checked_add(candidates, row.localization.root_candidates)
    end
    return (; costs, localization = (evaluations = evaluations, root_candidates = candidates))
end

function _empic1d_ngp_retry(failure::_EMPIC1DNGPTravelReject, attempted)
    return (
        reason = :travel,
        stage = :localization,
        population = failure.population,
        particle = failure.particle,
        defect = nothing,
        duration = failure.duration,
    )
end

function _empic1d_ngp_retry(failure::_EMPICCoupledReject, attempted)
    failure.stage === :origin && return nothing
    failure.reason in (
        :embedded_defect,
        :field_constraint,
        :nonfinite_velocity,
        :nonfinite_field,
        :travel,
        :ambiguous_position,
    ) || return nothing
    iszero(attempted) && return nothing
    return (
        reason = failure.reason,
        stage = failure.stage,
        population = failure.species,
        particle = failure.particle,
        defect = failure.defect,
        duration = _exact_rational(attempted),
    )
end

_empic1d_ngp_retry(failure, attempted) = nothing

function _empic1d_ngp_macro_record!(changed::Set{Tuple{Int,Int,UInt64}}, result, source_before)
    source_after = result.phase.source_time
    source_after >= source_before ||
        throw(ArgumentError("one-sided NGP macro source clock moved backward"))
    jump = result.jump
    if source_after > source_before
        empty!(changed)
    elseif jump === nothing
        throw(ArgumentError("one-sided NGP macro trial made no source progress"))
    end
    jump === nothing && return nothing
    for row in jump.crossings
        id = (row.population, row.particle, row.id)
        id in changed &&
            throw(ArgumentError("one-sided NGP marker changed owner twice at one source time"))
        push!(changed, id)
    end
    return nothing
end

# An owner change can cut an otherwise admissible horizon to an arbitrarily
# short flight. Only reuse that horizon if the measured Euler/Heun defect,
# extrapolated quadratically, fits the error budget. The next chart still
# has to pass a new trial. Form the comparison without floating division.
function _empic1d_ngp_recommend(smooth, jump, horizon, control)
    hint = _ec_recommend(smooth.dt, smooth.norm, control)
    if _ec_recover_horizon(control) && jump !== nothing && horizon > hint
        smooth.norm * _exact_rational(horizon)^2 <= _exact_rational(smooth.dt)^2 && return horizon
    end
    return hint
end

function _empic1d_ngp_macro_work(accepted)
    first_work, last_work = first(accepted).result.work, last(accepted).result.work
    for (a, b) in zip(accepted, Iterators.drop(accepted, 1))
        a.result.work.field_after == b.result.work.field_before &&
            a.result.work.kinetic_after == b.result.work.kinetic_before ||
            throw(ArgumentError("one-sided NGP accepted work history is discontinuous"))
    end
    z = zero(_EMPIC1DNGPQ)
    total(name) = sum(row -> getproperty(row.result.work, name), accepted; init = z)
    work = (
        work_used = total(:work_used),
        work_raw = nothing,
        work_raw_transverse = total(:work_raw_transverse),
        particle_work = total(:particle_work),
        field_before = first_work.field_before,
        field_after = last_work.field_after,
        kinetic_before = first_work.kinetic_before,
        kinetic_after = last_work.kinetic_after,
        field_defect = total(:field_defect),
        particle_defect = total(:particle_defect),
        coupling_defect = total(:coupling_defect),
        total_defect = total(:total_defect),
    )
    work.total_defect == work.field_defect + work.particle_defect + work.coupling_defect &&
        work.total_defect ==
        work.field_after - work.field_before + work.kinetic_after - work.kinetic_before ||
        error("one-sided NGP macro work does not close")
    return work
end

"""
    empic1d_ngp_macro(g, species, owners, fields, dt, error_control; kwargs...)

Build one detached planar NGP macro candidate. The exact source clock lands on
the requested represented duration. Smooth intervals retain their represented
clock additions. Endpoint jumps advance neither clock. All attempts share the
Euler–Heun work limits and localization budgets.

Pass full-time `fields = (Ex=Ex, Ey=Ey, Bz=Bz)` and incoming owners. A continued
macro can use the preceding result's phase and retained `next_h`, `time`,
`source_time` and `elapsed`. Accepted and rejected attempts retain their
ordered work and localization counters. A zero macro duration validates the
incoming phase without taking even a pending zero-time jump. For a retimed
nominal calendar, `pending` supplies one represented interval per population,
including zero for initial and fixed rows. Each due decision replaces its
row in the returned `pending` tuple.
"""
function empic1d_ngp_macro(
    g::FourierGrid{1,T},
    species::AbstractVector{<:ParticleSet{1,T}},
    owners::Union{Nothing,AbstractVector{<:AbstractVector{Int}}},
    fields::NamedTuple{(:Ex, :Ey, :Bz)},
    dt::Real,
    error_control;
    mobile::AbstractVector{Bool} = trues(length(species)),
    c::Real = T(5),
    time::Real = zero(T),
    source_time::Union{Nothing,_EMPIC1DNGPQ} = nothing,
    elapsed::Union{Nothing,_EMPIC1DNGPQ} = nothing,
    next_h::Union{Nothing,Real} = nothing,
    charge_before::Union{Nothing,AbstractVector{T}} = nothing,
    background_charge::Real = zero(T),
    neutralize::Bool = false,
    charge_atol::Real = zero(T),
    field_atol::Real = zero(T),
    jump_rtol::Real = 64eps(T),
    max_evaluations::Int = 100_000,
    max_crossings::Int = 1024,
    nominal::Union{Nothing,NamedTuple} = nothing,
    calendar::Union{Nothing,_EMPIC1DNGPNominalCalendar} = nothing,
    pending::Union{Nothing,Tuple} = nothing,
) where {T<:Union{Float32,Float64}}
    configuration = _empic1d_ngp_configuration(
        T,
        error_control,
        c,
        background_charge,
        neutralize,
        charge_atol,
        field_atol,
        jump_rtol,
    )
    control = configuration.control
    Q = _exact_rational
    context = "one-sided NGP macro duration"
    duration = _require_resolved_dt(context, _validated_nonnegative_dt(T, dt; name = context))
    isfinite(dt) && _stored_nonnegative(dt) && (iszero(dt) || !iszero(duration)) ||
        throw(ArgumentError("one-sided NGP macro duration must remain represented"))
    _require_original_dt(context, duration, dt)
    duration = iszero(duration) ? zero(T) : duration
    before = _empic1d_ngp_public_time(T, time)
    start = source_time === nothing ? Q(before) : source_time
    elapsed_start = elapsed === nothing ? Q(before) : elapsed
    _ec_q(start) && start >= 0 && _ec_q(elapsed_start) && elapsed_start >= 0 ||
        throw(ArgumentError("one-sided NGP macro exact clocks must be finite and nonnegative"))
    finish = start + Q(duration)
    hint = if next_h === nothing
        control.h_max
    else
        _require_finite_positive_real("one-sided NGP next interval", next_h, T)
    end
    control.h_min <= hint <= control.h_max ||
        throw(ArgumentError("one-sided NGP next interval is outside its proposal"))
    next_h === nothing || _require_original_dt("one-sided NGP next interval", hint, next_h)
    charge_before === nothing ||
        (axes(charge_before, 1) == Base.OneTo(only(g.n)) && all(isfinite, charge_before)) ||
        throw(ArgumentError("one-sided NGP carried charge must match the finite planar grid"))
    meter = _ec_meter(control)
    budget = _EMPIC1DNGPLocalizationBudget(max_evaluations, max_crossings)
    axes(mobile, 1) == Base.OneTo(length(species)) ||
        throw(DimensionMismatch("one-sided NGP macro mobility rows differ"))
    mask = BitVector(mobile)
    nominal_state, decisions =
        _empic1d_ngp_nominal_prepare(T, nominal, calendar, mask, start, control.h_min, pending)
    # A retimed transcript retains one pending interval and one proposal
    # interval per row, plus the proposal's event budget.
    schedule_cells = if pending === nothing
        0
    else
        nominal isa NamedTuple{(:interval, :budget)} ||
            throw(ArgumentError("pending NGP intervals require a nominal proposal"))
        Base.checked_add(Base.checked_add(length(pending), length(nominal.interval)), 1)
    end
    accepted = NamedTuple[]
    rejected = NamedTuple[]
    if iszero(duration)
        result = _empic1d_ngp_attempt(
            g,
            species,
            owners,
            fields,
            duration,
            zero(start),
            before,
            start,
            elapsed_start,
            mask,
            configuration,
            meter,
            budget;
            expected_charge = charge_before,
            hold = true,
        )
        phase = merge(result.phase, (next_h = hint,))
        if nominal_state !== nothing
            phase = merge(phase, (calendar = nominal_state,))
        end
        _ec_charge!(meter, :report_cells, Base.checked_add(_ec_report_cells(phase), schedule_cells))
        summary = (
            phase = phase,
            work = result.work,
            accepted = accepted,
            rejected = rejected,
            source_start = start,
            source_finish = finish,
            requested = duration,
            attempts = 0,
            costs = _ec_costs(meter),
            accepted_totals = _empic1d_ngp_attempt_totals(accepted),
            rejected_totals = _empic1d_ngp_attempt_totals(rejected),
            localization = _empic1d_ngp_localization_cost(budget),
        )
        return _empic1d_ngp_nominal_report(summary, decisions, pending, nominal)
    end

    initial_owners = if owners === nothing
        nothing
    else
        axes(owners, 1) == Base.OneTo(length(species)) &&
            all(s -> axes(owners[s], 1) == axes(species[s].weight, 1), eachindex(owners)) ||
            throw(DimensionMismatch("one-sided NGP macro owner rows differ"))
        map(collect, owners)
    end
    changed = Set{Tuple{Int,Int,UInt64}}()
    origin = (
        species = _empic1d_ngp_input_species(g, species),
        owners = initial_owners,
        fields = _empic1d_ngp_input_fields(g, fields),
        charge = charge_before === nothing ? nothing : collect(charge_before),
        time = before,
        source_time = start,
        elapsed = elapsed_start,
    )
    count = 0
    gap = _empic1d_ngp_nominal_gap!(
        nominal_state,
        nominal,
        decisions,
        accepted,
        mask,
        start,
        start,
        finish,
        hint,
        meter,
    )
    attempted = Ref(zero(T))
    while origin.source_time < finish
        if decisions !== nothing
            _empic1d_ngp_nominal_budget(nominal, decisions, accepted)
        end
        count < control.max_trials ||
            throw(ArgumentError("one-sided NGP macro attempt budget exhausted"))
        count += 1
        h = _empic1d_ngp_macro_h(T, gap, control.h_min)
        attempted[] = h
        before_cost = _ec_costs(meter)
        before_localization = _empic1d_ngp_localization_cost(budget)
        result, failure = try
            candidate = _empic1d_ngp_attempt(
                g,
                origin.species,
                origin.owners,
                origin.fields,
                h,
                gap,
                origin.time,
                origin.source_time,
                origin.elapsed,
                mask,
                configuration,
                meter,
                budget;
                attempted,
                expected_charge = origin.charge,
            )
            candidate, nothing
        catch error
            rejection = _empic1d_ngp_retry(error, attempted[])
            rejection === nothing && rethrow()
            nothing, rejection
        end
        localization = _empic1d_ngp_localization_delta(
            _empic1d_ngp_localization_cost(budget),
            before_localization,
        )
        if failure !== nothing
            _ec_charge!(meter, :report_cells, 1)
            push!(
                rejected,
                (
                    attempt = count,
                    source = origin.source_time,
                    gap = gap,
                    horizon = h,
                    failure = failure,
                    costs = _ec_cost_sub(_ec_costs(meter), before_cost),
                    localization = localization,
                ),
            )
            gap = min(gap, failure.duration) / 2
            continue
        end
        result === nothing && error("one-sided NGP macro accepted an absent candidate")
        _empic1d_ngp_macro_record!(changed, result, origin.source_time)
        result.phase.source_time <= min(finish, origin.source_time + gap) ||
            throw(ArgumentError("one-sided NGP macro crossed its exact interval boundary"))
        _empic1d_ngp_reserve_trial!(meter, result)
        _ec_charge!(meter, :report_cells, 1)
        push!(
            accepted,
            (
                attempt = count,
                source = origin.source_time,
                gap = gap,
                horizon = h,
                result = result,
                costs = _ec_cost_sub(_ec_costs(meter), before_cost),
                localization = localization,
            ),
        )
        origin = result.phase
        smooth = result.smooth
        if smooth !== nothing
            hint = _empic1d_ngp_recommend(smooth, result.jump, h, control)
        end
        if origin.source_time < finish
            gap = _empic1d_ngp_nominal_gap!(
                nominal_state,
                nominal,
                decisions,
                accepted,
                mask,
                start,
                origin.source_time,
                finish,
                hint,
                meter,
            )
        end
    end
    origin.source_time == finish && count == length(accepted) + length(rejected) ||
        error("one-sided NGP macro boundary or attempt accounting differs")
    # The caller can publish the resulting phase without sharing its arrays
    # with the history retained for future replay.
    final = merge(deepcopy(origin), (next_h = hint,))
    pending_after = _empic1d_ngp_nominal_pending(T, pending, decisions)
    if nominal_state !== nothing
        _empic1d_ngp_nominal_validate(
            T,
            nominal_state,
            nominal,
            mask,
            finish,
            control.h_min;
            pending = pending_after,
        )
        final = merge(final, (calendar = nominal_state,))
    end
    final_cells = Base.checked_add(_ec_report_cells(final), schedule_cells)
    decision_cells = decisions === nothing ? 0 : length(decisions)
    _ec_charge!(meter, :report_cells, final_cells)
    accepted_totals = _empic1d_ngp_attempt_totals(accepted)
    rejected_totals = _empic1d_ngp_attempt_totals(rejected)
    trial_costs = _ec_cost_add(accepted_totals.costs, rejected_totals.costs)
    expected_costs = (;
        trial_costs...,
        report_cells = Base.checked_add(
            trial_costs.report_cells,
            Base.checked_add(final_cells, decision_cells),
        ),
    )
    localization = _empic1d_ngp_localization_cost(budget)
    expected_localization = map(+, accepted_totals.localization, rejected_totals.localization)
    _ec_costs(meter) == expected_costs && localization == expected_localization ||
        throw(ArgumentError("one-sided NGP macro resource receipts differ from metered work"))
    summary = (
        phase = final,
        work = _empic1d_ngp_macro_work(accepted),
        accepted = accepted,
        rejected = rejected,
        source_start = start,
        source_finish = finish,
        requested = duration,
        attempts = count,
        costs = expected_costs,
        accepted_totals,
        rejected_totals,
        localization,
    )
    return _empic1d_ngp_nominal_report(summary, decisions, pending_after, nominal)
end
