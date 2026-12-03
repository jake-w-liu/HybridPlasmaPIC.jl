const _COLLISIONAL_VARIABLE_FIELDS =
    (:source_interval_policy, :source_runs, :source_elapsed, :last_source_interval)
const _COLLISIONAL_VARIABLE_POLICY = :field_interval_post_field_midpoint_lie_v1

_collisional_variable_checkpoint(base, ::Nothing) = base
function _collisional_variable_checkpoint(base, history::_CollisionalHybridIntervals)
    return merge(
        base,
        (
            schema = 5,
            source_interval_policy = _COLLISIONAL_VARIABLE_POLICY,
            source_runs = copy(history.runs),
            source_elapsed = deepcopy(history.elapsed),
            last_source_interval = deepcopy(history.last),
        ),
    )
end

_collisional_load_intervals!(::Nothing, saved) = nothing
function _collisional_load_intervals!(history::_CollisionalHybridIntervals, saved)
    history.runs, history.elapsed, history.last =
        saved.source_runs, saved.source_elapsed, saved.last_source_interval
    return nothing
end

function _validate_collisional_interval_replay(saved, ::Type{T}) where {T}
    runs = saved.source_runs
    runs isa Vector{_CollisionalHybridRun{T}} &&
        saved.source_elapsed isa _CollisionalHybridQ &&
        denominator(saved.source_elapsed) > 0 ||
        throw(ArgumentError("variable collisional checkpoint interval layout differs"))
    admitted_runs = runs::Vector{_CollisionalHybridRun{T}}
    saved_steps = saved.source_count::Int
    if iszero(saved_steps)
        isempty(admitted_runs) &&
            iszero(saved.source_elapsed) &&
            saved.last_source_interval === nothing &&
            isequal(saved.source_time, zero(T)) &&
            isequal(saved.inner.last_dt, zero(T)) ||
            throw(ArgumentError("unadvanced variable collisional checkpoint has interval history"))
        return nothing
    end

    elapsed = zero(_CollisionalHybridQ)
    time = previous = zero(T)
    count = 0
    latest = nothing
    for (i, run) in enumerate(admitted_runs)
        h = run.dt
        0 < run.count <= saved_steps - count &&
            isfinite(h) &&
            h >= 2floatmin(T) &&
            !isequal(h, previous) ||
            throw(ArgumentError("variable collisional checkpoint interval run is invalid"))
        represented = _exact_rational(h)
        count += run.count
        if i == lastindex(admitted_runs)
            opening = _fixed_step_replayed_time(h, run.count - 1, time)
            closing = _fixed_step_replayed_time(h, 1, opening)
            incoming = run.count > 1 ? h : previous
            source = elapsed + (run.count - 1) * represented
            latest = _collisional_interval_record(T, opening, closing, count, incoming, h, source)
            time = closing
        else
            time = _fixed_step_replayed_time(h, run.count, time)
        end
        elapsed += run.count * represented
        previous = h
    end
    count == saved_steps &&
        isequal(time, saved.source_time) &&
        isequal(previous, saved.inner.last_dt) &&
        elapsed == saved.source_elapsed &&
        saved.last_source_interval isa _CollisionalHybridInterval{T} &&
        isequal(latest, saved.last_source_interval) || throw(
        ArgumentError(
            "variable collisional checkpoint source or midpoint clock differs from replay",
        ),
    )
    return nothing
end

function _validate_collisional_variable_checkpoint(
    saved,
    st::CollisionalHybridStepper{D,T},
) where {D,T}
    inner_schema, base_fields = if st.model.closure isa CGLElectrons
        4, _COLLISIONAL_CGL_CHECKPOINT_FIELDS
    elseif st.electron_ion !== nothing
        (st.electron_ion.policy == 1 ? 2 : 3), _COLLISIONAL_THERMAL_CHECKPOINT_FIELDS
    else
        1, _COLLISIONAL_CHECKPOINT_FIELDS
    end
    _electron_ion_record(saved, (base_fields..., _COLLISIONAL_VARIABLE_FIELDS...))
    saved.schema === 5 && saved.source_interval_policy === _COLLISIONAL_VARIABLE_POLICY || throw(
        ArgumentError("variable collisional hybrid requires its declared schema and source split"),
    )
    base = NamedTuple{base_fields}(map(key -> getproperty(saved, key), base_fields))
    _validate_collisional_checkpoint_base(merge(base, (schema = inner_schema,)), st)
    _validate_collisional_interval_replay(saved, T)
    history = st.intervals
    history isa _CollisionalHybridIntervals{T} ||
        throw(ArgumentError("variable collisional hybrid destination lacks interval storage"))
    _validate_checkpoint_configuration(
        (inner = saved.inner, fields = saved.fields, live_runs = history.runs),
        st.inner,
        (saved.source_runs,),
    )
    return nothing
end
