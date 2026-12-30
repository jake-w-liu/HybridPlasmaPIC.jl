# Detached temporal true-error/effectivity observation for one accepted
# full-time coupled CIC/TSC/PCS interval. The reference repeats the same projected
# Euler/Heun pair on dyadic substeps of the accepted interval, so it resolves
# only the temporal error of the same spatially discrete operator.

function _ece_exact_array(a::AbstractArray)
    out = similar(a, _EMPICCoupledQ)
    for i in eachindex(a, out)
        out[i] = _exact_rational(a[i])
    end
    return out
end
function _ece_difference(a::AbstractArray, b::AbstractArray)
    axes(a) == axes(b) || throw(DimensionMismatch("effectivity state layouts differ"))
    out = similar(a, _EMPICCoupledQ)
    for i in eachindex(a, b, out)
        out[i] = _exact_rational(a[i]) - _exact_rational(b[i])
    end
    return out
end
# Richardson combination (4*fine-coarse)/3 for a second-order global error.
function _ece_richardson_array(fine::AbstractArray, coarse::AbstractArray)
    axes(fine) == axes(coarse) || throw(DimensionMismatch("effectivity state layouts differ"))
    out = similar(fine, _EMPICCoupledQ)
    for i in eachindex(fine, coarse, out)
        out[i] = (4 * fine[i] - coarse[i]) / 3
    end
    return out
end
function _ece_richardson(fine, coarse)
    rows(a, b) = Union{Nothing,Tuple}[
        x === nothing ? nothing : map(_ece_richardson_array, x, y) for (x, y) in zip(a, b)
    ]
    return (
        lifted = rows(fine.lifted, coarse.lifted),
        v = rows(fine.v, coarse.v),
        E = map(_ece_richardson_array, fine.E, coarse.E),
        B = map(_ece_richardson_array, fine.B, coarse.B),
    )
end

# Exact state of a branch of an accepted interval.
function _ece_branch_state(es, record, lifts, mobile)
    count = length(mobile)
    length(record.species) == length(lifts) == count ||
        throw(DimensionMismatch("effectivity branch population rows differ"))
    lifted = Union{Nothing,Tuple}[]
    velocity = Union{Nothing,Tuple}[]
    for s = 1:count
        if !mobile[s]
            push!(lifted, nothing)
            push!(velocity, nothing)
            continue
        end
        row = lifts[s]
        row === nothing && throw(ArgumentError("coupled mobile species lacks a lift row"))
        push!(lifted, _ec_lifted(record.species[s].x, row.winding, es.g.L))
        push!(velocity, map(_ece_exact_array, record.species[s].v))
    end
    return (
        lifted = lifted,
        v = velocity,
        E = map(_ece_exact_array, _empic_event_field_E(es, record.fields)),
        B = map(_ece_exact_array, _empic_event_field_B(es, record.fields)),
    )
end

# Component-maximum metric of the estimator, applied to branch-minus-reference.
# Position uses the unique lifted torus displacement; velocity and field scales
# are atol+rtol*max(abs(start),abs(branch),abs(reference)).
function _ece_metric(branch, reference, start, control, g, mobile)
    Q = _exact_rational
    position = zero(_EMPICCoupledQ)
    velocity = zero(_EMPICCoupledQ)
    periods = map(Q, g.L)
    for s in eachindex(mobile)
        mobile[s] || continue
        a, b = branch.lifted[s], reference.lifted[s]
        u, w = branch.v[s], reference.v[s]
        (a === nothing || b === nothing || u === nothing || w === nothing) &&
            throw(ArgumentError("effectivity mobile species lacks a state row"))
        scales = _ec_position_scales(control, s, periods)
        for d in eachindex(a)
            period = periods[d]
            scale = scales[d]
            for p in eachindex(a[d], b[d])
                delta = a[d][p] - b[d][p]
                abs(delta) < period / 2 || throw(
                    ArgumentError(
                        "effectivity branch/reference separation is ambiguous on the torus (species=$s, particle=$p)",
                    ),
                )
                position = max(position, abs(delta) / scale)
            end
        end
        for c = 1:3
            velocity = max(
                velocity,
                _ec_component_norm(
                    _ece_difference(u[c], w[c]),
                    start.v[s][c],
                    u[c],
                    w[c],
                    _ec_species_tolerance(control.atol.v, s),
                    _ec_species_tolerance(control.rtol.v, s),
                ),
            )
        end
    end
    electric = _ec_field_norm(
        map(_ece_difference, branch.E, reference.E),
        start.E,
        branch.E,
        reference.E,
        control,
        :E,
    )
    magnetic = _ec_field_norm(
        map(_ece_difference, branch.B, reference.B),
        start.B,
        branch.B,
        reference.B,
        control,
        :B,
    )
    return (
        x = position,
        v = velocity,
        E = electric,
        B = magnetic,
        max = max(position, velocity, electric, magnetic),
    )
end

_ece_ratio(numerator, denominator) = iszero(denominator) ? nothing : numerator / denominator

# One substep reference: 2^level repeated accepted-operator pairs of h/2^level.
function _ece_reference(
    es,
    probe,
    populations,
    origin_fields,
    mobile,
    target,
    record,
    level::Int,
    control,
    meter,
    radiation,
)
    T = eltype(es.rho_n)
    D = length(es.g.n)
    h = record.dt::T
    N = 1 << level
    hs = ldexp(h, -level)
    hs > zero(T) && isfinite(hs) && _exact_rational(hs) * N == _exact_rational(h) ||
        throw(ArgumentError("effectivity reference substep h/$N is not exactly representable"))
    _require_resolved_dt("effectivity reference substep", hs)
    Hs = _exact_rational(hs)
    displacement = Union{Nothing,Tuple}[]
    for s in eachindex(mobile)
        count = nparticles(populations[s])
        push!(displacement, mobile[s] ? ntuple(_ -> fill(zero(_EMPICCoupledQ), count), D) : nothing)
    end
    current = populations
    fields = origin_fields
    for j = 1:N
        offset = (j - 1) * Hs
        high, packet = try
            _ec_pair!(
                probe,
                current,
                fields,
                mobile,
                target,
                hs,
                Hs,
                zero(T),
                hs,
                record.source_before + offset,
                record.elapsed_before + offset,
                control,
                meter;
                radiation,
            )
        catch failure
            failure isa _EMPICCoupledReject || rethrow()
            throw(
                ArgumentError(
                    "effectivity reference substep $j/$N was rejected by the historical admission: $(failure.reason) at $(failure.stage)",
                ),
            )
        end
        for s in eachindex(mobile)
            mobile[s] || continue
            row = packet.lifts.high[s]
            row === nothing && throw(ArgumentError("coupled mobile species lacks a lift row"))
            lifted = _ec_lifted(high[s].x, row.winding, es.g.L)
            for d = 1:D, p in eachindex(lifted[d])
                displacement[s][d][p] += lifted[d][p] - _exact_rational(current[s].x[d][p])
            end
        end
        current = high
        fields = packet.high.fields
    end
    places = Union{Nothing,Tuple}[]
    velocity = Union{Nothing,Tuple}[]
    for s in eachindex(mobile)
        if !mobile[s]
            push!(places, nothing)
            push!(velocity, nothing)
            continue
        end
        start = populations[s].x
        row = displacement[s]
        positions = ntuple(D) do d
            position = similar(row[d])
            for p in eachindex(start[d], row[d], position)
                position[p] = _exact_rational(start[d][p]) + row[d][p]
            end
            position
        end
        push!(places, positions)
        push!(velocity, map(_ece_exact_array, current[s].v))
    end
    return (
        state = (
            lifted = places,
            v = velocity,
            E = map(_ece_exact_array, _empic_event_field_E(es, fields)),
            B = map(_ece_exact_array, _empic_event_field_B(es, fields)),
        ),
        substeps = N,
        step = hs,
    )
end

"""
    empic_error_effectivity(es::Union{EMPIC,EMPIC1D}, species;
                            interval=nothing, refinements=3)

Observe the temporal true error and estimator effectivity of one accepted
interval of the last full-time coupled CIC/TSC/PCS operation (`error_control`
collections only). `interval` indexes `last_error_control_report.intervals`
(default: the last accepted interval); `refinements = m` in `2:16`.

From the interval's saved accepted origin, level `l = 1..m` repeats the same
projected Euler/Heun pair with `2^l` substeps of `h/2^l` under the historical
admission control and composes the exact lifted displacements. Level 0 is the
accepted high branch itself. Each level reports the component-maximum metric of
the low and high branches against that reference and the change from the
previous level. The Richardson reference `(4*ref_m-ref_(m-1))/3` assumes
second-order global substep convergence; `contraction[l-1]` is the ratio of
successive changes for `l = 2..m` (`nothing` on a zero change), near 4 when
that assumption holds. Effectivity is the accepted estimated
`max(norms.x, norms.v, norms.E, norms.B)` divided by each branch's
extrapolated-reference error (`nothing` on zero error). All metrics are exact
`Rational{BigInt}` values.

The reference resolves only the temporal error of the same spatially discrete
operator (grid, shape, Fourier symbol and rounding), not the PDE error, and is
not an error guarantee. An endpoint Coulomb update applied after the field
interval is not part of the reference. The call first runs the complete
diagnostic admission and replay; all reference trials are metered against the
historical work caps, and a rejected reference substep or exhausted cap throws
`ArgumentError`. Nothing is published: state, report and checkpoint are
unchanged. The result also returns the finest and extrapolated reference states
and `costs = (ready, reference, total)`.

Pass `interval = :` to observe every interval in chronological order. This returns
`(observations, costs)`. All observations share one admission replay and a
single work budget. The costs cover the entire call.
"""
function empic_error_effectivity(
    es::Union{EMPIC,EMPIC1D},
    species::AbstractVector;
    interval::Union{Nothing,Integer,Colon} = nothing,
    refinements::Integer = 3,
)
    work = _empic_collection(es)
    schedule = work.schedule
    schedule isa _EMPICCoupledSchedule ||
        throw(ArgumentError("effectivity requires a full-time error_control collection"))
    !(refinements isa Bool) && 2 <= refinements <= 16 ||
        throw(ArgumentError("effectivity refinements must be an integer in 2:16"))
    interval isa Bool && throw(ArgumentError("effectivity interval must be an integer index"))
    m = Int(refinements)
    _ec_acquire(schedule)
    try
        species = _ec_members(es, species)
        meter = _ec_meter(schedule.phase.admission_control)
        _ec_ready(es, species, meter)
        ready_costs = _ec_costs(meter)
        report = schedule.phase.report
        report === nothing &&
            throw(ArgumentError("effectivity observation requires an accepted coupled interval"))
        intervals = report.intervals
        observe(k) = _ece_observe(es, work, report, k, m, meter)
        result = if interval isa Colon
            (observations = map(observe, eachindex(intervals)),)
        else
            k = interval === nothing ? lastindex(intervals) : interval
            checkindex(Bool, eachindex(intervals), k) || throw(
                ArgumentError("effectivity interval $k is outside 1:$(length(intervals))"),
            )
            observe(k)
        end
        total = _ec_costs(meter)
        costs = (ready = ready_costs, reference = _ec_cost_sub(total, ready_costs), total = total)
        return merge(result, (; costs))
    finally
        _ec_release(schedule)
    end
end

function _ece_observe(es, work, report, k, m, meter)
    schedule = work.schedule
    record = report.intervals[k]
    T = eltype(es.rho_n)
    h = record.dt::T
    mobile = work.mobile
    control = report.control
    radiation = schedule.radiation
    populations = _ec_snapshot_check(es, record.origin)
    origin_fields = record.origin.fields
    target =
        _empic_collection_charge_target(es, work, _pic_collection_charges(es.g, es.n0, populations))
    start = (
        v = Union{Nothing,Tuple}[
            mobile[s] ? record.origin.species[s].v : nothing for s in eachindex(mobile)
        ],
        E = _empic_event_field_E(es, origin_fields),
        B = _empic_event_field_B(es, origin_fields),
    )
    low = _ece_branch_state(es, record.low, record.lifts.low, mobile)
    high = _ece_branch_state(es, record.high, record.lifts.high, mobile)
    probe = _ec_new_stage(es)
    metric(a, b) = _ece_metric(a, b, start, control, es.g, mobile)
    levels = NamedTuple[]
    coarse = high
    fine = high
    for l = 1:m
        reference = _ece_reference(
            es,
            probe,
            populations,
            origin_fields,
            mobile,
            target,
            record,
            l,
            control,
            meter,
            radiation,
        )
        coarse, fine = fine, reference.state
        push!(
            levels,
            (
                substeps = reference.substeps,
                step = reference.step,
                low = metric(low, fine),
                high = metric(high, fine),
                change = metric(coarse, fine),
            ),
        )
    end
    extrapolated = _ece_richardson(fine, coarse)
    errors = (low = metric(low, extrapolated), high = metric(high, extrapolated))
    norms = record.norms
    estimated = max(norms.x, norms.v, norms.E, norms.B)
    contraction = Union{Nothing,_EMPICCoupledQ}[
        _ece_ratio(levels[l-1].change.max, levels[l].change.max) for l = 2:m
    ]
    return (
        interval = Int(k),
        dt = h,
        refinements = m,
        estimated = estimated,
        estimated_roles = (x = norms.x, v = norms.v, E = norms.E, B = norms.B),
        levels = levels,
        extrapolated = errors,
        effectivity = (
            low = _ece_ratio(estimated, errors.low.max),
            high = _ece_ratio(estimated, errors.high.max),
        ),
        contraction = contraction,
        references = (finest = fine, extrapolated = extrapolated),
    )
end
