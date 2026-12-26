# The particles of the coupled Euler–Heun pair: the fields at both stages, the push, the largest
# difference of the two results and the work. Certified numbers settle nearly every rounding and
# comparison and exact fractions the others, so that each result is that of exact arithmetic.

@inline _ec_row(columns, p) = map(column -> column[p], columns)

# The fields that `_ec_force!` kept at the particles of a mobile species.
function _ec_samples(forces, s)
    row = forces[s]
    row === nothing && throw(ArgumentError("coupled mobile species lacks its force row"))
    return row.E, row.B
end

function _ec_increments(stage, ps, factor, E, B, H)
    return NamedTuple[
        _em_lorentz_scaled_parts(
            ntuple(c -> ps.v[c][p], 3),
            ntuple(c -> E[c][p], 3),
            ntuple(c -> B[c][p], 3),
            factor,
            H,
            stage.c,
            Val(stage.relativistic),
        ) for p in eachindex(ps.weight)
    ]
end

# The velocities and fields of the stages that a branch combines: the origin alone for Euler's
# method, and also Euler's result for Heun's method.
_ec_stages(origin, ::Nothing, forces0, ::Nothing, s) = ((origin[s].v, _ec_samples(forces0, s)...),)
_ec_stages(origin, euler, forces0, forces1, s) =
    ((origin[s].v, _ec_samples(forces0, s)...), (euler[s].v, _ec_samples(forces1, s)...))

# Push all mobile species. A row holds the number of periods that each particle has left along
# each axis.
function _ec_compact_branch!(
    destination,
    origin,
    euler,
    forces0,
    forces1,
    stage::Union{EMPIC,EMPIC1D},
    mobile,
    h,
    which,
    ::Nothing,
)
    H = _exact_rational(h)
    rows = Union{Nothing,NamedTuple}[]
    for (s, (before, after)) in enumerate(zip(origin, destination))
        if !mobile[s]
            push!(rows, nothing)
            continue
        end
        winding = map(x -> Vector{Int}(undef, length(x)), before.x)
        stages = _ec_stages(origin, euler, forces0, forces1, s)
        factor = _validated_boris_factor(before)
        lorentz = _EMLorentzSpecies(factor, H, stage.c, Val(stage.relativistic))
        _ec_push!(after, winding, before.x, stages, lorentz, h, stage.g.L, which, s)
        push!(rows, (winding = winding,))
    end
    return rows
end
function _ec_push!(
    after,
    winding,
    origin,
    stages,
    lorentz::_EMLorentzSpecies{T,rel},
    h::T,
    L::NTuple{D,T},
    which,
    s,
) where {T,rel,D}
    for p in eachindex(after.weight)
        rows = map(stage -> map(columns -> _ec_row(columns, p), stage), stages)
        velocity = _em_lorentz_velocity(lorentz, rows)
        all(isfinite, velocity) || _ec_reject(:nonfinite_velocity, which, s, p)
        rel &&
            !_supported_relativistic_output(velocity, lorentz.c) &&
            _ec_reject(:unsupported_velocity, which, s, p)
        for c = 1:3
            after.v[c][p] = velocity[c]
        end
        for d = 1:D
            speeds = map(row -> row[1][d], rows)
            after.x[d][p], winding[d][p] = _ec_place(origin[d][p], speeds, h, L[d], which, s, p)
        end
    end
    return nothing
end

# The place x + h*u for the mean u of the speeds, wrapped into [0, L) and rounded once, and the
# number of periods that it has left. Both the exact and the rounded place must lie less than a
# quarter of the period from x.
@inline function _ec_place(x::T, speeds, h::T, L::T, which, s, p) where {T<:Union{Float32,Float64}}
    period = Float64(L)
    # Divide in bounded arithmetic so that half the smallest positive step cannot vanish.
    scale = length(speeds) == 1 ? _bounded(h) : _bounded(h) * _bounded(0.5)
    travel = scale * +(map(_bounded, speeds)...)
    place = _bounded(x) + travel
    turns = floor(place.value[1] / period)
    inside = iszero(turns) ? place : place - _bounded(turns) * _bounded(period)
    head, room = inside.value[1], inside.error + 0x1p-50 * period
    wrapped, certain = _bounded_round(T, inside)
    # For normal L, half an ulp anywhere in the box is at most 2^-24 L
    # even for Float32. A subnormal period can span only a few ulps.
    L >= floatmin(T) &&
        certain &&
        room < head &&
        head + room < period &&
        wrapped < L &&
        abs(turns) <= 1 &&
        _bounded_at_most(travel, (0.25 - 0x1p-20) * period) &&
        return wrapped, Int(turns)
    wrapped, winding, ratio = _ec_exact_place(x, speeds, h, L)
    ratio < 1 || _ec_reject(:travel, which, s, p, ratio)
    return wrapped, Int(winding)
end
@noinline function _ec_exact_place(x, speeds, h, L)
    Q = _exact_rational
    start = Q(x)
    target = start + Q(h) * sum(Q, speeds) / length(speeds)
    represented = _periodic_represented_lift(target, L)
    travel = max(abs(target - start), abs(represented.lifted - start))
    return represented.wrapped, represented.winding, 4 * travel / Q(L)
end

# The largest exact distance between two sets of places in a periodic box. An error-free sum
# orders pairs in the same period. The rounded distance of another pair is off by less than
# 2^-50 periods, so few of them need fractions.
function _ec_largest_shift(a, a_turns, b, b_turns, L::Union{Float32,Float64})
    Q, period = _exact_rational, Float64(L)
    room, reached = 0x1p-50 * period, 0.0
    head, rest, crossing = 0.0, 0.0, zero(_EMPICCoupledQ)
    for p in eachindex(a, b, a_turns, b_turns)
        turns = b_turns[p] - a_turns[p]
        x, y = Float64(a[p]), Float64(b[p])
        if iszero(turns)
            low, high = minmax(x, y)
            distance, error = _eft_two_sum(high, -low)
            if distance > head || (distance == head && error > rest)
                head, rest = distance, error
            end
        else
            rounded = abs((y - x) + turns * period)
            rounded + room < max(head, reached) && continue
            reached = max(reached, rounded - room)
            crossing = max(crossing, abs(Q(y) - Q(x) + turns * Q(period)))
        end
    end
    return max(crossing, Q(head) + Q(rest))
end

# The largest exact |high - low| / (atol + rtol*max(|start|, |low|, |high|)). A rounded ratio has
# a relative error below 2^-49, which rules out all but a few elements.
function _ec_stored_norm(
    start::AbstractArray{T},
    low::AbstractArray{T},
    high::AbstractArray{T},
    absolute::T,
    relative::T,
) where {T<:Union{Float32,Float64}}
    Q = _exact_rational
    atol, rtol = Float64(absolute), Float64(relative)
    exact_atol, exact_rtol = Q(absolute), Q(relative)
    largest, reached = zero(_EMPICCoupledQ), 0.0
    for i in eachindex(start, low, high)
        s, a, b = Float64(start[i]), Float64(low[i]), Float64(high[i])
        a == b && continue
        size = max(abs(s), abs(a), abs(b))
        ratio = abs(b - a) / (atol + rtol * size)
        # An underflowed numerator or an overflowed scale cannot certify an ordering.
        if atol >= 0x1p-900 && abs(b - a) >= 0x1p-900 && 0x1p-900 <= ratio <= 0x1p900
            ratio < reached && continue
            reached = max(reached, ratio * (1 - 0x1p-48))
        end
        largest = max(largest, abs(Q(b) - Q(a)) / (exact_atol + exact_rtol * Q(size)))
    end
    return largest
end
function _ec_stored_field_norm(start, low, high, control, role)
    atol, rtol = getproperty(control.atol, role), getproperty(control.rtol, role)
    return maximum(map((s, a, b) -> _ec_stored_norm(s, a, b, atol, rtol), start, low, high))
end

function _ec_particle_norm(origin, low, high, lifts, mobile, g, control)
    position, velocity = zero(_EMPICCoupledQ), zero(_EMPICCoupledQ)
    periods = map(_exact_rational, g.L)
    for (s, (before, left, right)) in enumerate(zip(origin, low, high))
        mobile[s] || continue
        low_lift, high_lift = lifts.low[s], lifts.high[s]
        (low_lift === nothing || high_lift === nothing) &&
            throw(ArgumentError("coupled mobile species lacks a lift row"))
        scales = _ec_position_scales(control, s, periods)
        for d in eachindex(scales)
            turns = low_lift.winding[d], high_lift.winding[d]
            shift = _ec_largest_shift(left.x[d], turns[1], right.x[d], turns[2], g.L[d])
            # Each admitted endpoint is strictly within a quarter period of the origin.
            shift < periods[d] / 2 || throw(ArgumentError("ambiguous coupled displacement"))
            position = max(position, shift / scales[d])
        end
        atol = _ec_species_tolerance(control.atol.v, s)
        rtol = _ec_species_tolerance(control.rtol.v, s)
        for (start, a, b) in zip(before.v, left.v, right.v)
            velocity = max(velocity, _ec_stored_norm(start, a, b, atol, rtol))
        end
    end
    return position, velocity
end

# The exact sum of q w v.E over all mobile markers at one stage.
function _ec_stage_power(species, forces, mobile)
    result = zero(_EMPICCoupledQ)
    for (s, ps) in enumerate(species)
        mobile[s] || continue
        E, _ = _ec_samples(forces, s)
        result += _exact_rational(ps.q) * _ec_marker_power(ps.weight, ps.v, E)
    end
    return result
end
function _ec_marker_power(weight, v, E)
    total = _ExactTripleSum()
    for (velocity, field) in zip(v, E), p in eachindex(weight, velocity, field)
        _add_product!(total, weight[p], velocity[p], field[p])
    end
    return _exact_rational(total)
end

# The unwrapped positions, including the exact period of each crossing.
function _ec_lifted(x, winding, L)
    return map(x, winding, L) do places, turns, period
        width = _exact_rational(period)
        map((place, k) -> _exact_rational(place) + k * width, places, turns)
    end
end

# Keep the detailed receipt for a one-sided chart, radiation, or a starting point outside
# the primary period. A compact winding fits in Int because travel is below a quarter period.
function _ec_can_compact(species, L)
    for ps in species, (x, width) in zip(ps.x, L)
        all(u -> 0 <= u < width, x) || return false
    end
    return true
end
function _ec_stage_record(stage, species, forces, raw, derivatives, ngp, compact)
    sample = (; forces, raw, derivatives)
    compact && return sample
    return merge(sample, (stencil = _ec_trial_stencils(stage, species, ngp),))
end

# Charge exactly the cells of the diagnostic and checkpoint representation, including the
# arrays that can be reconstructed from the stage samples and branch endpoints. Each stage
# has one stencil list, one stencil per marker and one increment per mobile marker. Each
# branch adds four coordinate arrays (ideal, lifted, defect and wrapped), cuts and stencils.
function _ec_deferred_cells(interval)
    haskey(interval, :stage0) && interval.stage0 isa NamedTuple ||
        throw(ArgumentError("coupled stage receipt layout differs"))
    haskey(interval.stage0, :stencil) && return 0
    haskey(interval, :origin) &&
        interval.origin isa NamedTuple &&
        haskey(interval.origin, :species) &&
        interval.origin.species isa Vector &&
        haskey(interval.stage0, :forces) &&
        interval.stage0.forces isa Vector &&
        length(interval.origin.species) == length(interval.stage0.forces) ||
        throw(ArgumentError("coupled stage population layout differs"))
    count = length(interval.origin.species)
    for (ps, force) in zip(interval.origin.species, interval.stage0.forces)
        ps isa NamedTuple &&
            haskey(ps, :x) &&
            ps.x isa Tuple &&
            haskey(ps, :weight) &&
            ps.weight isa Vector || throw(ArgumentError("coupled stage particle layout differs"))
        width = force === nothing ? 1 : 4 + 4 * length(ps.x)
        count = Base.checked_add(count, Base.checked_mul(width, length(ps.weight)))
    end
    return Base.checked_mul(2, count)
end
_ec_interval_cells(interval) =
    Base.checked_add(_ec_report_cells(interval), _ec_deferred_cells(interval))
function _ec_published_cells(report)
    count = _ec_report_cells(report)
    for interval in report.intervals
        count = Base.checked_add(count, _ec_deferred_cells(interval))
    end
    return count
end

# Reconstruct the original public schema without another gather, deposit or transform. The
# exact particle formula must reproduce the fast velocities, positions and winding numbers.
function _ec_expand_stage(es, record, species, H)
    forces = Union{Nothing,NamedTuple}[]
    for (ps, sample) in zip(species, record.forces)
        if sample === nothing
            push!(forces, nothing)
        else
            factor = _validated_boris_factor(ps)
            increments = _ec_increments(es, ps, factor, sample.E, sample.B, H)
            push!(forces, merge(sample, (; increments)))
        end
    end
    return _ec_stage_record(es, species, forces, record.raw, record.derivatives, nothing, false)
end

function _ec_expand_interval(es, row)
    haskey(row.stage0, :stencil) && return row
    D, T = length(es.g.n), eltype(es.rho_n)
    start = _ec_snapshot_populations(row.origin, Val(D), T)
    # A snapshot wraps the published arrays. Rebuild into private destinations so
    # that a discrepancy cannot change either endpoint before we compare it.
    low, high = map((row.low, row.high)) do state
        _ec_copy_species(_ec_snapshot_populations(state, Val(D), T), Val(D), T)
    end
    mobile, h = es.collection.mobile, row.dt
    H = _exact_rational(h)
    stage0 = _ec_expand_stage(es, row.stage0, start, H)
    stage1 = _ec_expand_stage(es, row.stage1, low, H)
    a, b = stage0.forces, stage1.forces
    left = _ec_particle_branch!(low, start, nothing, a, nothing, es, mobile, h, :low)
    right = _ec_particle_branch!(high, start, low, a, b, es, mobile, h, :high)
    for (details, compact) in ((left, row.lifts.low), (right, row.lifts.high))
        for (full, short) in zip(details, compact)
            full === nothing && short === nothing && continue
            full.winding == short.winding || throw(ArgumentError("coupled winding differs"))
        end
    end
    _ec_species_records_equal(row.low.species, low) &&
        _ec_species_records_equal(row.high.species, high) ||
        throw(ArgumentError("coupled exact particle reconstruction differs"))
    return merge(row, (; stage0, stage1, lifts = (low = left, high = right)))
end
function _ec_expand_report(es, report)
    report === nothing && return nothing
    intervals = NamedTuple[_ec_expand_interval(es, row) for row in report.intervals]
    result = merge(report, (; intervals))
    _ec_report_cells(result) == report.costs.report_cells ||
        throw(ArgumentError("coupled expanded report-cell reservation differs"))
    return result
end
