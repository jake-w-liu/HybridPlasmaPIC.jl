# Bounds for the decisions of electron-impact ionization. The exact rules compare stored numbers
# without rounding, which takes long integers for every electron. The bounds settle nearly all
# electrons in ordinary arithmetic. The exact rules decide the others with the same random
# numbers, so the bounds never change a result.

# A table of cross sections: its knots, and the slope that follows each of them. The factor turns
# a squared speed into the energy of the table.
struct _IonizationTableBounds
    energy_factor::_Enclosure
    knots::Vector{_Enclosure}
    areas::Vector{_Enclosure}
    slopes::Vector{_Enclosure}
    held::Bool
    largest::_Enclosure
end

_ionization_law_bounds(::Nothing) = nothing
function _ionization_law_bounds(table::NamedTuple)
    knots, areas = collect(table.energy), collect(table.cross_section)
    slopes = map(eachindex(knots)[1:end-1]) do k
        return _enclose((areas[k+1] - areas[k]) / (knots[k+1] - knots[k]))
    end
    return _IonizationTableBounds(
        _enclose(table.energy_factor),
        map(_enclose, knots),
        map(_enclose, areas),
        slopes,
        table.above_table === :hold,
        _enclose(maximum(areas)),
    )
end

const _NO_HAZARD = _Enclosure(0.0, 0.0)

_largest_area(::Nothing) = _Enclosure(1.0, 1.0)
_largest_area(table::_IonizationTableBounds) = table.largest

function _bounded_area(table::_IonizationTableBounds, energy::_Enclosure)
    knots, areas = table.knots, table.areas
    energy.upper < first(knots).lower && return _NO_HAZARD
    energy.lower > last(knots).upper && return table.held ? last(areas) : _NO_HAZARD
    lower, upper = 0, length(knots) + 1
    while upper - lower > 1
        middle = (lower + upper) >> 1
        if knots[middle].upper <= energy.lower
            lower = middle
        else
            upper = middle
        end
    end
    # An energy that may lie on either side of a knot stays open.
    1 <= lower < length(knots) && energy.upper < knots[lower+1].lower ||
        return _Enclosure(0.0, table.largest.upper)
    _surely_zero(areas[lower]) && _surely_zero(areas[lower+1]) && return _NO_HAZARD
    area = areas[lower] + table.slopes[lower] * (energy - knots[lower])
    return _Enclosure(max(0.0, area.lower), area.upper)
end

@inline _bounded_coefficient(::Nothing, rate, speed_squared) = rate
@inline function _bounded_coefficient(table::_IonizationTableBounds, rate, speed_squared)
    area = _bounded_area(table, table.energy_factor * speed_squared)
    return _surely_zero(area) ? area : rate * area
end

# The velocities and rates of the targets, and work space for the hazard of each. A limit (a, b)
# bounds the sum of the hazards of a group of targets by a*|v| + b for an electron of velocity v.
struct _IonizationTargetBounds{C}
    threshold_speed_squared::_Enclosure
    law::C
    velocities::Vector{NTuple{3,_Enclosure}}
    rates::Vector{_Enclosure}
    hazards::Vector{_Enclosure}
    limits::Dict{Int,NTuple{2,_Enclosure}}
end

function _ionization_target_bounds(squared_threshold::Rational{BigInt}, law, velocities, rates)
    # Without subnormal numbers the bounds could fail. No comparison with NaN holds, so the exact
    # rules then decide everything.
    threshold = _boris_accuracy_mode() ? _enclose(squared_threshold) : _Enclosure(NaN, NaN)
    rows = NTuple{3,_Enclosure}[map(_enclose, velocity) for velocity in velocities]
    return _IonizationTargetBounds(
        threshold,
        _ionization_law_bounds(law),
        rows,
        _Enclosure[_enclose(rate) for rate in rates],
        fill(_NO_HAZARD, length(rows)),
        Dict{Int,NTuple{2,_Enclosure}}(),
    )
end

# The exact rules round the root of the squared speed to T.
@inline _ionization_unit(::Type{T}) where {T} = max(Float64(eps(T)), eps(Float64))
@inline _ionization_rounding(::Type{T}) where {T} =
    _Enclosure(1 - _ionization_unit(T), 1 + _ionization_unit(T))

@inline _bounded_speed_squared(velocity) = +(map(_enclosed_square, velocity)...)

@inline function _bounded_hazard(
    ::Type{T},
    bounds::_IonizationTargetBounds,
    velocity::NTuple{3,_Enclosure},
    target::NTuple{3,_Enclosure},
    rate::_Enclosure,
) where {T}
    _surely_zero(rate) && return _NO_HAZARD
    threshold = bounds.threshold_speed_squared
    speed_squared = _bounded_speed_squared(map(-, velocity, target))
    speed_squared.upper <= threshold.lower && return _NO_HAZARD
    coefficient = _bounded_coefficient(bounds.law, rate, speed_squared)
    _surely_zero(coefficient) && return _NO_HAZARD
    hazard = coefficient * (_enclosed_root(speed_squared) * _ionization_rounding(T))
    return speed_squared.lower > threshold.upper ? hazard : _Enclosure(0.0, hazard.upper)
end

function _add_ionization_limit!(
    ::Type{T},
    bounds::_IonizationTargetBounds,
    group::Int,
    target::Int,
    duration::_Enclosure = _Enclosure(1.0, 1.0),
) where {T}
    rate = bounds.rates[target] * _largest_area(bounds.law) * duration * _ionization_rounding(T)
    speed = _enclosed_root(_bounded_speed_squared(bounds.velocities[target]))
    a, b = get(bounds.limits, group, (_NO_HAZARD, _NO_HAZARD))
    bounds.limits[group] = (a + rate, b + rate * speed)
    return nothing
end

@inline function _ionization_limit(bounds::_IonizationTargetBounds, velocity, group::Int)
    a, b = bounds.limits[group]
    return a * _enclosed_root(_bounded_speed_squared(velocity)) + b
end

# What the bounds know about an electron: whether the decision is certain, whether the electron
# reacts, and the random number that they took from the stream, if any.
struct _IonizationChoice{T}
    certain::Bool
    reacts::Bool
    drawn::Bool
    draw::T
end
@inline _ionization_unhurt(::Type{T}) where {T} = _IonizationChoice{T}(true, false, false, zero(T))
@inline _ionization_open(::Type{T}) where {T} = _IonizationChoice{T}(false, false, false, zero(T))
@inline _ionization_draw(choice::_IonizationChoice{T}, rng) where {T} =
    choice.drawn ? choice.draw : rand(rng, T)

# The exact rules take a random number only if the probability is not zero. They round the depth
# and evaluate 1 - exp(-depth) in T, and each step has an error of at most one unit of T. The
# margin of eight units covers these errors and those of the bounds.
@inline _surely_draws(::Type{T}, depth::_Enclosure) where {T} =
    depth.lower > 4 * Float64(floatmin(T))
@inline _least_probability(::Type{T}, depth::_Enclosure) where {T} =
    -expm1(-depth.lower) * (1 - 8 * _ionization_unit(T))
@inline _largest_probability(::Type{T}, depth::_Enclosure) where {T} =
    -expm1(-depth.upper) * (1 + 8 * _ionization_unit(T))

@inline function _compare_ionization_draw(draw::T, depth::_Enclosure) where {T}
    number = _enclose(draw)
    reacts = number.upper < _least_probability(T, depth)
    certain = reacts || number.lower >= _largest_probability(T, depth)
    return _IonizationChoice{T}(certain, reacts, true, draw)
end

@inline function _ionization_choice(::Type{T}, hazard::_Enclosure, dt, rng) where {T}
    _surely_zero(hazard) && return _ionization_unhurt(T)
    depth = hazard * _enclose(dt)
    _surely_draws(T, depth) || return _ionization_open(T)
    return _compare_ionization_draw(rand(rng, T), depth)
end

# The choice for one electron among the targets `rows` of a group.
function _ionization_choice!(
    ::Type{T},
    bounds::_IonizationTargetBounds,
    rows,
    group::Int,
    velocity,
    dt,
    rng,
) where {T}
    v, h = map(_enclose, velocity), _enclose(dt)
    drawn, draw, total = false, zero(T), _NO_HAZARD
    for j in rows
        hazard = _bounded_hazard(T, bounds, v, bounds.velocities[j], bounds.rates[j])
        bounds.hazards[j] = hazard
        _surely_zero(hazard) && continue
        total += hazard
        if !drawn && _surely_draws(T, hazard * h)
            drawn, draw = true, rand(rng, T)
            # The limit of the group settles most electrons without a sum over its targets.
            limit = _ionization_limit(bounds, v, group) * h
            _enclose(draw).lower >= _largest_probability(T, limit) &&
                return _IonizationChoice{T}(true, false, true, draw)
        end
    end
    _surely_zero(total) && return _ionization_unhurt(T)
    drawn || return _ionization_open(T)
    return _compare_ionization_draw(draw, total * h)
end

# The target of an electron that surely reacts, or 0 where the bounds leave it open, and the second
# random number, if it was taken. The exact rule takes it only for several possible targets.
function _ionization_certain_target(::Type{T}, hazards, rows, rng) where {T}
    sure = possible = target = 0
    total = _NO_HAZARD
    for j in rows
        _surely_zero(hazards[j]) && continue
        possible, target = possible + 1, j
        sure += hazards[j].lower > 0
        total += hazards[j]
    end
    possible == 1 && return target, nothing
    sure > 1 || return 0, nothing
    draw = rand(rng, T)
    return _bounded_partition(hazards, rows, _enclose(draw) * total), draw
end

# The first row where the sum of the values exceeds `place`, or 0 where the bounds leave it open.
function _bounded_partition(values, rows, place::_Enclosure)
    reached = _NO_HAZARD
    for j in rows
        _surely_zero(values[j]) && continue
        reached += values[j]
        place.upper < reached.lower && return j
        place.lower >= reached.upper || return 0
    end
    return 0
end

# The number of the cell from zero on that holds x, or -1 where the bounds leave it open.
@inline function _certain_cell(x, inverse_width::_Enclosure, cells::Int)
    place = _enclose(x) * inverse_width
    cell = floor(place.lower)
    certain = place.lower >= 0 && place.upper < cells && floor(place.upper) == cell
    return certain ? unsafe_trunc(Int, cell) : -1
end
