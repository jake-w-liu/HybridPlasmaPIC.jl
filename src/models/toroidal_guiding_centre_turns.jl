const _TGCBracket = NTuple{2,_TGCQ}

const _TGCTurn = @NamedTuple{bracket::_TGCBracket, outgoing_sign::Int8}

const _TGCBounces = @NamedTuple{
    count::Int,
    positive::Union{Nothing,_TGCBracket},
    negative::Union{Nothing,_TGCBracket},
    period::Union{Nothing,_TGCBracket},
}

_tgc_empty_bounces() = _TGCBounces((0, nothing, nothing, nothing))

function _tgc_record_bounce(history, turn)
    bounds, side = turn.bracket, turn.outgoing_sign
    previous = side > 0 ? history.positive : history.negative
    opposite = side > 0 ? history.negative : history.positive
    (previous === nothing || (opposite !== nothing && previous[2] <= opposite[1])) &&
        (opposite === nothing || opposite[2] <= bounds[1]) ||
        throw(ArgumentError("tokamak guiding-centre turning directions or ordering differ"))
    period = if previous === nothing
        history.period
    else
        previous[2] <= bounds[1] ||
            throw(ArgumentError("tokamak guiding-centre bounce brackets overlap"))
        (bounds[1] - previous[2], bounds[2] - previous[1])
    end
    positive = side > 0 ? bounds : history.positive
    negative = side < 0 ? bounds : history.negative
    return _TGCBounces((Base.checked_add(history.count, 1), positive, negative, period))
end

# Products of two cubic Bézier coordinates give degree-six Bernstein
# coefficients for P_phi - q*psi along the admitted numerical flight.
function _tgc_turn_polynomial(number::N, controls, momentum, q_kappa) where {N}
    return ntuple(Val(7)) do k
        exponent = k - 1
        total = number(0.0)
        for i = max(0, exponent - 3):min(3, exponent)
            j = exponent - i
            multiplier = number(Float64(binomial(3, i) * binomial(3, j)))
            a, b = controls[i+1], controls[j+1]
            total += multiplier * (a[1] * b[1] + a[2] * b[2])
        end
        number(momentum) - number(q_kappa) * total / number(2.0 * binomial(6, exponent))
    end
end

function _tgc_signs(coefficients)
    first_sign = last_sign = changes = 0
    for x in coefficients
        side = x < 0 ? -1 : x > 0 ? 1 : 0
        iszero(side) && continue
        iszero(first_sign) && (first_sign = side)
        changes += Int(!iszero(last_sign) && last_sign != side)
        last_sign = side
    end
    return changes, first_sign, last_sign
end

function _tgc_bisect(coefficients::NTuple{7,_TGCQ})
    level = collect(coefficients)
    left, right = similar(level), similar(level)
    left[1], right[7] = level[1], level[7]
    for k = 2:7
        n = 8 - k
        for i = 1:n
            level[i] = (level[i] + level[i+1]) / 2
        end
        left[k], right[n] = level[1], level[n]
    end
    return Tuple(left), Tuple(right)
end

function _tgc_interior_turns!(events, coefficients, lo, hi, remaining, sign_I)
    changes, _, last_sign = _tgc_signs(coefficients)
    iszero(changes) && return nothing
    if iszero(remaining)
        changes == 1 ||
            throw(ArgumentError("tokamak guiding-centre turning roots are unresolved at this step"))
        push!(events, _TGCTurn(((lo, hi), Int8(sign_I * last_sign))))
        return nothing
    end
    split = (lo + hi) / 2
    left, right = _tgc_bisect(coefficients)
    at_split = iszero(last(left))
    if at_split
        derivative = right[2]
        !iszero(derivative) ||
            throw(ArgumentError("tokamak guiding-centre has an unresolved multiple turning root"))
    end
    _tgc_interior_turns!(events, left, lo, split, remaining - 1, sign_I)
    if at_split
        side = right[2] < 0 ? -sign_I : sign_I
        push!(events, _TGCTurn(((split, split), Int8(side))))
    end
    _tgc_interior_turns!(events, right, split, hi, remaining - 1, sign_I)
    return nothing
end

function _tgc_turns(coefficients, start, stop, precision_bits, sign_I)
    events = _TGCTurn[]
    all(iszero, coefficients) && return events
    _tgc_interior_turns!(events, coefficients, start, stop, precision_bits, sign_I)
    # Time intervals are open at their first endpoint. A simple exact
    # closing root belongs here, even if the next interval begins at it.
    if iszero(last(coefficients))
        previous = coefficients[6]
        !iszero(previous) ||
            throw(ArgumentError("tokamak guiding-centre has a multiple closing turning root"))
        side = previous > 0 ? -sign_I : sign_I
        push!(events, _TGCTurn(((stop, stop), Int8(side))))
    end
    return events
end
