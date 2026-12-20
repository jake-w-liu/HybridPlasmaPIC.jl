# Double-double values with a rigorous bound on their absolute error. Formulas whose exact
# value is rational evaluate in them first and form the rational only where a rounding
# stays undecided. A value is decided while its leading part is zero or lies between
# 2^-900 and 2^900 in magnitude; otherwise it is undecided and carries an infinite bound.
# Each operation then loses less than 2^-102 of its result. The factor 1 + 2^-48 covers
# the rounding of the bound itself, and 2^-1000 the remainders that leave the normal range.

struct _BoundedDouble
    value::_DoubleFloat64
    error::Float64
end

const _BOUNDED_ZERO = _BoundedDouble((0.0, 0.0), 0.0)
const _BOUNDED_UNDECIDED = _BoundedDouble((1.0, 0.0), Inf)

@inline _bounded_range(x::Float64) = iszero(x) || 0x1p-900 <= abs(x) <= 0x1p900
@inline _bounded_exact_zero(a::_BoundedDouble) = iszero(a.value[1]) && iszero(a.error)
@inline _bounded_decided(a::_BoundedDouble) = isfinite(a.error)

# Stored binary values are exact.
@inline _bounded(x::Float64) =
    _bounded_range(x) ? _BoundedDouble((x, 0.0), 0.0) : _BOUNDED_UNDECIDED
@inline _bounded(x::Union{Float16,Float32}) = _bounded(Float64(x))
_bounded(x::Integer) = _bounded(_exact_rational(x))

# The nearest double-double of a rational, with its exact error rounded up.
function _bounded(x::Rational{BigInt})
    head = _from_exact(Float64, x)
    _bounded_range(head) || return _BOUNDED_UNDECIDED
    rest = x - _exact_rational(head)
    low = _from_exact(Float64, rest)
    isfinite(low) || return _BOUNDED_UNDECIDED
    missing = abs(rest - _exact_rational(low))
    error = iszero(missing) ? 0.0 : nextfloat(_from_exact(Float64, missing))
    return _BoundedDouble((head, low), error)
end

@inline function _bounded_result(value::_DoubleFloat64, propagated::Float64)
    size = abs(value[1])
    _bounded_range(size) || return _BOUNDED_UNDECIDED
    error = (propagated + 0x1p-102 * size) * (1 + 0x1p-48) + 0x1p-1000
    return isfinite(error) ? _BoundedDouble(value, error) : _BOUNDED_UNDECIDED
end

@inline _bounded_neg(a::_BoundedDouble) = _BoundedDouble((-a.value[1], -a.value[2]), a.error)

@inline function _bounded_add(a::_BoundedDouble, b::_BoundedDouble)
    value = _dd_add(a.value, b.value)
    # Exact operands sum to an exact zero only if their sum is zero.
    iszero(value[1]) && iszero(a.error) && iszero(b.error) && return _BOUNDED_ZERO
    return _bounded_result(value, a.error + b.error)
end
@inline _bounded_sub(a::_BoundedDouble, b::_BoundedDouble) = _bounded_add(a, _bounded_neg(b))

@inline function _bounded_mul(a::_BoundedDouble, b::_BoundedDouble)
    # An undecided factor may stand for an operand that the rationals would reject.
    _bounded_decided(a) && _bounded_decided(b) || return _BOUNDED_UNDECIDED
    (_bounded_exact_zero(a) || _bounded_exact_zero(b)) && return _BOUNDED_ZERO
    x, y = abs(a.value[1]), abs(b.value[1])
    iszero(x) || iszero(y) || 0x1p-900 <= x * y <= 0x1p900 || return _BOUNDED_UNDECIDED
    propagated = x * b.error + y * a.error + a.error * b.error
    return _bounded_result(_dd_mul(a.value, b.value), propagated)
end

@inline function _bounded_div(a::_BoundedDouble, b::_BoundedDouble)
    y = abs(b.value[1])
    # A lower bound of the exact divisor's magnitude.
    room = y * (1 - 0x1p-50) - b.error
    room > 0 || return _BOUNDED_UNDECIDED
    _bounded_exact_zero(a) && return _BOUNDED_ZERO
    x = abs(a.value[1])
    iszero(x) && return _bounded_result((0.0, 0.0), a.error / room)
    0x1p-900 <= x / y <= 0x1p900 || return _BOUNDED_UNDECIDED
    value = _dd_div(a.value, b.value)
    return _bounded_result(value, (a.error + abs(value[1]) * b.error) / room)
end

@inline _bounded_inv(a::_BoundedDouble) = _bounded_div(_BoundedDouble((1.0, 0.0), 0.0), a)

# The exact value rounded once to T, with whether that rounding is certain. Only an exact
# zero is a certain zero.
@inline function _bounded_round(::Type{T}, x::_BoundedDouble) where {T<:Union{Float32,Float64}}
    head, rest = x.value
    iszero(head) && return zero(T), iszero(x.error)
    _bounded_decided(x) || return zero(T), false
    bound = x.error + 0x1p-104 * abs(head)
    return _certain_rounding(T, head, head + (rest - bound), head + (rest + bound))
end
