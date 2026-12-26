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

# The leading 120 bits of a rational. The bound covers what two Float64 numbers do not hold.
function _bounded(x::Rational{BigInt})
    iszero(x) && return _BOUNDED_ZERO
    num, den = numerator(x), denominator(x)
    iszero(den) && return _BOUNDED_UNDECIDED
    bits(integer) = Int(Base.GMP.MPZ.sizeinbase(integer, 2))
    power = bits(num) - bits(den) - 120
    # The quotient lies between 2^119 and 2^121.
    quotient, dropped = divrem(num << max(-power, 0), den << max(power, 0))
    integer = quotient % Int128
    head = Float64(integer)
    rest = integer - Int128(head)
    low = Float64(rest)
    error = Float64(abs(rest - Int128(low)) + !iszero(dropped))
    # In this range the three numbers keep all their digits.
    scaled = ldexp(head, power)
    # The exact zero returned above is the only one we can certify. Scaling a
    # nonzero numerator past the subnormal range can also produce a zero.
    !iszero(scaled) && _bounded_range(scaled) || return _BOUNDED_UNDECIDED
    return _BoundedDouble((scaled, ldexp(low, power)), ldexp(error, power))
end

@inline function _bounded_result(value::_DoubleFloat64, propagated::Float64)
    size = abs(value[1])
    _bounded_range(size) || return _BOUNDED_UNDECIDED
    error = (propagated + 0x1p-102 * size) * (1 + 0x1p-48) + 0x1p-1000
    return isfinite(error) ? _BoundedDouble(value, error) : _BOUNDED_UNDECIDED
end

# An exact value that fits in one Float64. Two of them have an exact sum and an exact product,
# which often lie halfway between two numbers when a step is a power of two.
@inline _bounded_single(a::_BoundedDouble) = iszero(a.error) && iszero(a.value[2])
@inline function _bounded_exact(value::_DoubleFloat64)
    iszero(value[1]) && return _BOUNDED_ZERO
    return _bounded_range(value[1]) ? _BoundedDouble(value, 0.0) : _BOUNDED_UNDECIDED
end

@inline _bounded_neg(a::_BoundedDouble) = _BoundedDouble((-a.value[1], -a.value[2]), a.error)

@inline function _bounded_add(a::_BoundedDouble, b::_BoundedDouble)
    _bounded_single(a) &&
        _bounded_single(b) &&
        return _bounded_exact(_eft_two_sum(a.value[1], b.value[1]))
    value = _dd_add(a.value, b.value)
    # Exact operands sum to an exact zero only if their sum is zero.
    iszero(value[1]) && iszero(a.error) && iszero(b.error) && return _BOUNDED_ZERO
    return _bounded_result(value, a.error + b.error)
end

@inline function _bounded_mul(a::_BoundedDouble, b::_BoundedDouble)
    # An undecided factor may stand for an operand that the rationals would reject.
    _bounded_decided(a) && _bounded_decided(b) || return _BOUNDED_UNDECIDED
    (_bounded_exact_zero(a) || _bounded_exact_zero(b)) && return _BOUNDED_ZERO
    x, y = abs(a.value[1]), abs(b.value[1])
    iszero(x) || iszero(y) || 0x1p-900 <= x * y <= 0x1p900 || return _BOUNDED_UNDECIDED
    _bounded_single(a) &&
        _bounded_single(b) &&
        return _bounded_exact(_eft_two_product(a.value[1], b.value[1]))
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

# The exact value rounded once to T, with whether that rounding is certain. Only an exact
# zero is a certain zero.
@inline function _bounded_round(::Type{T}, x::_BoundedDouble) where {T<:Union{Float32,Float64}}
    head, rest = x.value
    iszero(head) && return zero(T), iszero(x.error)
    _bounded_decided(x) || return zero(T), false
    if iszero(x.error) && (T === Float64 || iszero(rest))
        # The first part of an exact value is the value rounded to nearest.
        value = T(head)
        return value, isfinite(value) && !iszero(value)
    end
    bound = x.error + 0x1p-104 * abs(head)
    return _certain_rounding(T, head, head + (rest - bound), head + (rest + bound))
end

# These operators let one formula run on rationals and on certified values. With
# `_BoundedNumber` it makes the second kind from its operands.
@inline Base.:+(a::_BoundedDouble, b::_BoundedDouble) = _bounded_add(a, b)
@inline Base.:+(a::_BoundedDouble) = a
@inline Base.:-(a::_BoundedDouble) = _bounded_neg(a)
@inline Base.:-(a::_BoundedDouble, b::_BoundedDouble) = _bounded_add(a, _bounded_neg(b))
@inline Base.:*(a::_BoundedDouble, b::_BoundedDouble) = _bounded_mul(a, b)
@inline Base.:/(a::_BoundedDouble, b::_BoundedDouble) = _bounded_div(a, b)
@inline Base.abs(a::_BoundedDouble) = a.value[1] < 0 ? _bounded_neg(a) : a
@inline Base.zero(::Type{_BoundedDouble}) = _BOUNDED_ZERO
@inline Base.one(::Type{_BoundedDouble}) = _bounded(1.0)

struct _BoundedNumber end
@inline (::_BoundedNumber)(x) = _bounded(x)
@inline (::_BoundedNumber)(x::_BoundedDouble) = x

# A rational that many evaluations of a formula use, with its certified value.
struct _PreparedRational
    exact::Rational{BigInt}
    bounded::_BoundedDouble
end
_PreparedRational(x::Rational{BigInt}) = _PreparedRational(x, _bounded(x))
@inline (::_ExactNumber)(x::_PreparedRational) = x.exact
@inline (::_BoundedNumber)(x::_PreparedRational) = x.bounded

# A rational factor of long integers, which can lie outside the range of Float64. `bounded` holds
# its certified value over 2^power, which is near one.
struct _PreparedFactor
    exact::Rational{BigInt}
    bounded::_BoundedDouble
    power::Int
end
function _PreparedFactor(x::Rational{BigInt})
    power = ndigits(numerator(x); base = 2) - ndigits(denominator(x); base = 2)
    return _PreparedFactor(x, _bounded(_exact_binary_scale(x, -power)), power)
end

@inline function _bounded_shift(x::_BoundedDouble, power::Int)
    _bounded_exact_zero(x) && return x
    head = ldexp(x.value[1], power)
    _bounded_decided(x) && !iszero(head) && _bounded_range(head) || return _BOUNDED_UNDECIDED
    # A bound can lose digits below the normal range.
    return _BoundedDouble((head, ldexp(x.value[2], power)), ldexp(x.error, power) + 0x1p-1000)
end

# The certified product of an integer, a factor and 2^power. It takes the leading 120 bits of the
# integer, and the bound covers the rest. `lead` is overwritten.
function _bounded_product(x::BigInt, factor::_PreparedFactor, power::Int, lead::BigInt)
    iszero(x) && return _BOUNDED_ZERO
    dropped = max(Base.GMP.MPZ.sizeinbase(x, 2) - 120, 0)
    integer = Base.GMP.MPZ.fdiv_q_2exp!(lead, x, dropped) % Int128
    head = Float64(integer)
    rest = integer - Int128(head)
    low = Float64(rest)
    error = Float64(abs(rest - Int128(low)) + (dropped > 0))
    product = _bounded_mul(_BoundedDouble((head, low), error), factor.bounded)
    return _bounded_shift(product, dropped + factor.power + power)
end

# The same product, rounded once to T or infinite outside the range of T.
function _round_product(
    ::Type{T},
    x::BigInt,
    factor::_PreparedFactor,
    power::Int,
    nearest::Bool,
    lead::BigInt,
) where {T<:Union{Float32,Float64}}
    if nearest
        value, certain = _bounded_round(T, _bounded_product(x, factor, power, lead))
        certain && isfinite(value) && (!iszero(value) || iszero(x)) && return value
    end
    return _from_exact(T, _exact_binary_scale(x * factor.exact, power))
end

# The exact values of a formula, each rounded once to T or infinite outside the range of T.
# `nearest` tells that the processor rounds to nearest and keeps subnormal numbers, as
# `_boris_accuracy_mode()` does.
@inline function _round_each_once(formula::F, ::Type{T}, nearest::Bool) where {F,T}
    if nearest
        rounded = map(formula(_BoundedNumber())) do x
            value, certain = _bounded_round(T, x)
            value, certain && isfinite(value) && (!iszero(value) || iszero(x.value[1]))
        end
        all(last, rounded) && return map(first, rounded)
    end
    return map(x -> _from_exact(T, x), formula(_ExactNumber()))
end
@inline _round_once(formula::F, ::Type{T}, nearest::Bool) where {F,T} =
    only(_round_each_once(number -> (formula(number),), T, nearest))

# The dot product of two short tuples of stored values.
@inline _formula_dot(number::N, a::NTuple{D,Any}, b::NTuple{D,Any}) where {N,D} =
    +(map((x, y) -> number(x) * number(y), a, b)...)

# Whether a/b < c/d for finite a and c and positive b and d. Rounded quotients and products
# keep the order of the exact ones, so only equal ones need more digits.
@inline function _quotient_less(a::T, b::T, c::T, d::T) where {T<:Union{Float32,Float64}}
    left, right = a / b, c / d
    left == right || return left < right
    (a == c && b == d) && return false
    return _exact_rational(a) * _exact_rational(d) < _exact_rational(c) * _exact_rational(b)
end

# Whether the exact value is certainly zero or negative.
@inline _bounded_nonpositive(x::_BoundedDouble) =
    _bounded_exact_zero(x) || x.error < -x.value[1] * (1 - 0x1p-50)

# Whether the magnitude of the exact value is certainly at most `limit`. The factor covers the
# second part of the value and the rounding here.
@inline _bounded_at_most(x::_BoundedDouble, limit::Float64) =
    (abs(x.value[1]) + x.error) * (1 + 0x1p-50) <= limit

# Whether the exact value is certainly positive.
@inline _bounded_positive(x::_BoundedDouble) = x.error < x.value[1] * (1 - 0x1p-50)

# Add the value of a formula to an exact sum, as two Float64 numbers with a relative error near
# 2^-100. Values with different divisors would otherwise lengthen the sum with every term.
@inline function _add_short!(total, formula::F, nearest::Bool) where {F}
    certified = nearest ? formula(_BoundedNumber()) : _BOUNDED_UNDECIDED
    parts = _bounded_decided(certified) ? certified.value : _rational_pair(formula(_ExactNumber()))
    foreach(part -> _add_product!(total, part, 1.0), parts)
    return nothing
end

function _rational_pair(value::Rational{BigInt})
    head = _from_exact(Float64, value)
    isfinite(head) || throw(ArgumentError("a term of a work or entropy sum must be finite"))
    return head, _from_exact(Float64, value - _exact_rational(head))
end

# The square root of a nonnegative value, rounded up to the digits of T. It is a Float64 number,
# or NaN where a bound of the value cannot decide it.
@inline function _bounded_root_up(::Type{T}, x::_BoundedDouble) where {T<:Union{Float32,Float64}}
    _bounded_exact_zero(x) && return 0.0
    head = x.value[1]
    _bounded_decided(x) && x.error < 0x1p-60 * head || return NaN
    root = _dd_sqrt(x.value)
    # The root of a relative change is smaller than the change itself.
    bound = root[1] * (x.error / head + 0x1p-98)
    unit = ldexp(1.0, exponent(root[1]))
    function upward(value, rest)
        sum, left = _eft_two_sum(value / unit, rest / unit)
        rounded = T(sum)
        enough = Float64(rounded) > sum || (Float64(rounded) == sum && left <= 0)
        return enough ? rounded : nextfloat(rounded)
    end
    low, high = upward(root[1], root[2] - bound), upward(root[1], root[2] + bound)
    return low == high ? unit * Float64(low) : NaN
end

# The square root of a certainly positive value.
@inline function _bounded_sqrt(x::_BoundedDouble)
    head = x.value[1]
    _bounded_decided(x) && x.error < 0x1p-60 * head || return _BOUNDED_UNDECIDED
    root = _dd_sqrt(x.value)
    return _bounded_result(root, root[1] * (x.error / head + 0x1p-98))
end

# The square root of a positive value, rounded to nearest at the digits of T, or NaN as above.
@inline function _bounded_root(::Type{T}, x::_BoundedDouble) where {T<:Union{Float32,Float64}}
    root = _bounded_sqrt(x)
    _bounded_decided(root) || return NaN
    unit = ldexp(1.0, exponent(root.value[1]))
    rounded, certain = _bounded_round(T, _BoundedDouble(root.value ./ unit, root.error / unit))
    return certain ? unit * Float64(rounded) : NaN
end
@inline _formula_root(::_BoundedNumber, ::Type{T}, x) where {T} = _bounded(_bounded_root(T, x))
_formula_root(::_ExactNumber, ::Type{T}, x) where {T} =
    _scaled_positive_rational_root(T, x, RoundNearest)

# Whether a < b. A comparison of certified values that may fail counts as false, and the formula
# must then return doubtful values, so that the exact numbers decide.
_formula_less(::_ExactNumber, a, b) = a < b
@inline function _formula_less(::_BoundedNumber, a, b)
    difference = a - b
    return _bounded_nonpositive(difference) && !iszero(difference.value[1])
end
_formula_doubt(x::Rational{BigInt}) = x
@inline _formula_doubt(::_BoundedDouble) = _BOUNDED_UNDECIDED

# The remainder of x in [0, L). It is doubtful next to both ends.
_formula_mod(::_ExactNumber, x, L) = mod(x, L)
@inline function _formula_mod(::_BoundedNumber, x, L)
    turns = floor(x.value[1] / L.value[1])
    inside = iszero(turns) ? x : x - _bounded(turns) * L
    head = inside.value[1]
    # The room holds the second parts and the rounding of the comparisons as well.
    room = inside.error + L.error + 0x1p-50 * L.value[1]
    return room < head && head + room < L.value[1] ? inside : _BOUNDED_UNDECIDED
end

# The same upward root within a formula, for each kind of numbers.
@inline _formula_root_up(::_BoundedNumber, ::Type{T}, x) where {T} =
    _bounded(_bounded_root_up(T, x))
_formula_root_up(::_ExactNumber, ::Type{T}, x) where {T} =
    iszero(x) ? x : _scaled_positive_rational_root(T, x, RoundUp)
