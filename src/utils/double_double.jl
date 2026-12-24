# Real numbers of about 106 bits, for trial values that a later exact evaluation confirms.
# `_BoundedDouble` carries a bound of its error as well and is slower.
struct _DoubleDouble <: Real
    value::_DoubleFloat64
    # Without the untyped default constructor, which is ambiguous with those of `Real` in Base.
    _DoubleDouble(value::_DoubleFloat64) = new(value)
end
@inline _DoubleDouble(x::_DoubleDouble) = x
@inline _DoubleDouble(x::Union{Float16,Float32,Float64}) = _DoubleDouble((Float64(x), 0.0))
@inline function _DoubleDouble(x::Union{Bool,Int32,Int64})
    head = Float64(x)
    # Below this bound the first part is exact.
    abs(head) < 2.0^53 && return _DoubleDouble((head, 0.0))
    return _DoubleDouble((head, Float64(Int128(x) - Int128(head))))
end
_DoubleDouble(x::Integer) = _DoubleDouble(_exact_rational(x))
_DoubleDouble(x::Rational) = _DoubleDouble(_exact_rational(x))
function _DoubleDouble(x::Rational{BigInt})
    head = _from_exact(Float64, x)
    isfinite(head) || return _DoubleDouble((head, 0.0))
    return _DoubleDouble((head, _from_exact(Float64, x - _exact_rational(head))))
end

Base.promote_rule(
    ::Type{_DoubleDouble},
    ::Type{<:Union{Integer,Rational,Float16,Float32,Float64}},
) = _DoubleDouble

@inline Base.:+(a::_DoubleDouble, b::_DoubleDouble) = _DoubleDouble(_dd_add(a.value, b.value))
@inline Base.:-(a::_DoubleDouble, b::_DoubleDouble) = _DoubleDouble(_dd_sub(a.value, b.value))
@inline Base.:*(a::_DoubleDouble, b::_DoubleDouble) = _DoubleDouble(_dd_mul(a.value, b.value))
@inline Base.:/(a::_DoubleDouble, b::_DoubleDouble) = _DoubleDouble(_dd_div(a.value, b.value))
@inline Base.:-(a::_DoubleDouble) = _DoubleDouble((-a.value[1], -a.value[2]))
@inline Base.literal_pow(::typeof(^), x::_DoubleDouble, ::Val{2}) = x * x
@inline Base.literal_pow(::typeof(^), x::_DoubleDouble, ::Val{3}) = (x * x) * x
@inline Base.literal_pow(::typeof(^), x::_DoubleDouble, ::Val{4}) = (x * x) * (x * x)
@inline Base.sqrt(x::_DoubleDouble) = iszero(x) ? x : _DoubleDouble(_dd_sqrt(x.value))
@inline Base.abs(x::_DoubleDouble) = x.value[1] < 0 ? -x : x

# The parts do not overlap, so the first ones decide unless they are equal.
@inline Base.:(==)(a::_DoubleDouble, b::_DoubleDouble) = a.value == b.value
@inline Base.:<(a::_DoubleDouble, b::_DoubleDouble) =
    a.value[1] < b.value[1] || (a.value[1] == b.value[1] && a.value[2] < b.value[2])
@inline Base.:<=(a::_DoubleDouble, b::_DoubleDouble) =
    a.value[1] < b.value[1] || (a.value[1] == b.value[1] && a.value[2] <= b.value[2])
@inline Base.isless(a::_DoubleDouble, b::_DoubleDouble) = a < b
@inline Base.iszero(x::_DoubleDouble) = iszero(x.value[1])
@inline Base.isfinite(x::_DoubleDouble) = isfinite(x.value[1]) && isfinite(x.value[2])
@inline Base.zero(::Type{_DoubleDouble}) = _DoubleDouble((0.0, 0.0))
@inline Base.one(::Type{_DoubleDouble}) = _DoubleDouble((1.0, 0.0))

@inline function _dd_floor(x::_DoubleDouble)
    head = floor(x.value[1])
    head == x.value[1] || return _DoubleDouble((head, 0.0))
    return _DoubleDouble(_eft_fast_two_sum(head, floor(x.value[2])))
end
# An integer outside the range of `I` throws an `InexactError`, as for Float64.
@inline function Base.floor(::Type{I}, x::_DoubleDouble) where {I<:Integer}
    head, rest = _dd_floor(x).value
    return Base.checked_add(I(head), I(rest))
end
@inline Base.ceil(::Type{I}, x::_DoubleDouble) where {I<:Integer} = -floor(I, -x)
# For a positive divisor, with a result in [0, y).
@inline function Base.mod(x::_DoubleDouble, y::_DoubleDouble)
    rest = x - _dd_floor(x / y) * y
    rest < zero(rest) && (rest += y)
    return rest < y ? rest : zero(rest)
end

_exact_rational(x::_DoubleDouble) = sum(_exact_rational, x.value)
@inline _from_exact(::Type{T}, x::_DoubleDouble) where {T<:Union{Float32,Float64}} = T(x.value[1])
# Integers near a number: unbounded for a fraction, and Int for a double-double.
_floor_integer(x::Rational{BigInt}) = floor(BigInt, x)
_ceil_integer(x::Rational{BigInt}) = ceil(BigInt, x)
@inline _floor_integer(x::_DoubleDouble) = floor(Int, x)
@inline _ceil_integer(x::_DoubleDouble) = ceil(Int, x)

# The maker of numbers for the elements of an array.
@inline _number_maker(::Type{Rational{BigInt}}) = _ExactNumber()
@inline _number_maker(::Type{_DoubleDouble}) = _DoubleDouble
