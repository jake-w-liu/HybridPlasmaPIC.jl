# Two Float64 numbers that surely enclose an exact number. Each operation moves its rounded ends
# outward by one number, which covers their rounding in any direction. Operations on infinite ends
# can give NaN. Every comparison with NaN fails, so a decision must need a comparison that holds.

struct _Enclosure
    lower::Float64
    upper::Float64
end

@inline _outward(lower::Float64, upper::Float64) = _Enclosure(prevfloat(lower), nextfloat(upper))

# Stored binary numbers up to Float64 are exact.
@inline _enclose(x::Union{Float16,Float32,Float64}) = _Enclosure(x, x)
_enclose(x::AbstractFloat) = _enclose(_exact_rational(x))
function _enclose(x::Rational{BigInt})
    iszero(x) && return _Enclosure(0.0, 0.0)
    rounded = _from_exact(Float64, x)
    return _outward(rounded, rounded)
end

@inline _surely_zero(a::_Enclosure) = iszero(a.lower) && iszero(a.upper)

@inline Base.:+(a::_Enclosure, b::_Enclosure) = _outward(a.lower + b.lower, a.upper + b.upper)
@inline Base.:-(a::_Enclosure, b::_Enclosure) = _outward(a.lower - b.upper, a.upper - b.lower)
@inline function Base.:*(a::_Enclosure, b::_Enclosure)
    ends = (a.lower * b.lower, a.lower * b.upper, a.upper * b.lower, a.upper * b.upper)
    return _outward(min(ends...), max(ends...))
end

@inline function _enclosed_square(a::_Enclosure)
    near, far = minmax(abs(a.lower), abs(a.upper))
    lower = a.lower <= 0 <= a.upper ? 0.0 : max(0.0, prevfloat(near * near))
    return _Enclosure(lower, nextfloat(far * far))
end

# The root of a number that is not negative, although its lower end may be.
@inline _enclosed_root(a::_Enclosure) =
    _Enclosure(max(0.0, prevfloat(sqrt(max(0.0, a.lower)))), nextfloat(sqrt(a.upper)))
