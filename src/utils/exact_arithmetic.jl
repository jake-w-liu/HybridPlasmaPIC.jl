# Exact conversions used by cold numerical fallbacks. Callers supply finite
# floating-point operands and finite Rational{BigInt} results.

_exact_rational(value) = Rational{BigInt}(value)

# Formulas that take the maker of their numbers run on exact rationals with this one.
struct _ExactNumber end
@inline (::_ExactNumber)(x) = _exact_rational(x)

# Map a represented sine/cosine pair to the exact unit circle by using
# the half-angle chart whose denominator is at least one.
@inline function _unit_circle(number, sine, cosine)
    unit = number(1.0)
    t = number(sine) / (unit + number(abs(cosine)))
    t2 = t * t
    cosine_unit = (unit - t2) / (unit + t2)
    return ((t + t) / (unit + t2), cosine < 0 ? -cosine_unit : cosine_unit)
end
_exact_unit_circle(sine, cosine) = _unit_circle(_ExactNumber(), sine, cosine)

# Bind each bit word to its concrete IEEE format even when a caller's type
# parameter is abstract during package-wide inference.
@inline _ieee_from_bits(bits::UInt16) = reinterpret(Float16, bits)
@inline _ieee_from_bits(bits::UInt32) = reinterpret(Float32, bits)
@inline _ieee_from_bits(bits::UInt64) = reinterpret(Float64, bits)

# Keep a binary scale outside floating-point range until its complete source
# expression is composed. The finite conversion remains the canonical owner.
function _exact_binary_scale(value, power::Int)
    exact = _exact_rational(value)
    n, d = numerator(exact), denominator(exact)
    return power >= 0 ? (n << power) // d : n // (d << -power)
end

# Assemble an already-rounded IEEE grid point without a float conversion or
# scaling operation. Callers supply 0 <= rounded <= 2^p and a quantum between
# the minimum subnormal quantum and emax-p+1. The only p+1-bit value is the
# exact carry 2^p; normalizing it discards a zero bit, never another rounding.
@inline function _pack_rounded_ieee(
    ::Type{T},
    rounded::Integer,
    quantum::Integer,
    negative::Bool,
) where {T<:Union{Float16,Float32,Float64}}
    U = T === Float16 ? UInt16 : T === Float32 ? UInt32 : UInt64
    sign = (negative ? one(U) : zero(U)) << (8sizeof(T) - 1)
    integer = UInt64(rounded)
    iszero(integer) && return _ieee_from_bits(sign)
    fraction_bits = precision(T) - 1
    exponent_bits = 8sizeof(T) - precision(T)
    bias = (1 << (exponent_bits - 1)) - 1
    minimum_quantum = 1 - bias - fraction_bits
    top = 63 - leading_zeros(integer)
    power = Int(quantum) + top
    if power > bias
        # A rounded carry at the last binade selects the Inf endpoint.
        exponent = U((1 << exponent_bits) - 1) << fraction_bits
        return _ieee_from_bits(sign | exponent)
    elseif power < 1 - bias
        fraction = U(integer << (Int(quantum) - minimum_quantum))
        return _ieee_from_bits(sign | fraction)
    end
    normalized =
        top <= fraction_bits ? integer << (fraction_bits - top) : integer >> (top - fraction_bits)
    fraction = U(normalized & ((UInt64(1) << fraction_bits) - 1))
    exponent = U(power + bias) << fraction_bits
    return _ieee_from_bits(sign | exponent | fraction)
end

# Compare positive integer dyadics without shifting by their absolute scale.
# Equal effective bit lengths imply the alignment is bounded by operand widths.
function _compare_scaled(a::BigInt, ea::Int128, b::BigInt, eb::Int128)
    iszero(a) && return iszero(b) ? 0 : -1
    iszero(b) && return 1
    ba, bb = Int128(ndigits(a; base = 2)) + ea, Int128(ndigits(b; base = 2)) + eb
    ba != bb && return cmp(ba, bb)
    return ea >= eb ? cmp(a << Int(ea - eb), b) : cmp(a, b << Int(eb - ea))
end

# Compare one positive dyadic against a sum of two. Only overlapping binades
# need subtraction; a remote small term is compared to the exact remainder.
function _compare_scaled_sum(a::BigInt, ea::Int128, b::BigInt, eb::Int128, c::BigInt, ec::Int128)
    iszero(b) && return _compare_scaled(a, ea, c, ec)
    iszero(c) && return _compare_scaled(a, ea, b, eb)
    iszero(a) && return -1
    if _compare_scaled(b, eb, c, ec) < 0
        b, eb, c, ec = c, ec, b, eb
    end
    ba, bb = Int128(ndigits(a; base = 2)) + ea, Int128(ndigits(b; base = 2)) + eb
    ba < bb && return -1
    ba > bb + 1 && return 1
    scale = min(ea, eb)
    remainder = (a << Int(ea - scale)) - (b << Int(eb - scale))
    remainder <= 0 && return -1
    return _compare_scaled(remainder, scale, c, ec)
end

# Round a positive exact value whose binade and comparisons with q*2^e are
# supplied by its owner. The binary search uses p-bit integers, not absolute
# input exponents. This also handles MPFR's abrupt underflow (no subnormals).
function _round_exact_comparison(
    ::Type{T},
    binade::Int128,
    compare,
    negative::Bool,
) where {T<:AbstractFloat}
    mode = T === BigFloat ? rounding(BigFloat) : RoundNearest
    nearest = mode === RoundNearest
    away = mode === RoundFromZero || (negative ? mode === RoundDown : mode === RoundUp)
    p = precision(T)
    minimum = nextfloat(zero(T))
    minimum_exponent = exponent(minimum)
    maximum_exponent = exponent(floatmax(T))
    if binade < minimum_exponent
        above_half = nearest && compare(BigInt(1), Int128(minimum_exponent) - 1) > 0
        magnitude = away || above_half ? minimum : zero(T)
        return negative ? -magnitude : magnitude
    elseif binade > maximum_exponent
        magnitude = nearest || away ? T(Inf) : floatmax(T)
        return negative ? -magnitude : magnitude
    end
    quantum = binade - p + 1
    if T !== BigFloat
        quantum = max(quantum, Int128(minimum_exponent))
    end
    lower, upper = BigInt(0), BigInt(1) << p
    while upper - lower > 1
        middle = (lower + upper) >> 1
        if compare(middle, quantum) >= 0
            lower = middle
        else
            upper = middle
        end
    end
    if nearest
        side = compare(2lower + 1, quantum - 1)
        (side > 0 || (side == 0 && isodd(lower))) && (lower += 1)
    elseif away && compare(lower, quantum) > 0
        lower += 1
    end
    if T <: Union{Float16,Float32,Float64}
        return _pack_rounded_ieee(T, lower, quantum, negative)
    end
    negative && (lower = -lower)
    if T === BigFloat
        result = zero(BigFloat)
        ccall(
            (:mpfr_set_z_2exp, Base.MPFR.libmpfr),
            Cint,
            (Ref{BigFloat}, Ref{BigInt}, Clong, Base.MPFR.MPFRRoundingMode),
            result,
            lower,
            Clong(quantum),
            Base.MPFR.rounding_raw(BigFloat),
        )
        return result
    end
    return ldexp(T(lower), Int(quantum))
end

function _round_finite_component(::Type{T}, compare, negative, context) where {T}
    lower = Int128(exponent(nextfloat(zero(T)))) - 2
    # A binade above the largest finite one selects the overflow endpoint.
    upper = Int128(exponent(floatmax(T))) + 2
    while upper - lower > 1
        mid = (lower + upper) >> 1
        if compare(BigInt(1), mid) >= 0
            lower = mid
        else
            upper = mid
        end
    end
    result = _round_exact_comparison(T, lower, compare, negative)
    isfinite(result) || throw(ArgumentError("$context is outside its materialized range"))
    return result
end

# The sign of a + b/sqrt(norm2) needs a square comparison only for opposed signs.
# Callers multiply by this sign, but Base's cmp of two Rational{BigInt} returns
# the raw GMP value, whose magnitude can exceed one.
function _inverse_root_sum_sign(a, b, norm2)
    x, y = cmp(a, 0), cmp(b, 0)
    iszero(x) && return y
    (iszero(y) || x == y) && return x
    return x * sign(cmp(a^2 * norm2, b^2))
end

# For an integer z and positive integer d, floor((z + r)/d) depends
# only on floor(r). Take the integer root before dividing, rounding a
# negative irrational term toward minus infinity.
function _scaled_root_sum_floor(signed, den, root_sign, square, shift)
    n, d = numerator(square) << (2shift), denominator(square)
    q = isqrt(div(n, d))
    if root_sign < 0
        q = q^2 * d == n ? -q : -q - 1
    end
    # The caller has already selected the sign of the complete sum.
    return div((signed << shift) + q, den)
end

function _round_ieee_root_sum(
    ::Type{T},
    signed,
    den,
    root_sign,
    square,
    compare,
    negative,
    context,
) where {T<:Union{Float16,Float32,Float64}}
    p = precision(T)
    minimum_quantum = exponent(floatmin(T)) - p + 1
    # Start with several guard bits relative to the rational addend.
    # If cancellation leaves too few, use the finest output spacing.
    shift = clamp(p + 4 + ndigits(den; base = 2) - ndigits(signed; base = 2), 0, -minimum_quantum)
    high = _scaled_root_sum_floor(signed, den, root_sign, square, shift)
    if shift < -minimum_quantum && ndigits(high; base = 2) < p
        shift = -minimum_quantum
        high = _scaled_root_sum_floor(signed, den, root_sign, square, shift)
    end
    drop = max(0, ndigits(high; base = 2) - p)
    quantum = drop - shift
    lower = high >> drop
    side = compare(2lower + 1, quantum - 1)
    if side > 0 || (iszero(side) && isodd(lower))
        lower += 1
    end
    result = _pack_rounded_ieee(T, lower, quantum, negative)
    isfinite(result) || throw(ArgumentError("$context is outside its materialized range"))
    return result
end

# Round a + b / sqrt(norm2) in one operation, including near cancellation.
function _round_inverse_root_sum(
    ::Type{T},
    a::Rational{BigInt},
    b::Rational{BigInt},
    norm2::Rational{BigInt},
    context,
) where {T}
    norm2 > 0 || throw(ArgumentError("$context needs a positive squared denominator"))
    if iszero(b)
        result = _from_exact(T, a)
        isfinite(result) || throw(ArgumentError("$context is outside its materialized range"))
        return result
    end
    if iszero(a)
        mode = T === BigFloat ? rounding(BigFloat) : RoundNearest
        result = _sqrt_from_exact(T, b^2 / norm2, Int128(0), mode, b < 0)
        isfinite(result) || throw(ArgumentError("$context is outside its materialized range"))
        return result
    end
    direction = _inverse_root_sum_sign(a, b, norm2)
    iszero(direction) && return zero(T)
    # Multiply by the denominator of a once. At every candidate n*2^e
    # compare the signed integer remainder with the same radical, without
    # repeated rational normalization at every mantissa bit.
    den = denominator(a)
    signed = direction * numerator(a)
    root_sign = direction * cmp(b, 0)
    square = (den * b)^2 / norm2
    function compare(n, e)
        shift = max(0, -Int(e))
        remainder = (signed << shift) - ((n * den) << max(0, Int(e)))
        side = cmp(remainder, 0)
        (iszero(side) || side == root_sign) && return root_sign
        return side * _compare_scaled(
            remainder^2 * denominator(square),
            Int128(0),
            numerator(square),
            Int128(2 * shift),
        )
    end
    if T <: Union{Float16,Float32,Float64}
        return _round_ieee_root_sum(
            T,
            signed,
            den,
            root_sign,
            square,
            compare,
            direction < 0,
            context,
        )
    elseif T === BigFloat
        # MPFR's exponent range can dwarf the operands. For
        # x = |s ± sqrt(N/D)| / d, the sum of the four integer widths
        # bounds |log2(x)|. For cancellation use |s²D - N| >= 1 and
        # divide by D*d*(|s| + sqrt(N/D)). Exact zero was handled above.
        bound = sum(
            z -> ndigits(z; base = 2),
            (signed, den, numerator(square), denominator(square)),
        )
        function bounded_compare(n, e)
            iszero(n) && return 1
            width = ndigits(n; base = 2) + e
            width > bound && return -1
            width <= -bound && return 1
            return compare(n, e)
        end
        return _round_finite_component(T, bounded_compare, direction < 0, context)
    end
    return _round_finite_component(T, compare, direction < 0, context)
end

function _from_exact(::Type{T}, value::Rational{BigInt}, power::Int128) where {T<:AbstractFloat}
    signed_n, d = numerator(value), denominator(value)
    iszero(signed_n) && return zero(T)
    negative = signed_n < 0
    # Bound once: the comparison closure below would box a reassigned name.
    n = abs(signed_n)
    binade = Int128(ndigits(n; base = 2) - ndigits(d; base = 2)) + power
    _compare_scaled(n, power, d, binade) < 0 && (binade -= 1)
    compare = (q, e) -> _compare_scaled(n, power, d * q, e)
    return _round_exact_comparison(T, binade, compare, negative)
end
# An odd significand over a power of two is in lowest terms, so the rational is built
# from two new integers, without the copies and greatest common divisor of `//`.
function _exact_rational(value::Union{Float16,Float32,Float64})
    isfinite(value) || return Rational{BigInt}(value)
    significand, power, sign = Base.decompose(value)
    iszero(significand) && return Base.unsafe_rational(BigInt, BigInt(0), BigInt(1))
    shift = trailing_zeros(significand)
    power += shift
    num, den = BigInt(Int64(significand >> shift) * Int64(sign)), BigInt(1)
    Base.GMP.MPZ.mul_2exp!(power >= 0 ? num : den, abs(power))
    return Base.unsafe_rational(BigInt, num, den)
end
function _exact_rational(value::BigFloat)
    isfinite(value) || return Rational{BigInt}(value)
    # Read stored bits directly. Floating scaling can overflow under a compact
    # MPFR exponent range, even when both the input and rational are finite.
    # Integer scaling also preserves inputs wider than the caller's precision.
    significand, power, sign = Base.decompose(value)
    n = BigInt(sign) * significand
    return power >= 0 ? (n << power) // BigInt(1) : n // (BigInt(1) << -power)
end

_from_exact(::Type{T}, value::Rational{BigInt}) where {T<:AbstractFloat} = T(value)

# Rational numbers as integers over their least common denominator.
function _common_integers(values)
    common = mapreduce(denominator, lcm, values; init = BigInt(1))
    return map(x -> numerator(x) * div(common, denominator(x)), values), common
end

# Follow the exact largest |a - b| as (rounded, exact). With `filtered`, rounding is
# monotone and reads every operand, so only pairs whose rounded difference reaches the
# largest one so far can hold the maximum. A flushing mode may read subnormal operands
# as zero, so there every pair is compared exactly.
@inline function _note_difference(
    largest::Tuple{T,Rational{BigInt}},
    a::T,
    b::T,
    filtered::Bool,
) where {T}
    if filtered
        low, high = minmax(a, b)
        difference = high - low
        (low == high || difference < largest[1]) && return largest
        return difference, max(largest[2], _exact_rational(high) - _exact_rational(low))
    end
    a === b && return largest
    return largest[1], max(largest[2], abs(_exact_rational(a) - _exact_rational(b)))
end

function _exact_max_difference_scan(a, b, filtered)
    largest = (zero(eltype(a)), zero(Rational{BigInt}))
    for i in eachindex(a, b)
        largest = _note_difference(largest, a[i], b[i], filtered)
    end
    return largest[2]
end

# Rounding to nearest with subnormals kept makes the two-sum (s, e) of high and -low
# exact whenever both parts are finite. Rounding is monotone, so a larger s means an
# exact difference at least as large, and equal s are ordered by e. The largest pair is
# then the exact maximum, and only it becomes a rational.
function _exact_max_difference(
    a::AbstractArray{T},
    b::AbstractArray{T},
) where {T<:Union{Float32,Float64}}
    _boris_accuracy_mode() || return _exact_max_difference_scan(a, b, false)
    best, error = zero(T), zero(T)
    for i in eachindex(a, b)
        low, high = minmax(a[i], b[i])
        s, e = _eft_two_sum(high, -low)
        isfinite(s) && isfinite(e) || return _exact_max_difference_scan(a, b, true)
        if s > best || (s == best && e > error)
            best, error = s, e
        end
    end
    return _exact_rational(best) + _exact_rational(error)
end

# The exact largest |a + h*b|. The fused operation rounds once, and rounding is monotone, so only
# elements whose rounded value reaches the largest one so far can hold the maximum.
function _exact_max_combination(
    a::AbstractArray{T},
    h::T,
    b::AbstractArray{T},
) where {T<:Union{Float32,Float64}}
    filtered, factor = _boris_accuracy_mode(), _exact_rational(h)
    rounded, largest = zero(T), zero(Rational{BigInt})
    for i in eachindex(a, b)
        a[i] === b[i] === zero(T) && continue
        value = abs(fma(h, b[i], a[i]))
        filtered && value < rounded && continue
        rounded = value
        largest = max(largest, abs(_exact_rational(a[i]) + factor * _exact_rational(b[i])))
    end
    return largest
end

function _from_exact(::Type{BigFloat}, value::Rational{BigInt})
    n, d = numerator(value), denominator(value)
    iszero(n) && return zero(BigFloat)
    # An integer operand can exceed the caller's MPFR exponent range even
    # when the ratio is near one. Round the complete ratio in that case.
    nb, db = ndigits(n; base = 2), ndigits(d; base = 2)
    if min(nb, db) < Base.MPFR.get_emin() || max(nb, db) > Base.MPFR.get_emax()
        return _from_exact(BigFloat, value, Int128(0))
    end
    # Exact integer operands followed by one division follow the caller's precision
    # and rounding mode.
    nfloat = BigFloat(n; precision = max(2, nb))
    dfloat = BigFloat(d; precision = max(2, db))
    return nfloat / dfloat
end

function _from_exact(::Type{T}, value::Rational{BigInt}) where {T<:Union{Float16,Float32,Float64}}
    signed_n, d = numerator(value), denominator(value)
    iszero(signed_n) && return zero(T)
    negative = signed_n < 0
    n = abs(signed_n)
    p = precision(T)
    maximum_exponent = exponent(floatmax(T))
    minimum_quantum = exponent(floatmin(T)) - p + 1

    # Bit lengths bracket the binade exponent within one. Resolve it with an
    # exact comparison; early extremes avoid unnecessary large integer shifts.
    e = ndigits(n; base = 2) - ndigits(d; base = 2)
    if e > maximum_exponent + 1
        return negative ? -T(Inf) : T(Inf)
    elseif e < minimum_quantum - 1
        return negative ? -zero(T) : zero(T)
    end
    if e >= 0 ? n < d << e : n << -e < d
        e -= 1
    end
    e > maximum_exponent && return negative ? -T(Inf) : T(Inf)

    # Subnormals use one fixed quantum. Quotient/remainder comparison rounds
    # to nearest, ties to even, without a BigFloat or narrower-float intermediate.
    quantum = max(e - p + 1, minimum_quantum)
    scaled_n, scaled_d = quantum >= 0 ? (n, d << quantum) : (n << -quantum, d)
    quotient, remainder = divrem(scaled_n, scaled_d)
    twice_remainder = remainder << 1
    if twice_remainder > scaled_d || (twice_remainder == scaled_d && isodd(quotient))
        quotient += 1
    end
    return _pack_rounded_ieee(T, quotient, quantum, negative)
end

# Fixed-width dyadic conversion used by bounded exact diagnostic intervals.
@inline _exact_int128_magnitude(x::Int128) = x < 0 ? -unsigned(x) : unsigned(x)
function _from_exact(::Type{T}, value::Int128, exponent::Int) where {T<:Union{Float32,Float64}}
    iszero(value) && return zero(T)
    integer = _exact_int128_magnitude(value)
    count = 128 - leading_zeros(integer)
    actual_exponent = Int128(exponent) + count - 1
    minimum_quantum = Base.exponent(floatmin(T)) - precision(T) + 1
    actual_exponent > Base.exponent(floatmax(T)) && return copysign(T(Inf), value)
    actual_exponent < minimum_quantum - 1 && return copysign(zero(T), value)
    quantum = max(exponent + count - precision(T), minimum_quantum)
    shift = quantum - exponent
    rounded = if shift <= 0
        integer << -shift
    elseif shift >= 128
        # Int128 magnitude is at most 2^127; the only half-way case rounds to zero.
        UInt128(0)
    else
        whole = integer >> shift
        rest = integer & ((UInt128(1) << shift) - 1)
        half = UInt128(1) << (shift - 1)
        whole + (rest > half || (rest == half && isodd(whole)))
    end
    return _pack_rounded_ieee(T, rounded, quantum, value < 0)
end

# Round a bounded integer ratio and binary scale without a floating intermediate.
function _from_exact(
    ::Type{T},
    signed_n::Int128,
    d::UInt64,
    exponent::Int,
) where {T<:Union{Float32,Float64}}
    iszero(d) && throw(ArgumentError("exact scaled conversion denominator must be positive"))
    iszero(signed_n) && return zero(T)
    negative = signed_n < 0
    n = negative ? -unsigned(signed_n) : unsigned(signed_n)
    denominator = UInt128(d)
    nw = 128 - leading_zeros(n)
    dw = 64 - leading_zeros(d)
    binade = nw - dw
    if binade >= 0 ? n < (denominator << binade) : (n << -binade) < denominator
        binade -= 1
    end
    actual = Int128(exponent) + binade
    minimum_quantum = Base.exponent(floatmin(T)) - precision(T) + 1
    actual > Base.exponent(floatmax(T)) && return negative ? -T(Inf) : T(Inf)
    actual < minimum_quantum - 1 && return negative ? -zero(T) : zero(T)
    quantum = max(Int(actual) - precision(T) + 1, minimum_quantum)
    shift = Int128(exponent) - quantum
    if shift >= 0
        # The output exponent guards imply nw+shift <= dw+precision(T) <= 117.
        numerator = n << Int(shift)
        scaled_denominator = denominator
    else
        denominator_bits = Int128(dw) - shift
        denominator_bits > 128 && return negative ? -zero(T) : zero(T)
        numerator = n
        scaled_denominator = denominator << Int(-shift)
    end
    whole, rest = divrem(numerator, scaled_denominator)
    complement = scaled_denominator - rest
    rounded = whole + (rest > complement || (rest == complement && isodd(whole)))
    return _pack_rounded_ieee(T, rounded, quantum, negative)
end

# Existing collision callers require nearest, ties to even, independently of
# the caller's BigFloat mode. Scaled callers select rounding explicitly.
_sqrt_from_exact(::Type{T}, value::Rational{BigInt}) where {T<:AbstractFloat} =
    _sqrt_from_exact(T, value, Int128(0), RoundNearest, false)

# Round sign*sqrt(value*2^power) without expanding the absolute binary scale.
# Integer work depends on the rational's bit widths and destination precision.
function _sqrt_from_exact(
    ::Type{T},
    value::Rational{BigInt},
    power::Int128,
    mode::RoundingMode,
    negative::Bool,
) where {T<:AbstractFloat}
    n, d = numerator(value), denominator(value)
    n < 0 && throw(DomainError(value, "exact square root requires a nonnegative value"))
    iszero(d) && throw(ArgumentError("exact square root requires a finite value"))
    nearest = mode === RoundNearest
    away = mode === RoundFromZero || (negative ? mode === RoundDown : mode === RoundUp)
    (nearest || away || mode === RoundToZero || mode === RoundUp || mode === RoundDown) ||
        throw(ArgumentError("unsupported exact square-root rounding mode"))
    iszero(n) && return negative ? -zero(T) : zero(T)
    p = precision(T)
    maximum_exponent = exponent(floatmax(T))
    minimum_quantum = exponent(floatmin(T)) - p + 1

    e = ndigits(n; base = 2) - ndigits(d; base = 2)
    if e >= 0 ? n < d << e : n << -e < d
        e -= 1
    end
    # Int128 holds sums of the bounded number of native MPFR input exponents,
    # including cancellation near their Int64 limits.
    root_exponent = fld(Int128(e) + power, 2)
    if root_exponent > maximum_exponent
        magnitude = nearest || away ? T(Inf) : floatmax(T)
        return negative ? -magnitude : magnitude
    end

    minimum_positive = nextfloat(zero(T))
    minimum_exponent = exponent(minimum_positive)
    if root_exponent < minimum_exponent
        above_half = false
        if nearest && root_exponent == minimum_exponent - 1
            # Resolve the half-minimum tie before significand rounding. MPFR
            # has no subnormals; rounding first could erase the side of a tie.
            shift = power - 2 * Int128(minimum_exponent - 1)
            above_half = shift >= 0 ? n << Int(shift) > d : n > d << Int(-shift)
        end
        magnitude = away || above_half ? minimum_positive : zero(T)
        return negative ? -magnitude : magnitude
    end

    quantum = max(root_exponent - p + 1, Int128(minimum_quantum))
    shift = power - 2 * quantum
    # The selected root binade cancels power. These shifts are bounded by the
    # rational bit widths plus twice the output precision, even for huge power.
    scaled_n, scaled_d = shift >= 0 ? (n << Int(shift), d) : (n, d << Int(-shift))
    whole = isqrt(div(scaled_n, scaled_d))
    if nearest
        midpoint_square = scaled_d * (2 * whole + 1)^2
        four_n = 4 * scaled_n
        if four_n > midpoint_square || (four_n == midpoint_square && isodd(whole))
            whole += 1
        end
    elseif away && whole^2 * scaled_d != scaled_n
        whole += 1
    end
    if root_exponent == maximum_exponent && ndigits(whole; base = 2) > p
        return negative ? -T(Inf) : T(Inf)
    end
    if T === BigFloat
        # The integer alone may lie outside the caller's exponent range. This
        # signed significand and quantum already lie exactly on the output grid.
        result = BigFloat(0; precision = p)
        ccall(
            (:mpfr_set_z_2exp, Base.MPFR.libmpfr),
            Cint,
            (Ref{BigFloat}, Ref{BigInt}, Clong, Base.MPFR.MPFRRoundingMode),
            result,
            negative ? -whole : whole,
            Clong(quantum),
            Base.MPFR.MPFRRoundNearest,
        )
        return result
    end
    if T <: Union{Float16,Float32,Float64}
        return _pack_rounded_ieee(T, whole, quantum, negative)
    end
    magnitude = ldexp(T(whole), Int(quantum))
    return negative ? -magnitude : magnitude
end

# Keep `bits` significant bits, or one more, of an exact value. Ties move away
# from zero, and `down` truncates toward zero.
function _round_significant(value::Rational{BigInt}, bits::Int; down::Bool = false)
    iszero(value) && return value
    n, d = abs(numerator(value)), denominator(value)
    shift = bits - ndigits(n; base = 2) + ndigits(d; base = 2)
    shift >= 0 ? (n <<= shift) : (d <<= -shift)
    quotient = down ? div(n, d) : div(2n + d, 2d)
    rounded = _exact_binary_scale(Rational{BigInt}(quotient), -shift)
    return value < 0 ? -rounded : rounded
end

# Nearest root of a positive rational with `bits` significant bits, for state
# that is stored exactly. Ties move up.
function _rational_sqrt(value::Rational{BigInt}, bits::Int)
    value > 0 || throw(ArgumentError("rational square root requires a positive value"))
    n, d = numerator(value), denominator(value)
    power = ndigits(n; base = 2) - ndigits(d; base = 2)
    (power >= 0 ? n < d << power : n << -power < d) && (power -= 1)
    quantum = fld(power, 2) - bits + 1
    scaled = _exact_binary_scale(value, -2 * quantum)
    n, d = numerator(scaled), denominator(scaled)
    root = isqrt(div(n, d))
    4n >= d * (2 * root + 1)^2 && (root += 1)
    return _exact_binary_scale(Rational{BigInt}(root), quantum)
end

# Shorten the selected nonnegative values and give the exact remainder to the
# largest of them. The sum and every sign are unchanged.
function _shorten_conservatively!(values::Vector{Rational{BigInt}}, selected, bits::Int)
    remainder, largest = zero(Rational{BigInt}), 0
    for i in eachindex(values)
        selected[i] || continue
        short = _round_significant(values[i], bits; down = true)
        remainder += values[i] - short
        values[i] = short
        (largest == 0 || short > values[largest]) && (largest = i)
    end
    largest == 0 || (values[largest] += remainder)
    return values
end

# Directed positive root with a rational output scale. The root mantissa stays
# in [1, 2] even when the complete root cannot be represented in grid precision.
function _scaled_positive_rational_root(::Type{T}, value::Rational{BigInt}, mode) where {T}
    value > 0 || throw(ArgumentError("scaled square root requires a positive rational"))
    n, d = numerator(value), denominator(value)
    power = ndigits(n; base = 2) - ndigits(d; base = 2)
    if power >= 0 ? n < d << power : n << -power < d
        power -= 1
    end
    exponent = fld(power, 2)
    reduced = _exact_binary_scale(value, -2exponent)
    mantissa = _sqrt_from_exact(T, reduced, Int128(0), mode, false)
    return _exact_binary_scale(mantissa, exponent)
end

const _IEEEFloat = Union{Float16,Float32,Float64}

# Signed odd significand and binary exponent of a finite stored value.
@inline function _dyadic_parts(x::_IEEEFloat)
    isfinite(x) || throw(ArgumentError("exact dyadic arithmetic requires finite values"))
    significand, power, sign = Base.decompose(x)
    iszero(significand) && return Int64(0), 0
    shift = trailing_zeros(significand)
    return Int64(significand >> shift) * Int64(sign), Int(power) + shift
end

@inline _dyadic_product(a) = BigInt(a[1]), a[2]
@inline _dyadic_product(a, b) = BigInt(widemul(a[1], b[1])), a[2] + b[2]
@inline function _dyadic_product(a, b, rest...)
    integer, power = _dyadic_product(a, b)
    for c in rest
        integer *= c[1]
        power += c[2]
    end
    return integer, power
end

# Exact sum `integer * 2^power`. Adding stored binary values needs only shifts,
# while a rational sum reduces its fraction by a common divisor at every term.
# The sum owns its integer and updates it in place.
mutable struct _DyadicSum
    const integer::BigInt
    power::Int
end
_DyadicSum() = _DyadicSum(BigInt(0), 0)

# Add `term * 2^power`. The sum keeps no reference to `term`, which is overwritten.
function _dyadic_add!(total::_DyadicSum, term::BigInt, power::Int)
    mpz = Base.GMP.MPZ
    iszero(term) && return total
    if iszero(total.integer)
        mpz.set!(total.integer, term)
        total.power = power
        return total
    end
    shift = power - total.power
    if shift > 0
        mpz.mul_2exp!(term, shift)
    elseif shift < 0
        mpz.mul_2exp!(total.integer, -shift)
        total.power = power
    end
    mpz.add!(total.integer, term)
    return total
end

# GMP takes a C long, which has 32 bits on Windows.
@inline _fits_clong(a::Int64) = typemin(Clong) <= a <= typemax(Clong)
@inline function _set_int64!(x::BigInt, a::Int64)
    mpz = Base.GMP.MPZ
    _fits_clong(a) && return mpz.set_si!(x, a)
    # Signed high word and unsigned low word also cover typemin(Int64).
    mpz.set_si!(x, a >> 32)
    mpz.mul_2exp!(x, 32)
    return mpz.add_ui!(x, a % UInt32)
end
@inline function _mul_int64!(x::BigInt, a::BigInt, b::Int64)
    _fits_clong(b) && return Base.GMP.MPZ.mul_si!(x, a, b)
    return Base.GMP.MPZ.mul!(x, a, BigInt(b))
end
# Stencil loops can reuse a separate multiplier when the word does not fit.
@inline function _mul_int64!(x::BigInt, a::BigInt, b::Int64, scratch::BigInt)
    _fits_clong(b) && return Base.GMP.MPZ.mul_si!(x, a, b)
    return Base.GMP.MPZ.mul!(x, a, _set_int64!(scratch, b))
end

function _exact_rational(total::_DyadicSum)
    iszero(total.integer) && return zero(Rational{BigInt})
    # Without its factors of two the integer has no common divisor with the denominator.
    twos = trailing_zeros(total.integer)
    integer, power = total.integer >> twos, total.power + twos
    power >= 0 && return Rational{BigInt}(integer << power)
    return Base.unsafe_rational(BigInt, integer, BigInt(1) << -power)
end

# Exact signed sum of products of two stored binary values in fixed storage. Limb k
# has weight 2^(32(k-1) - 2148), so limb 1 holds the smallest Float64 product. The
# largest product starts below bit 4196 and one addition touches at most six limbs.
const _PRODUCT_SUM_ORIGIN = 2148
const _PRODUCT_SUM_LIMBS = 137
# Limbs stay below 2^63 while `pending` is at most this many units of 2^33.
const _PRODUCT_SUM_PENDING = 1 << 29

mutable struct _ExactProductSum
    const limbs::Vector{Int64}
    pending::Int
end
_ExactProductSum() = _ExactProductSum(zeros(Int64, _PRODUCT_SUM_LIMBS), 0)

# Clear a product sum for reuse by its owning workspace.
@inline function _reset_product_sum!(total::_ExactProductSum)
    fill!(total.limbs, zero(Int64))
    total.pending = 0
    return total
end

# Move completed 32-bit digits upward. The last limb keeps the sign.
function _carry_products!(total::_ExactProductSum)
    carry = Int64(0)
    for k = 1:(_PRODUCT_SUM_LIMBS-1)
        value = total.limbs[k] + carry
        carry = value >> 32
        total.limbs[k] = value & 0xffffffff
    end
    total.limbs[end] += carry
    total.pending = 0
    return nothing
end

# Add one normal value as two signed digits. Each limb grows by less than 2^52.
@inline function _add_normal!(limbs, x::Float64)
    bits = reinterpret(UInt64, x)
    significand = (bits & 0x000fffffffffffff) | 0x0010000000000000
    position = Int((bits >> 52) & 0x7ff) - 1075 + _PRODUCT_SUM_ORIGIN
    limb, shift = position >> 5, position & 31
    low, high = Int64((significand << shift) & 0xffffffff), Int64(significand >> (32 - shift))
    sign = reinterpret(Int64, bits) >> 63
    @inbounds limbs[limb+1] += xor(low, sign) - sign
    @inbounds limbs[limb+2] += xor(high, sign) - sign
    return nothing
end

# A rounded product below the largest finite value did not overflow, in any rounding
# mode, and one of at least 2^-900 leaves a remainder that is zero or at least 2^-1004.
# The remainder is then a multiple of the product's quantum below its unit in the last
# place, so the split is exact in every mode, flushing or not. A factor read as zero
# takes the exact path with the stored values.
@inline function _add_product!(total::_ExactProductSum, x::_IEEEFloat, y::_IEEEFloat)
    a, b = Float64(x), Float64(y)
    product = a * b
    if 0x1p-900 <= abs(product) < floatmax(Float64)
        total.pending >= _PRODUCT_SUM_PENDING && _carry_products!(total)
        total.pending += 1 << 20
        _add_normal!(total.limbs, product)
        remainder = fma(a, b, -product)
        iszero(remainder) || _add_normal!(total.limbs, remainder)
        return nothing
    end
    return _add_scaled_product!(total, x, y)
end

# Zero factors and products near either end of the range.
@noinline function _add_scaled_product!(total::_ExactProductSum, x, y)
    (mx, ex), (my, ey) = _dyadic_parts(x), _dyadic_parts(y)
    (iszero(mx) || iszero(my)) && return nothing
    # Each limb grows by less than 2^33.
    total.pending >= _PRODUCT_SUM_PENDING && _carry_products!(total)
    total.pending += 1
    product = widemul(mx, my)
    magnitude = unsigned(abs(product))
    position = ex + ey + _PRODUCT_SUM_ORIGIN
    limb, shift = position >> 5, position & 31
    low = UInt128(magnitude % UInt64) << shift
    high = (magnitude >> 64) << shift
    limbs = total.limbs
    for k = 1:3
        a, b = Int64(low & 0xffffffff), Int64(high & 0xffffffff)
        limbs[limb+k] += product < 0 ? -a : a
        limbs[limb+k+2] += product < 0 ? -b : b
        low >>= 32
        high >>= 32
    end
    return nothing
end

# Add x*y*z. The product x*y is split into its rounded value and an exact remainder
# under the guard of the two-factor sum, which holds in every floating-point mode, and
# each part times the stored z goes to that sum. `rest` takes every other product.
struct _ExactTripleSum
    products::_ExactProductSum
    rest::_DyadicSum
end
_ExactTripleSum() = _ExactTripleSum(_ExactProductSum(), _DyadicSum())
function _reset_product_sum!(total::_ExactTripleSum)
    _reset_product_sum!(total.products)
    _set_int64!(total.rest.integer, 0)
    return total
end

@inline function _add_product!(total::_ExactTripleSum, x::T, y::T, z::T) where {T<:_IEEEFloat}
    a, b = Float64(x), Float64(y)
    product = a * b
    if 0x1p-900 <= abs(product) < floatmax(Float64)
        _add_product!(total.products, product, z)
        remainder = fma(a, b, -product)
        iszero(remainder) || _add_product!(total.products, remainder, z)
        return nothing
    end
    parts = map(_dyadic_parts, (x, y, z))
    any(part -> iszero(part[1]), parts) && return nothing
    _dyadic_add!(total.rest, _dyadic_product(parts...)...)
    return nothing
end

function _exact_rational(total::_ExactTripleSum)
    products = _exact_rational(total.products)
    return iszero(total.rest.integer) ? products : products + _exact_rational(total.rest)
end

function _exact_rational(total::_ExactProductSum)
    first_limb, last_limb = findfirst(!iszero, total.limbs), findlast(!iszero, total.limbs)
    (first_limb === nothing || last_limb === nothing) && return zero(Rational{BigInt})
    integer, digit = BigInt(0), BigInt(0)
    for k = last_limb:-1:first_limb
        Base.GMP.MPZ.mul_2exp!(integer, 32)
        Base.GMP.MPZ.add!(integer, _set_int64!(digit, total.limbs[k]))
    end
    return _exact_rational(_DyadicSum(integer, 32 * (first_limb - 1) - _PRODUCT_SUM_ORIGIN))
end

# Exact dot product of two arrays, or of matching tuples of arrays.
function _exact_array_dot(a, b)
    total = zero(Rational{BigInt})
    for i in eachindex(a, b)
        total += _exact_rational(a[i]) * _exact_rational(b[i])
    end
    return total
end
function _exact_array_dot(a::AbstractArray{<:_IEEEFloat}, b::AbstractArray{<:_IEEEFloat})
    total = _ExactProductSum()
    for i in eachindex(a, b)
        _add_product!(total, a[i], b[i])
    end
    return _exact_rational(total)
end
_exact_array_dot(a::Tuple, b::Tuple) = sum(map(_exact_array_dot, a, b))

# Exact sums of weight*v^2 over all components and of weight*v for each one.
# Markers of zero weight contribute nothing, whatever their velocity.
function _weighted_speed_square_sum(weight, v)
    total = zero(Rational{BigInt})
    for p in eachindex(weight)
        iszero(weight[p]) && continue
        total += _exact_rational(weight[p]) * sum(c -> _exact_rational(c[p])^2, v)
    end
    return total
end
function _weighted_velocity_sum(weight, v)
    return map(v) do component
        total = zero(Rational{BigInt})
        for p in eachindex(weight)
            iszero(weight[p]) && continue
            total += _exact_rational(weight[p]) * _exact_rational(component[p])
        end
        total
    end
end

# Finite IEEE values use fixed storage. Others keep the rational sums above.
_finite_markers(weight, v) = all(isfinite, weight) && all(c -> all(isfinite, c), v)
function _weighted_speed_square_sum(
    weight::AbstractVector{T},
    v::NTuple{3,AbstractVector{T}},
) where {T<:_IEEEFloat}
    _finite_markers(weight, v) ||
        return invoke(_weighted_speed_square_sum, Tuple{Any,Any}, weight, v)
    total = _ExactTripleSum()
    for component in v, p in eachindex(weight)
        _add_product!(total, weight[p], component[p], component[p])
    end
    return _exact_rational(total)
end
function _weighted_velocity_sum(
    weight::AbstractVector{T},
    v::NTuple{3,AbstractVector{T}},
) where {T<:_IEEEFloat}
    _finite_markers(weight, v) || return invoke(_weighted_velocity_sum, Tuple{Any,Any}, weight, v)
    return map(component -> _exact_array_dot(weight, component), v)
end

# Exact totals use bounded integer accumulation when the represented exponents
# permit it; the wider path retains every finite stored operand.
function _exact_float_sum(values::AbstractArray{T}) where {T<:Union{Float16,Float32,Float64}}
    Q = Rational{BigInt}
    isempty(values) && return Q(0)
    # A flushing mode can equate distinct stored values to zero, including
    # during conversion to a rational. The dot product with one retains their bits.
    if Base.get_zero_subnormals()
        total = _ExactProductSum()
        for value in values
            _add_product!(total, value, one(T))
        end
        return _exact_rational(total)
    end
    reference = first(values)
    isfinite(reference) || throw(ArgumentError("exact dyadic sum requires finite values"))
    minimum_exponent = iszero(reference) ? typemax(Int) : last(frexp(reference))
    maximum_exponent = iszero(reference) ? typemin(Int) : minimum_exponent
    all_equal = true
    for value in values
        if value != reference
            all_equal = false
            isfinite(value) || throw(ArgumentError("exact dyadic sum requires finite values"))
            if !iszero(value)
                _, e = frexp(value)
                minimum_exponent = min(minimum_exponent, e)
                maximum_exponent = max(maximum_exponent, e)
            end
        end
    end
    if all_equal
        return length(values) == 1 ? Q(reference) : Q(reference) * length(values)
    end
    minimum_exponent == typemax(Int) && return Q(0)
    p = precision(T)
    # n < 2^ndigits(n), so this bounds every absolute partial sum strictly
    # below 2^127 in the selected quantum, including arbitrary sign order.
    if p + maximum_exponent - minimum_exponent + ndigits(length(values); base = 2) > 127
        return _exact_repeated_float_sum(values)
    end
    # Every supported significand fits exactly in Float64 after scaling by 2^p.
    significand_scale = Float64(UInt64(1) << p)
    total = zero(Int128)
    for value in values
        if !iszero(value)
            # Widening to Float64 is exact for every supported T, so frexp of
            # the widened value has the same signed fraction and exponent as
            # frexp(value). The fraction has at most p significant bits, so
            # fraction * 2^p is an exact integer below 2^53 in Float64.
            fraction, e = frexp(Float64(value))
            significand = Int128(fraction * significand_scale)
            total += significand << (e - minimum_exponent)
        end
    end
    quantum = minimum_exponent - p
    integer = BigInt(total)
    return quantum >= 0 ? Q(integer << quantum) : integer // (BigInt(1) << -quantum)
end

function _exact_repeated_float_sum(values)
    Q = Rational{BigInt}
    total = Q(0)
    previous = zero(eltype(values))
    count = 0
    for value in values
        if count > 0 && value != previous
            total += count == 1 ? Q(previous) : Q(previous) * count
            count = 0
        end
        previous = value
        count += 1
    end
    count > 0 && (total += count == 1 ? Q(previous) : Q(previous) * count)
    return total
end
