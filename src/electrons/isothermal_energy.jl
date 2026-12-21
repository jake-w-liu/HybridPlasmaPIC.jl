# Complete and bounded reductions for the isothermal free-energy diagnostic.


function _isothermal_add_log!(
    terms::Dict{UInt64,Rational{BigInt}},
    base::BigInt,
    coefficient::Rational{BigInt},
)
    base >= 1 || throw(ArgumentError("logarithm base must be a positive integer"))
    (base == 1 || iszero(coefficient)) && return terms
    # A Float32/64 density's odd significand has at most 53 bits.
    key = UInt64(base)
    value = get(terms, key, zero(Rational{BigInt})) + coefficient
    if iszero(value)
        delete!(terms, key)
    else
        terms[key] = value
    end
    return terms
end

# Integers with lower <= 2^bits * log(base) <= upper, one apart unless the base is one.
# The working precision holds the whole base and every multiple of 2^-bits near the
# logarithm, and MPFR rounds it down once. The lower integer is therefore the exact floor.
# MPFR is called with explicit precision and rounding, so no scoped setting is made.
function _scaled_log_bounds(base::Integer, bits::Int)
    base >= 1 || throw(ArgumentError("logarithm base must be a positive integer"))
    bits > 0 || throw(ArgumentError("bound precision must be positive"))
    base == 1 && return BigInt(0), BigInt(0)
    size = ndigits(base; base = 2)
    working = max(size, Base.checked_add(bits, ndigits(size; base = 2)))
    down = Base.MPFR.MPFRRoundDown
    x = BigFloat(BigInt(base), down; precision = working)
    ccall(
        (:mpfr_log, Base.MPFR.libmpfr),
        Cint,
        (Ref{BigFloat}, Ref{BigFloat}, Base.MPFR.MPFRRoundingMode),
        x,
        x,
        down,
    )
    # Scaling by a power of two is exact, and the floor rounds down.
    ccall(
        (:mpfr_mul_2si, Base.MPFR.libmpfr),
        Cint,
        (Ref{BigFloat}, Ref{BigFloat}, Clong, Base.MPFR.MPFRRoundingMode),
        x,
        x,
        bits,
        down,
    )
    lower = BigInt()
    ccall(
        (:mpfr_get_z, Base.MPFR.libmpfr),
        Cint,
        (Ref{BigInt}, Ref{BigFloat}, Base.MPFR.MPFRRoundingMode),
        lower,
        x,
        down,
    )
    return lower, lower + 1
end

function _isothermal_finish_log_energy(
    ::Type{T},
    terms::Dict{UInt64,Rational{BigInt}},
    offset::Rational{BigInt} = zero(Rational{BigInt}),
) where {T<:Union{Float32,Float64}}
    isempty(terms) && return _from_exact(T, offset)
    # All odd-base coefficients share the sign of Te * volume. Clearing their
    # rational denominators gives an odd integer product on one side of any
    # putative zero identity and a power of two on the other. A nonempty odd
    # part therefore cannot cancel; a pure log(2) part is zero only if empty.
    # A nonzero rational logarithm sum is not rational. A rational offset
    # therefore cannot create an undecidable rational rounding boundary; this
    # states no practical iteration or resource bound.
    odd_sign = 0
    for (base, coefficient) in terms
        base > 1 && !iszero(coefficient) ||
            throw(ArgumentError("logarithm terms must have nonunit bases and nonzero coefficients"))
        base == 2 && continue
        isodd(base) || throw(ArgumentError("density logarithm bases must be odd or two"))
        current_sign = coefficient > 0 ? 1 : -1
        odd_sign == 0 ||
            odd_sign == current_sign ||
            throw(ArgumentError("odd density logarithms must share a coefficient sign"))
        odd_sign = current_sign
    end
    bits = precision(T) + 16
    while true
        lower, upper = _isothermal_log_bounds(terms, bits)
        lower += offset
        upper += offset
        lo, hi = _from_exact(T, lower), _from_exact(T, upper)
        isequal(lo, hi) && return lo
        bits = Base.checked_mul(bits, 2)
    end
end

# Rational enclosure of sum(coefficient * log(base)), at most
# sum(abs(coefficient)) / 2^(bits + 8) wide. `logs`, if given, keeps the bounds of each
# base that fits 64 bits at this `bits` for later calls.
function _isothermal_log_bounds(
    terms::AbstractDict{<:Integer,Rational{BigInt}},
    bits::Int,
    logs::Union{Nothing,Dict{UInt64,NTuple{2,BigInt}}} = nothing,
)
    none = zero(Rational{BigInt})
    return _isothermal_signed_log_bounds(((b, c, none) for (b, c) in terms), bits, logs)
end

# The same enclosure of sum((added - removed) * log(base)) over items with distinct
# bases. Any common multiple of the denominators gives the same rational bounds, and
# integer products and sums are formed in place. Each coefficient difference is an
# integer there, so equal coefficients cancel exactly and need no logarithm.
function _isothermal_signed_log_bounds(items, bits::Int, logs)
    mpz = Base.GMP.MPZ
    scale = Base.checked_add(bits, 8)
    common = BigInt(1)
    for (_, added, removed) in items
        mpz.lcm!(common, denominator(added))
        mpz.lcm!(common, denominator(removed))
    end
    lower, upper, weight, part, product = BigInt(0), BigInt(0), BigInt(), BigInt(), BigInt()
    for (base, added, removed) in items
        mpz.tdiv_q!(weight, common, denominator(added))
        mpz.mul!(weight, numerator(added))
        mpz.tdiv_q!(part, common, denominator(removed))
        mpz.sub!(weight, mpz.mul!(part, numerator(removed)))
        iszero(weight) && continue
        lo, hi = if logs === nothing || base > typemax(UInt64)
            _scaled_log_bounds(base, scale)
        else
            get!(() -> _scaled_log_bounds(base, scale), logs, UInt64(base))
        end
        positive = weight > 0
        mpz.add!(lower, mpz.mul!(product, weight, positive ? lo : hi))
        mpz.add!(upper, mpz.mul!(product, weight, positive ? hi : lo))
    end
    mpz.mul_2exp!(common, scale)
    return lower // common, upper // common
end

function _isothermal_exact_energy(
    n::AbstractArray{T},
    temperature::C,
    dx,
    offset::Rational{BigInt} = zero(Rational{BigInt}),
) where {T<:Union{Float32,Float64},C<:Union{Float32,Float64,Rational{BigInt}}}
    return _isothermal_finish_log_energy(T, _isothermal_log_terms(n, temperature, dx), offset)
end

# The coefficient includes the density and the caller's actual quadrature.
function _isothermal_add_density_terms!(terms, density::Rational{BigInt}, coefficient)
    density > 0 || throw(ArgumentError("density logarithms require positive represented density"))
    odd = numerator(density)
    exponent = -(ndigits(denominator(density); base = 2) - 1)
    while iseven(odd)
        odd >>= 1
        exponent += 1
    end
    _isothermal_add_log!(terms, BigInt(2), coefficient * exponent)
    _isothermal_add_log!(terms, odd, coefficient)
    return terms
end

function _isothermal_log_terms(
    n::AbstractArray{T},
    temperature::C,
    dx,
) where {T<:Union{Float32,Float64},C<:Union{Float32,Float64,Rational{BigInt}}}
    all(isfinite, n) && isfinite(temperature) && all(isfinite, dx) ||
        throw(ArgumentError("the complete isothermal evaluator requires finite inputs"))
    multiplier = Rational{BigInt}(temperature) * prod(Rational{BigInt}, dx)
    iszero(multiplier) && return Dict{UInt64,Rational{BigInt}}()
    # Count stored densities before exact coefficient work. The counts are
    # integers, so this grouping preserves the complete logarithmic expression.
    counts = Dict{T,Int}()
    for value in n
        value > zero(T) && value != one(T) || continue
        counts[value] = Base.checked_add(get(counts, value, 0), 1)
    end
    terms = Dict{UInt64,Rational{BigInt}}()
    for (value, count) in counts
        density = Rational{BigInt}(value)
        coefficient = density * multiplier * count
        _isothermal_add_density_terms!(terms, density, coefficient)
    end
    return terms
end




_isothermal_ceil_log2(x::Integer) = 128 - leading_zeros(Int128(x) - 1)

function _isothermal_statistics(n::AbstractArray{T}) where {T<:Union{Float32,Float64}}
    p = precision(T)
    scale = Int128(1) << p
    scale_float = ldexp(one(T), p)
    delta = maximum_delta = Int128(0)
    active = 0
    for value in n
        isfinite(value) || return nothing
        value > zero(T) || continue
        abs(value - one(T)) <= ldexp(one(T), -8) || return nothing
        d = Int128(Int64(value * scale_float)) - scale
        delta += d
        maximum_delta = max(maximum_delta, abs(d))
        active += !iszero(d)
    end
    q = iszero(maximum_delta) ? 0 : _isothermal_ceil_log2(maximum_delta)
    cap = iszero(active) ? 124 : min(124 - q, 124 - _isothermal_ceil_log2(active))
    return (; p, scale, delta, maximum_delta, active, q, cap)
end

function _isothermal_coefficient_bounds(k::Int, exponent::Int, bits::Int)
    power = bits + exponent * (k - 2)
    if power < 0
        lo, hi = Int128(0), Int128(1)
    else
        numerator = Int128(1) << power
        denominator = k * (k - 1)
        lo, remainder = divrem(numerator, denominator)
        hi = lo + !iszero(remainder)
    end
    return iseven(k) ? (lo, hi) : (-hi, -lo)
end

@inline function _isothermal_multiply_y(
    lo::I,
    hi::I,
    d::I,
    q::Int,
    mask::I,
) where {I<:Union{Int64,Int128}}
    a, b = d >= 0 ? (lo * d, hi * d) : (hi * d, lo * d)
    lower = a >> q
    upper = (b >> q) + !iszero(b & mask)
    return lower, upper
end

# These are the two storage widths selected by the bounded polynomial owner.
# Generate both concrete methods from one arithmetic body so integer pairs
# retain their common width throughout Horner evaluation.
for I in (Int64, Int128)
    @eval function _isothermal_scaled_polynomial_storage(
        n::AbstractArray{T},
        state,
        bits::Int,
        ::Val{K},
        ::Type{$I},
    ) where {T,K}
        exponent = state.q - state.p
        # Each coefficient is constructed at this exact storage width.
        # Keep that tuple contract when an abstract degree erases ntuple shape.
        coefficients = ntuple(Val(K - 1)) do i
            lo, hi = _isothermal_coefficient_bounds(i + 1, exponent, bits)
            return $I(lo), $I(hi)
        end
        mask = ($I(1) << state.q) - 1
        scale = $I(state.scale)
        scale_float = T(state.scale)
        lower = upper = Int128(0)
        for value in n
            value > zero(T) || continue
            d = $I(Int64(value * scale_float)) - scale
            iszero(d) && continue
            lo, hi = coefficients[K-1]::Tuple{$I,$I}
            for k = (K-1):-1:2
                lo, hi = _isothermal_multiply_y(lo, hi, d, state.q, mask)
                c = coefficients[k-1]::Tuple{$I,$I}
                lo += c[1]
                hi += c[2]
            end
            lo, hi = _isothermal_multiply_y(lo, hi, d, state.q, mask)
            lo, hi = _isothermal_multiply_y(lo, hi, d, state.q, mask)
            lower += lo
            upper += hi
        end
        return lower, upper
    end
end

function _isothermal_scaled_polynomial(n, state, bits, degree)
    # The coefficient absolute sum is <1; three sign/carry bits cover each
    # product and outward-rounding increment. Whole-grid totals remain Int128.
    if bits + state.q <= 60
        return _isothermal_scaled_polynomial_storage(n, state, bits, degree, Int64)
    end
    return _isothermal_scaled_polynomial_storage(n, state, bits, degree, Int128)
end

@inline _isothermal_bitwidth(x::Int128) = 128 - leading_zeros(_exact_int128_magnitude(x))

# Return floor/ceil(x / 2^shift). Callers bound left shifts before reaching here.
@inline function _isothermal_outward_shift(x::Int128, shift::Int)
    shift <= 0 && return (x << -shift, x << -shift)
    shift >= 128 && return (Int128(x < 0 ? -1 : 0), Int128(x > 0 ? 1 : 0))
    mask = (UInt128(1) << shift) - 1
    lo = x >> shift
    return lo, lo + !iszero(unsigned(x) & mask)
end

function _isothermal_add_dyadic(a, b)
    iszero(a[1]) && iszero(a[2]) && return b
    iszero(b[1]) && iszero(b[2]) && return a
    abits = max(_isothermal_bitwidth(a[1]), _isothermal_bitwidth(a[2]))
    bbits = max(_isothermal_bitwidth(b[1]), _isothermal_bitwidth(b[2]))
    # Both aligned magnitudes fit within 122 bits before outward rounding;
    # adding the rounded endpoints therefore remains below the signed limit.
    exponent = max(min(a[3], b[3]), max(a[3] + abits, b[3] + bbits) - 122)
    alo, _ = _isothermal_outward_shift(a[1], exponent - a[3])
    _, ahi = _isothermal_outward_shift(a[2], exponent - a[3])
    blo, _ = _isothermal_outward_shift(b[1], exponent - b[3])
    _, bhi = _isothermal_outward_shift(b[2], exponent - b[3])
    return alo + blo, ahi + bhi, exponent
end

function _isothermal_multiply_dyadic(a, factor::T) where {T<:Union{Float32,Float64}}
    iszero(factor) && return (Int128(0), Int128(0), 0)
    fraction, exponent = frexp(factor)
    integer = Int128(ldexp(fraction, precision(T)))
    exponent -= precision(T)
    zeros = trailing_zeros(integer)
    integer >>= zeros
    exponent += zeros
    # An outward ceil can add one bit. The product then needs at most 123 bits.
    shift = max(
        0,
        max(_isothermal_bitwidth(a[1]), _isothermal_bitwidth(a[2])) +
        _isothermal_bitwidth(integer) - 122,
    )
    lo, _ = _isothermal_outward_shift(a[1], shift)
    _, hi = _isothermal_outward_shift(a[2], shift)
    lower, upper = integer > 0 ? (lo * integer, hi * integer) : (hi * integer, lo * integer)
    return lower, upper, a[3] + shift + exponent
end

function _isothermal_tail_units(active::Int, r::Int, bits::Int, ::Val{K}) where {K}
    # ceil(active * 2^(bits-r*(K-2)) / (K*(K+1)*(2^r-1))).
    iszero(active) && return Int128(0)
    numerator = Int128(active)
    denominator = Int128(K * (K + 1)) * ((Int128(1) << r) - 1)
    power = bits - r * (K - 2)
    if power >= 0
        numerator <<= power
    else
        # A denominator this wide exceeds active (an Int), so the positive ceil is one.
        _isothermal_bitwidth(denominator) - power > 126 && return Int128(1)
        denominator <<= -power
    end
    whole, rest = divrem(numerator, denominator)
    return whole + !iszero(rest)
end

function _isothermal_complete_dyadic(
    n::AbstractArray{T},
    temperature,
    dx,
    state,
    bits,
    degree,
) where {T}
    @assert 40 <= bits <= state.cap
    lower, upper = _isothermal_scaled_polynomial(n, state, bits, degree)
    r = state.p - state.q
    tail = _isothermal_tail_units(state.active, r, bits, degree)
    entropy = (lower - tail, upper + tail, -2r - bits)
    bounds = _isothermal_add_dyadic((state.delta, state.delta, -state.p), entropy)
    bounds = _isothermal_multiply_dyadic(bounds, temperature)
    for spacing in dx
        bounds = _isothermal_multiply_dyadic(bounds, spacing)
    end
    return bounds
end

function _isothermal_nearunit_energy(
    n::AbstractArray{T},
    temperature::C,
    dx,
    state,
    reference::R = one(T),
) where {T<:Union{Float32,Float64},C<:Union{Float32,Float64},R<:Union{Float32,Float64}}
    (iszero(state.active) || iszero(temperature) || any(iszero, dx)) && return zero(T)
    # Cancel an exact unit coefficient before bounded multiplication can widen it.
    if temperature == reference
        temperature = one(C)
        reference = one(R)
    end
    bits = precision(T) + 16
    bits <= state.cap || return nothing
    if T === Float64
        # The same complete tail certificate permits a cheaper first pass.
        lower, upper, exponent =
            _isothermal_complete_dyadic(n, temperature, dx, state, bits, Val(8))
        lo, hi = _isothermal_round_ratio(T, lower, exponent, reference),
        _isothermal_round_ratio(T, upper, exponent, reference)
        isequal(lo, hi) && return lo
    end
    degree = Val(T === Float32 ? 8 : 12)
    while true
        lower, upper, exponent =
            _isothermal_complete_dyadic(n, temperature, dx, state, bits, degree)
        lo, hi = _isothermal_round_ratio(T, lower, exponent, reference),
        _isothermal_round_ratio(T, upper, exponent, reference)
        isequal(lo, hi) && return lo
        bits == state.cap && return nothing
        bits = min(bits + 8, state.cap)
    end
end



function _isothermal_direct_logarithm_bounds(x::T) where {T<:Union{Float32,Float64}}
    invalid = (false, T(NaN), T(NaN))
    isfinite(x) && x > zero(T) || return invalid
    x == one(T) && return true, zero(T), zero(T)
    numerator_lo = prevfloat(x - one(T))
    numerator_hi = nextfloat(x - one(T))
    denominator_lo = prevfloat(x + one(T))
    denominator_hi = nextfloat(x + one(T))
    denominator_lo > zero(T) &&
        isfinite(numerator_lo) &&
        isfinite(numerator_hi) &&
        isfinite(denominator_hi) || return invalid
    zlo = prevfloat(numerator_lo / (numerator_lo >= 0 ? denominator_hi : denominator_lo))
    zhi = nextfloat(numerator_hi / (numerator_hi >= 0 ? denominator_lo : denominator_hi))
    -one(T) < zlo <= zhi < one(T) || return invalid
    if zlo >= zero(T)
        lo = prevfloat(T(2) * zlo)
    else
        denominator = prevfloat(one(T) - nextfloat(zlo * zlo))
        denominator > zero(T) || return invalid
        lo = prevfloat(prevfloat(T(2) * zlo) / denominator)
    end
    if zhi <= zero(T)
        hi = nextfloat(T(2) * zhi)
    else
        denominator = prevfloat(one(T) - nextfloat(zhi * zhi))
        denominator > zero(T) || return invalid
        hi = nextfloat(nextfloat(T(2) * zhi) / denominator)
    end
    return isfinite(lo) && isfinite(hi), lo, hi
end

function _isothermal_logarithm_bounds(x::T) where {T<:Union{Float32,Float64}}
    isfinite(x) && x > zero(T) || return false, T(NaN), T(NaN)
    T(0.5) <= x <= T(2) && return _isothermal_direct_logarithm_bounds(x)
    fraction, exponent = frexp(x)
    mantissa = T(2) * fraction
    exponent -= 1
    good, lower, upper = _isothermal_direct_logarithm_bounds(mantissa)
    logtwo_good, logtwo_lower, logtwo_upper = _isothermal_direct_logarithm_bounds(T(2))
    good && logtwo_good || return false, T(NaN), T(NaN)
    # frexp is exact; the integer exponent fits exactly in Float32/64.
    scaled, elo, ehi = _isothermal_scale_bounds(logtwo_lower, logtwo_upper, T(exponent))
    scaled || return false, T(NaN), T(NaN)
    lo, hi = prevfloat(lower + elo), nextfloat(upper + ehi)
    return isfinite(lo) && isfinite(hi), lo, hi
end

function _isothermal_scale_bounds(lo::T, hi::T, factor) where {T}
    converted = T(factor)
    if converted == factor
        flo = fhi = converted
    else
        flo, fhi = prevfloat(converted), nextfloat(converted)
    end
    isfinite(flo) && isfinite(fhi) || return false, T(NaN), T(NaN)
    a, b, c, d = lo * flo, lo * fhi, hi * flo, hi * fhi
    lower = prevfloat(min(a, b, c, d))
    upper = nextfloat(max(a, b, c, d))
    return isfinite(lower) && isfinite(upper), lower, upper
end

function _isothermal_legacy_energy(n::AbstractArray{T}, temperature, dx) where {T}
    total = zero(T)
    for density in n
        density > zero(T) || continue
        pressure = T(temperature * density)
        total += pressure * log(density)
    end
    return total * prod(dx)
end

function _isothermal_general_probe_with_reuse(
    n::AbstractArray{T},
    temperature::C,
    dx::NTuple{D,T},
    ::Val{Reuse},
    reference::R = one(T),
) where {T<:Union{Float32,Float64},C<:Union{Float32,Float64},R<:Union{Float32,Float64},D,Reuse}
    total = correction = lower = upper = 0.0
    finite = isfinite(temperature) && all(isfinite, dx)
    operations = valid = true
    active = false
    te = Float64(temperature)
    previous_density = zero(T)
    term = term_lower = term_upper = 0.0
    term_normal = term_bounded = false
    for density in n
        finite &= isfinite(density)
        density > zero(T) || continue
        density == one(T) && continue
        iszero(temperature) && continue
        active = true
        # Reuse the per-density work across consecutive active equal values.
        # Accumulation, outward bounds and all input checks still run per cell.
        if !Reuse || density != previous_density
            previous_density = density
            value = Float64(density)
            pressure = te * value
            logarithm = log(value)
            term = pressure * logarithm
            term_normal =
                _kinetic_normal_product(te, value, pressure) &&
                _kinetic_normal_product(pressure, logarithm, term)
            term_bounded = false
            if valid
                good, lo, hi = _isothermal_logarithm_bounds(value)
                if good && isfinite(pressure)
                    plo, phi = prevfloat(pressure), nextfloat(pressure)
                    a, b, c, d = plo * lo, plo * hi, phi * lo, phi * hi
                    term_lower = prevfloat(min(a, b, c, d))
                    term_upper = nextfloat(max(a, b, c, d))
                    term_bounded = true
                end
            end
        end
        total, correction = _amr_compensated_add(total, correction, term)
        operations &= term_normal && isfinite(total) && isfinite(correction)
        if valid
            if term_bounded
                lower = prevfloat(lower + term_lower)
                upper = nextfloat(upper + term_upper)
                valid &= isfinite(lower) && isfinite(upper)
            else
                valid = false
            end
        end
    end
    if !finite
        return (;
            value = _isothermal_legacy_energy(n, temperature, dx),
            certified = false,
            finite,
            lower = NaN,
            upper = NaN,
        )
    end
    if !active
        return (; value = zero(T), certified = true, finite, lower = 0.0, upper = 0.0)
    end
    volume = 1.0
    for spacing in dx
        updated = volume * Float64(spacing)
        operations &= _kinetic_normal_product(volume, Float64(spacing), updated)
        volume = updated
        if valid
            valid, lower, upper = _isothermal_scale_bounds(lower, upper, spacing)
        end
    end
    reduced = total + correction
    product = reduced * volume
    operations &= isfinite(reduced) && _kinetic_normal_product(reduced, volume, product)
    if reference != one(R)
        product /= Float64(reference)
        operations &= isfinite(product) && abs(product) >= floatmin(Float64)
        if valid
            lower = prevfloat(lower / Float64(reference))
            upper = nextfloat(upper / Float64(reference))
            valid &= isfinite(lower) && isfinite(upper)
        end
    end
    result = T(product)
    certified =
        valid &&
        operations &&
        isfinite(result) &&
        lower <= Float64(result) <= upper &&
        -Float64(floatmax(T)) <= lower <= upper <= Float64(floatmax(T)) &&
        (lower >= Float64(floatmin(T)) || upper <= -Float64(floatmin(T)))
    return (; value = result, certified, finite, lower, upper)
end

function _isothermal_repeated_active_runs(n::AbstractArray{T}) where {T}
    previous = zero(T)
    started = duplicated = false
    for density in n
        density > zero(T) || continue
        density == one(T) && continue
        if !started
            previous = density
            started = true
        elseif density == previous
            duplicated = true
        else
            duplicated || return false
            previous = density
            duplicated = false
        end
    end
    # Requiring a duplicate in every run guarantees at least as many reuse
    # hits as misses. A singleton ends this scan immediately.
    return started && duplicated
end

function _isothermal_general_probe(
    n::AbstractArray{T},
    temperature::C,
    dx::NTuple{D,T},
    reference::R = one(T),
) where {T<:Union{Float32,Float64},C<:Union{Float32,Float64},R<:Union{Float32,Float64},D}
    if !iszero(temperature) && _isothermal_repeated_active_runs(n)
        return _isothermal_general_probe_with_reuse(n, temperature, dx, Val(true), reference)
    end
    return _isothermal_general_probe_with_reuse(n, temperature, dx, Val(false), reference)
end

function _isothermal_general_energy(n, temperature, dx, requested::Val = Val(false))
    state = _isothermal_general_probe(n, temperature, dx)
    state.certified && return _energy_result(state.value, state.lower, state.upper, requested)
    !state.finite && return _energy_unknown(state.value, requested)
    return _energy_rounded(_isothermal_exact_energy(n, temperature, dx), requested)
end

function _isothermal_energy(
    n::AbstractArray{T},
    temperature::C,
    dx::NTuple{D,T},
    requested::Val{State} = Val(false),
) where {T<:Union{Float32,Float64},C<:Union{Float32,Float64},D,State}
    if isfinite(temperature) && all(isfinite, dx)
        state = _isothermal_statistics(n)
        if state !== nothing
            value = _isothermal_nearunit_energy(n, temperature, dx, state)
            value === nothing && (value = _isothermal_exact_energy(n, temperature, dx))
            State || return value
            (iszero(state.active) || iszero(temperature) || any(iszero, dx)) &&
                return _energy_zero(value, requested)
            return _energy_rounded(value, requested)
        end
    end
    return _isothermal_general_energy(n, temperature, dx, requested)
end

function _isothermal_round_ratio(
    ::Type{T},
    value::Int128,
    exponent::Int,
    reference::R,
) where {T<:Union{Float32,Float64},R<:Union{Float32,Float64}}
    reference == one(R) && return _from_exact(T, value, exponent)
    isfinite(reference) && reference > 0 ||
        throw(ArgumentError("complete logarithmic reference must be positive and finite"))
    fraction, e = frexp(reference)
    denominator = UInt64(ldexp(fraction, precision(R)))
    return _from_exact(T, value, denominator, Base.checked_sub(exponent, e - precision(R)))
end


# Fixed-point logarithms retain 112 fractional bits while leaving exponent
# headroom for every finite Float32/64 value. Unresolved rounding still uses
# the existing exact logarithmic evaluator. No global precision state is used.
const _ISOTHERMAL_FIXED_FRACTION_BITS = 112
const _ISOTHERMAL_FIXED_SCALE = UInt128(1) << _ISOTHERMAL_FIXED_FRACTION_BITS
const _ISOTHERMAL_FIXED_MASK = _ISOTHERMAL_FIXED_SCALE - 1
const _ISOTHERMAL_FIXED_LIMB_MASK = UInt128(typemax(UInt64))

function _isothermal_fixed_wide_product(a::UInt128, b::UInt128)
    al, ah = a & _ISOTHERMAL_FIXED_LIMB_MASK, a >> 64
    bl, bh = b & _ISOTHERMAL_FIXED_LIMB_MASK, b >> 64
    low = al * bl
    cross1 = al * bh
    cross2 = ah * bl
    high = ah * bh
    carry =
        (low >> 64) +
        (cross1 & _ISOTHERMAL_FIXED_LIMB_MASK) +
        (cross2 & _ISOTHERMAL_FIXED_LIMB_MASK)
    return (low & _ISOTHERMAL_FIXED_LIMB_MASK) | ((carry & _ISOTHERMAL_FIXED_LIMB_MASK) << 64),
    high + (cross1 >> 64) + (cross2 >> 64) + (carry >> 64)
end

# Inputs in [0, _ISOTHERMAL_FIXED_SCALE] make the shifted quotient fit in UInt128.
function _isothermal_fixed_multiply_bounds(a::UInt128, b::UInt128)
    low, high = _isothermal_fixed_wide_product(a, b)
    quotient =
        (high << (128 - _ISOTHERMAL_FIXED_FRACTION_BITS)) | (low >> _ISOTHERMAL_FIXED_FRACTION_BITS)
    return quotient, quotient + !iszero(low & _ISOTHERMAL_FIXED_MASK)
end

function _isothermal_fixed_fraction_bounds(n::UInt64, d::UInt64)
    0 < d && n <= d ||
        throw(ArgumentError("fixed logarithm fraction requires 0 <= n <= d and d > 0"))
    q, r = divrem(UInt128(n) << 64, UInt128(d))
    tail, remainder = divrem(r << (_ISOTHERMAL_FIXED_FRACTION_BITS - 64), UInt128(d))
    lower = (q << (_ISOTHERMAL_FIXED_FRACTION_BITS - 64)) + tail
    return lower, lower + !iszero(remainder)
end

function _isothermal_fixed_logarithm_ratio(n::UInt64, d::UInt64)
    0 < d && n <= div(d, 3) ||
        throw(ArgumentError("fixed logarithm requires an atanh argument in [0,1/3]"))
    iszero(n) && return (Int128(0), Int128(0))
    zl, zu = _isothermal_fixed_fraction_bounds(n, d)
    square_lower = first(_isothermal_fixed_multiply_bounds(zl, zl))
    square_upper = last(_isothermal_fixed_multiply_bounds(zu, zu))
    power_lower, power_upper = zl, zu
    lower = upper = UInt128(0)
    # For z<=1/3 the tail after 34 terms is below 2^-112:
    # 9*2^112 <4*69*3^69. The independent test proves this integer inequality.
    for k = 0:33
        denominator = UInt128(2k + 1)
        lower += div(2power_lower, denominator)
        q, r = divrem(2power_upper, denominator)
        upper += q + !iszero(r)
        if k < 33
            power_lower = first(_isothermal_fixed_multiply_bounds(power_lower, square_lower))
            power_upper = last(_isothermal_fixed_multiply_bounds(power_upper, square_upper))
        end
    end
    return Int128(lower), Int128(upper + 1)
end

function _isothermal_fixed_logarithm_bounds(x::T, logtwo) where {T<:Union{Float32,Float64}}
    isfinite(x) && x > 0 || throw(ArgumentError("fixed logarithm requires a finite positive value"))
    fraction, exponent = frexp(x)
    integer = UInt64(ldexp(fraction, precision(T)))
    unit = UInt64(1) << (precision(T) - 1)
    lower, upper = _isothermal_fixed_logarithm_ratio(integer - unit, integer + unit)
    exponent -= 1
    if exponent >= 0
        lower += exponent * logtwo[1]
        upper += exponent * logtwo[2]
    else
        lower += exponent * logtwo[2]
        upper += exponent * logtwo[1]
    end
    return lower, upper, -_ISOTHERMAL_FIXED_FRACTION_BITS
end

function _isothermal_fixed_probe(
    n::AbstractArray{T},
    temperature::C,
    dx::NTuple{D,T},
    reference::R = one(T),
) where {T<:Union{Float32,Float64},C<:Union{Float32,Float64},R<:Union{Float32,Float64},D}
    (T === Float32 || T === Float64) || return nothing
    all(isfinite, (temperature, reference)) && reference > 0 && all(isfinite, dx) || return nothing
    logtwo = _isothermal_fixed_logarithm_ratio(UInt64(1), UInt64(3))
    bounds = (Int128(0), Int128(0), 0)
    previous = zero(T)
    term = bounds
    have_previous = false
    for density in n
        isfinite(density) || return nothing
        density > 0 && density != one(T) || continue
        if !have_previous || density != previous
            term = _isothermal_multiply_dyadic(
                _isothermal_fixed_logarithm_bounds(density, logtwo),
                density,
            )
            previous = density
            have_previous = true
        end
        bounds = _isothermal_add_dyadic(bounds, term)
    end
    if temperature == reference
        temperature = one(C)
        reference = one(R)
    end
    bounds = _isothermal_multiply_dyadic(bounds, temperature)
    for spacing in dx
        bounds = _isothermal_multiply_dyadic(bounds, spacing)
    end
    lower, upper, exponent = bounds
    lo = _isothermal_round_ratio(T, lower, exponent, reference)
    hi = _isothermal_round_ratio(T, upper, exponent, reference)
    return isequal(lo, hi) ? lo : nothing
end
