# Positive Float32 magnitude in units of 2^(exponent-150). The
# nonzero significand is normalized even for subnormal inputs.
@inline function _metal_significand(bits)
    power = (bits >> 23) % Int32
    significand = bits & 0x007fffff
    if iszero(power)
        power = Int32(1)
        while significand < 0x00800000
            significand <<= 1
            power -= Int32(1)
        end
    else
        significand |= 0x00800000
    end
    return significand, power
end

# Remainders of binary division retain all bits in Float32. Their
# magnitude bits give the exact order even if the GPU flushes subnormals.
@inline function _metal_remainder_bits(a, h)
    iszero(a) && return UInt32(0)
    while a < 0x00800000 && h > Int32(1)
        a <<= 1
        h -= Int32(1)
    end
    return h < Int32(1) ? a >> (Int32(1) - h) : a + (((h - Int32(1)) % UInt32) << 23)
end

# Reduce before dividing by dx. The position can be arbitrarily far
# outside the primary box. Every intermediate significand fits 25 bits.
@inline function _metal_image_bits(bits, period)
    bits < period && return bits
    a, e = _metal_significand(bits)
    b, h = _metal_significand(period)
    while e > h
        a >= b && (a -= b)
        a <<= 1
        e -= Int32(1)
    end
    a >= b && (a -= b)
    return _metal_remainder_bits(a, h)
end

# Quotient and exact remainder of 2x divided by dx. Shifting the
# exponent also covers positions for which doubling x would overflow.
# The host bounds L/dx below 2^32, so the quotient fits a wide Int.
@inline function _metal_half_cells(bits, spacing)
    a, e = _metal_significand(bits)
    b, h = _metal_significand(spacing)
    e += Int32(1)
    q = 0
    while e >= h
        take = a >= b
        q = (q << 1) + Int(take)
        take && (a -= b)
        e == h && break
        a <<= 1
        e -= Int32(1)
    end
    return q, _metal_remainder_bits(a, e)
end

# Nearest node with upward ties is (floor(2x/dx)+1) >> 1. For the
# image L-r, subtract the half-cell counts and borrow one when the
# remainder of 2L is smaller. Neither L-r nor x/dx is rounded.
@inline function _metal_ngp_node(x::Float32, L::Float32, dx::Float32)
    raw = reinterpret(UInt32, x)
    period = reinterpret(UInt32, L)
    spacing = reinterpret(UInt32, dx)
    bits = _metal_image_bits(raw & 0x7fffffff, period)
    iszero(bits) && return UInt32(0)
    q, r = _metal_half_cells(bits, spacing)
    if raw >= 0x80000000
        whole, tail = _metal_half_cells(period, spacing)
        q = whole - q - Int(tail < r)
    end
    return ((q + 1) >> 1) % UInt32
end

# At a translated seam the signed displacement can be small and
# negative. Form the smaller CIC weight before subtracting from one.
@inline function _metal_spline_coordinate(x, L, dx, origin)
    bits = _metal_image_bits(reinterpret(UInt32, x) & 0x7fffffff, reinterpret(UInt32, L))
    value = reinterpret(Float32, bits)
    if signbit(x) && !iszero(bits)
        primary = L - value
        value = reinterpret(UInt32, L - primary) == bits ? primary : origin - value
    end
    # A CIC weight that vanishes on division can still contribute a normal
    # amount when multiplied by a large field or marker value.
    s = value / dx
    exact_zero = iszero(reinterpret(UInt32, value) & 0x7fffffff)
    return s, exact_zero || !iszero(reinterpret(UInt32, s) & 0x7fffffff)
end
