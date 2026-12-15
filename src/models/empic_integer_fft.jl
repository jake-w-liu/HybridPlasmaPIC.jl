# Cold spectral recovery for finite EMPIC data. A banded native FFT prevents
# overflow, but its phase error can still swamp a transverse remainder when
# nearly longitudinal currents cancel. Keep both transforms on an integer
# lattice through the projection. No MPFR constants or process-wide caches.
const _EMInteger = Complex{BigInt}

# Machin's identity with an alternating series for atan(1/d). The scale is
# an integer power of two. Terms decrease geometrically to zero on this grid.
function _em_atan_reciprocal(scale::BigInt, d::Int)
    power = div(scale, d)
    total = power
    k = 3
    while !iszero(power)
        power = div(-power, d * d)
        total += div(power, k)
        k += 2
    end
    return total
end

@inline function _em_shift(z::_EMInteger, bits::Int)
    return complex(real(z) >> bits, imag(z) >> bits)
end

# One transform owns these two mutable integers. Only the full-width
# intermediate products use them. Each floor shift produces a fresh BigInt,
# so roots, saved inputs and earlier outputs may safely share limbs.
@inline function _em_shift_product(a::_EMInteger, b::_EMInteger, bits, scratch)
    mpz = Base.GMP.MPZ
    x, y = scratch
    mpz.mul!(x, real(a), real(b))
    mpz.mul!(y, imag(a), imag(b))
    mpz.sub!(x, y)
    re = mpz.fdiv_q_2exp(x, bits)
    mpz.mul!(x, real(a), imag(b))
    mpz.mul!(y, imag(a), real(b))
    mpz.add!(x, y)
    return complex(re, mpz.fdiv_q_2exp(x, bits))
end

# exp(-2πi/n). The real and imaginary Taylor series use the same recurrence.
function _em_principal_root(n::Int, bits::Int)
    unit = BigInt(1) << bits
    pi_scaled = 16 * _em_atan_reciprocal(unit, 5) - 4 * _em_atan_reciprocal(unit, 239)
    angle = div(2pi_scaled, n)
    square = (angle * angle) >> bits
    cosine, sine = unit, angle
    even, odd = unit, angle
    k = 2
    while !iszero(even) || !iszero(odd)
        even = -div(even * square, (k - 1) * k * unit)
        odd = -div(odd * square, (k + 1) * k * unit)
        cosine += even
        sine += odd
        k += 2
    end
    return complex(cosine, -sine)
end

# Form conjugate pairs together and set the Gaussian roots exactly. Carry
# extra bits for the series length and up to n rounded complex products.
function _em_integer_roots(n::Int, bits::Int)
    unit = BigInt(1) << bits
    roots = Vector{_EMInteger}(undef, n)
    roots[1] = complex(unit)
    iseven(n) && (roots[n÷2+1] = complex(-unit))
    n <= 2 && return roots
    extra = 16 + ndigits(n; base = 2) + ndigits(bits; base = 2)
    step = _em_principal_root(n, bits + extra)
    z = complex(unit << extra)
    for j = 1:((n-1)÷2)
        z = _em_shift(z * step, bits + extra)
        root = 4j == n ? complex(BigInt(0), -unit) : _em_shift(z, extra)
        roots[j+1] = root
        roots[n-j+1] = conj(root)
    end
    return roots
end

# In-place, unnormalized radix-two transform. The inverse is conjugated
# outside the butterflies so that both directions use identical root data.
function _em_integer_fft!(x, roots, bits, scratch)
    n = length(x)
    j = 0
    for i = 0:(n-2)
        if i < j
            x[i+1], x[j+1] = x[j+1], x[i+1]
        end
        bit = n >> 1
        while !iszero(j & bit)
            j ⊻= bit
            bit >>= 1
        end
        j ⊻= bit
    end
    half = 1
    while half < n
        step = 2half
        stride = n ÷ step
        for offset = 0:(half-1), i = (1+offset):step:n
            a, b = x[i], x[i+half]
            if iszero(b)
                x[i+half] = a
                continue
            end
            t = if iszero(offset)
                b
            elseif 2offset == half
                # The quarter-turn root is exactly -i on this lattice.
                complex(imag(b), -real(b))
            else
                _em_shift_product(b, roots[1+stride*offset], bits, scratch)
            end
            if iszero(a)
                x[i], x[i+half] = t, -t
                continue
            end
            x[i], x[i+half] = a + t, a - t
        end
        half = step
    end
    return x
end

# Bluestein converts a non-power-of-two line to a cyclic convolution. The
# padding length prevents wraparound over the requested n coefficients.
# Reuse the kernel spectrum and work line across the entire axis.
function _em_integer_plan(n, bits, scratch)
    if ispow2(n) || n < 8
        roots = _em_integer_roots(n, bits)
        return (; roots, chirp = _EMInteger[], kernel = _EMInteger[])
    end
    twice = Base.checked_mul(2, n)
    m = nextpow(2, twice - 1)
    roots = _em_integer_roots(m, bits)
    phases = _em_integer_roots(twice, bits)
    chirp = [phases[1+Int(mod(widemul(j, j), twice))] for j = 0:(n-1)]
    kernel = fill(zero(_EMInteger), m)
    kernel[1] = chirp[1]
    for j = 1:(n-1)
        kernel[j+1] = kernel[m-j+1] = conj(chirp[j+1])
    end
    _em_integer_fft!(kernel, roots, bits, scratch)
    return (; roots, chirp, kernel)
end

function _em_integer_line!(line, plan, bits, n, scratch)
    if isempty(plan.chirp)
        ispow2(n) && return _em_integer_fft!(line, plan.roots, bits, scratch)
        # Below eight points a direct sum takes fewer products than the
        # two padded transforms and has just one rounding per coefficient.
        for k = 0:(n-1)
            total = zero(_EMInteger)
            for j = 0:(n-1)
                iszero(line[j+1]) && continue
                total += line[j+1] * plan.roots[1+mod(j * k, n)]
            end
            line[n+k+1] = _em_shift(total, bits)
        end
        return copyto!(line, 1, line, n + 1, n)
    end
    # Accumulate each sample once. The zero-based even and odd sums give
    # DC and, for even n, Nyquist without a rounded convolution. The first
    # chirp is exactly one, so the first input needs no product.
    even, odd = line[1], zero(_EMInteger)
    for i = 2:n
        z = line[i]
        iszero(z) && continue
        if isodd(i)
            even += z
        else
            odd += z
        end
        line[i] = _em_shift_product(z, plan.chirp[i], bits, scratch)
    end
    fill!(view(line, (n+1):length(line)), zero(_EMInteger))
    _em_integer_fft!(line, plan.roots, bits, scratch)
    for i in eachindex(line)
        iszero(line[i]) && continue
        line[i] = conj(_em_shift_product(line[i], plan.kernel[i], bits, scratch))
    end
    _em_integer_fft!(line, plan.roots, bits, scratch)
    shift = bits + trailing_zeros(length(line))
    nyquist = iseven(n) ? n ÷ 2 + 1 : 0
    for i = 2:n
        (i == nyquist || iszero(line[i])) && continue
        line[i] = _em_shift_product(conj(line[i]), plan.chirp[i], shift, scratch)
    end
    line[1] = even + odd
    iseven(n) && (line[nyquist] = even - odd)
    return line
end

function _em_integer_axes!(data, bits)
    stride = 1
    scratch = (BigInt(), BigInt())
    previous = nothing
    for n in size(data)
        n == 1 && continue
        # Equal successive axes have the same precision and roots. Every
        # active line overwrites its input and clears any convolution tail.
        if previous === nothing || previous.n != n
            plan = _em_integer_plan(n, bits, scratch)
            width = !ispow2(n) && n < 8 ? 2n : length(plan.roots)
            previous = (; n, plan, line = similar(plan.roots, width))
        end
        plan, line = previous.plan, previous.line
        block = stride * n
        for start = 0:block:(length(data)-1), offset = 1:stride
            base = start + offset
            active = false
            for j = 0:(n-1)
                value = data[base+j*stride]
                line[j+1] = value
                active |= !iszero(value)
            end
            active || continue
            _em_integer_line!(line, plan, bits, n, scratch)
            for j = 0:(n-1)
                data[base+j*stride] = line[j+1]
            end
        end
        stride = block
    end
    return data
end

# The extra binary places cover axis sums and padded forward and inverse
# convolutions. This is a finite work-precision policy, not an exact DFT.
# 'gain' allows for subsequent amplification by dt*k or its reciprocal.
function _em_wide_transform(values, ::Type{T}, gain::Int, inverse::Bool, meter = nothing) where {T}
    high = typemin(Int)
    for value in values, component in (real(value), imag(value))
        iszero(component) && continue
        top = ndigits(numerator(component); base = 2) - ndigits(denominator(component); base = 2)
        high = max(high, top + 1)
    end
    high == typemin(Int) && return copy(values)
    # One logical transform of the entire grid, including any padded lines.
    _empic_fft_charge!(meter, 1)
    guard = 24 + 4 * ndigits(length(values); base = 2)
    places = precision(T) - 1 - exponent(floatmin(T)) + gain + guard
    bits = max(2 * precision(T), high + places) + guard
    # Scale every mode separately, including rational projection factors.
    # This keeps the lattice independent of the product of odd denominators.
    # Structural zeros are frequent on symmetry planes. None of the
    # butterflies mutates a BigInt operand, so zero limbs can be shared.
    origin = zero(_EMInteger)
    data = map(values) do value
        a, b = reim(value)
        x = iszero(a) ? real(origin) : div(numerator(a) << places, denominator(a), RoundNearest)
        iszero(b) && return complex(x, imag(origin))
        y = div(numerator(b) << places, denominator(b), RoundNearest)
        return complex(x, inverse ? -y : y)
    end
    _em_integer_axes!(data, bits)
    divisor = BigInt(inverse ? length(values) : 1) << places
    null = zero(Rational{BigInt})
    return map(data) do z
        x = iszero(real(z)) ? null : real(z) // divisor
        y = iszero(imag(z)) ? null : (inverse ? -imag(z) : imag(z)) // divisor
        return complex(x, y)
    end
end

# Existing coupled policies replay their recorded FFTW operations. Grids
# with only Gaussian roots already use exact integer digits in the band FFT.
_em_wide_grid(g, meter) = _empic_integer_range(meter) && any(n -> n > 4 || n == 3, g.n)

function _em_transform_gain(g, dt, reciprocal)
    iszero(dt) && return 0
    gain = 0
    for wave in g.kvec, k in wave
        iszero(k) && continue
        power = exponent(abs(k)) + exponent(abs(dt))
        gain = max(gain, reciprocal ? -power : power + 2)
    end
    return gain
end

function _em_wide_continuity(g::FourierGrid{D,T}, delta, J, dt, meter) where {D,T}
    # All pure DC/Nyquist modes together are exactly the means by parity
    # class. Keep true DC and exclude the other null modes in physical space.
    # An exactly absent increment must retain the unit denominator even when
    # a forward/inverse round trip would leave tiny spurious coefficients.
    means = _em_null_means(delta, g)
    dc = sum(means) / length(means)
    periods = size(means)
    density = map(CartesianIndices(delta)) do I
        real(delta[I]) - means[_em_null_index(I, periods)] + dc
    end
    scale = maximum(abs, density)
    divisor = iszero(scale) ? one(scale) : scale
    if iszero(dt)
        _empic_continuity_observe!(meter, scale, scale)
        return _from_exact(T, scale / divisor)
    end

    # Budget enough fractional places for division by a small density scale.
    den_bits = ndigits(denominator(divisor); base = 2)
    extra = max(0, den_bits - ndigits(numerator(divisor); base = 2) + 1)
    gain = extra + _em_transform_gain(g, dt, false)
    modes = fill(zero(eltype(delta)), size(delta))
    exact_dt = _exact_rational(dt)
    for d = 1:D
        all(iszero, J[d]) && continue
        field = map(value -> complex(_exact_rational(value)), J[d])
        _em_center_null_modes!(field, periods)
        spectrum = _em_wide_transform(field, T, gain, false, meter)
        for I in CartesianIndices(modes)
            k = g.kvec[d][I[d]]
            (iszero(k) || iszero(spectrum[I])) && continue
            modes[I] += im * exact_dt * _exact_rational(k) * spectrum[I]
        end
    end
    increment = _em_wide_transform(modes, T, extra, true, meter)
    residual = maximum(i -> abs(density[i] + real(increment[i])), eachindex(density))
    _empic_continuity_observe!(meter, residual, scale)
    return _from_exact(T, residual / divisor)
end
