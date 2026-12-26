# Canonical sampled-angle and complete Coulomb velocity arithmetic.
# Extracted from the local multispecies candidate so both public owners share
# one scattering and weight law. Pairing and publication stay with each caller.

# Normwise standard: the complete path is reserved for range loss (non-finite
# intermediates/results, sampler-flagged tangent/variance underflow, subnormal
# mass fractions and pair scales). Near-cancelling components keep the fast
# arithmetic; their error stays within a few ulps of the pair scale.

# An unequal pair already draws two uniforms. Use the heavy marker's draw
# first. The lighter marker always accepts, so its independent draw supplies
# the next digits when the first interval contains the probability threshold.
@inline function _coulomb_weight_updates(rng, a::T, b::T) where {T}
    a == b && return true, true
    first, second = rand(rng, T), rand(rng, T)
    if a > b
        return _coulomb_weight_trial(rng, b, a, first, second), true
    end
    return true, _coulomb_weight_trial(rng, a, b, second, first)
end

@inline function _coulomb_weight_trial(rng, lo::T, hi::T, u, v) where {T}
    iszero(lo) && return false
    # Away from the threshold the rounded quotient and the entire draw
    # interval (width at most eps(T)) lie on opposite sides of the gap.
    if T !== BigFloat
        ratio = lo / hi
        abs(u - ratio) > 2eps(T) && return u < ratio
    end
    return _coulomb_weight_refine(rng, lo, hi, u, v)
end

# The stock fallback (including MersenneTwister) supplies p-1 bits. Xoshiro
# and the two pencil counters supply p. Truncation also admits a finer draw.
_coulomb_draw_bits(rng, ::Type{T}) where {T} = precision(T)
_coulomb_draw_bits(rng::Random.AbstractRNG, ::Type{T}) where {T} = max(1, precision(T) - 1)
_coulomb_draw_bits(rng::Union{Random.TaskLocalRNG,Random.Xoshiro}, ::Type{T}) where {T} =
    precision(T)
_coulomb_draw_digit(u, bits) = UInt128(trunc(UInt64, ldexp(u, bits)))
function _coulomb_draw_digit(u::BigFloat, bits)
    n, power, _ = Base.decompose(u)
    return n << (power + bits)
end

# Compare successive base-2^bits digits with the exact ratio. The remaining
# probability is n / (d * 2^gap). Align only the significands so very large
# exponent spans never require large shifts. A hardware-float product uses
# at most 106 bits. Only an unresolved digit consumes another uniform.
@noinline function _coulomb_weight_refine(rng, lo::T, hi::T, u, v) where {T}
    a, ea, _ = Base.decompose(lo)
    b, eb, _ = Base.decompose(hi)
    na, nb = ndigits(a; base = 2), ndigits(b; base = 2)
    U = T === BigFloat ? BigInt : UInt128
    n, d = U(a) << max(nb - na, 0), U(b) << max(na - nb, 0)
    gap = (eb + nb) - (ea + na)
    bits = _coulomb_draw_bits(rng, T)
    first = true
    while true
        digit = _coulomb_draw_digit(u, bits)
        if gap > bits
            iszero(digit) || return false
            gap -= bits
        else
            n <<= bits - gap
            threshold = digit * d
            n <= threshold && return false
            n -= threshold
            n >= d && return true
            gap = 0
        end
        u = first ? v : rand(rng, T)
        first = false
    end
end

# Old ES and EMPIC checkpoint witnesses must be checked against the
# original two rounded comparisons. Only their readers wrap a copied RNG.
struct _LegacyCoulombReplay{R}
    rng::R
end
Random.rand(r::_LegacyCoulombReplay, indices::UnitRange{Int}) = rand(r.rng, indices)
Random.rand(r::_LegacyCoulombReplay, ::Type{T}) where {T} = rand(r.rng, T)
Random.randn(r::_LegacyCoulombReplay, ::Type{T}) where {T} = randn(r.rng, T)
function _coulomb_weight_updates(r::_LegacyCoulombReplay, a::T, b::T) where {T}
    a == b && return true, true
    w = max(a, b)
    return rand(r.rng, T) < b / w, rand(r.rng, T) < a / w
end

# All inputs are finite positive rate factors from validated public inputs.
# Their binary fractions stay near unity while integer exponents retain a rate
# that would overflow or underflow if multiplied before taking its square root.
function _coulomb_scaled_variance(rate_factors::Tuple, wmax::T, wbar, speed::T) where {T}
    numerator, power = frexp(wmax)
    for factor in rate_factors
        fraction, exponent = frexp(factor)
        numerator *= fraction
        power += exponent
    end
    average, average_power = frexp(wbar)
    velocity, velocity_power = frexp(speed)
    power -= average_power + 3velocity_power
    ratio = T(numerator / (average * velocity * velocity * velocity))
    return ratio, power
end

function _coulomb_scaled_tangent(ratio::T, power::Int, draw::T) where {T}
    isodd(power) && (ratio *= 2)
    fraction, draw_power = frexp(draw)
    return sqrt(ratio) * fraction, fld(power, 2) + draw_power
end

# The coefficient supplied to collide_coulomb! uses a population mean.
# Keep the original factors until the angle law is known. The exact sum is
# shared by every close call in the permutation, including the odd triangle.
const _CoulombWeightTerms = Vector{Tuple{BigInt,Int}}
struct _CoulombPrescribedRate{F,T,W}
    factors::F
    pair::T
    scale::T
    weights::W
end

@inline function _coulomb_scaled_variance(rate::_CoulombPrescribedRate, wmax, wbar, speed)
    # A subnormal normalized weight may have lost almost all of its bits.
    # Scale the two original fractions before the final division instead.
    pair, p = frexp(rate.pair)
    scale, s = frexp(rate.scale)
    r, e = _coulomb_scaled_variance(rate.factors, pair, scale * wbar, speed)
    return r, e + p - s
end

function _coulomb_weight_terms(w)
    total = _DyadicSum()
    for x in w
        a, e = _dyadic_parts(x)
        _dyadic_add!(total, BigInt(a), e)
    end
    return [(total.integer, total.power)]
end

function _coulomb_weight_terms(w::AbstractVector{BigFloat})
    # MPFR exponents can be millions of bits apart. Keep the terms separate
    # in descending magnitude so a comparison need only align nearby bits.
    terms = _CoulombWeightTerms()
    for x in sort(w; rev = true)
        iszero(x) && continue
        a, e, _ = Base.decompose(x)
        push!(terms, (a, e))
    end
    return terms
end

# Compare N * max(wᵢ,wⱼ) * ∏factors > speed³ * ∑w. The speed is the
# represented norm (or floor) from the mover. Equality takes the Gaussian.
@noinline function _coulomb_above_one(factors, pair, count, speed, terms)
    a, e, _ = Base.decompose(pair)
    lhs, power = BigInt(a) * count, Int128(e)
    for f in factors
        m, k, _ = Base.decompose(f)
        lhs *= m
        power += k
    end
    v, k, _ = Base.decompose(speed)
    cube = BigInt(v)^3
    for (i, (b, j)) in enumerate(terms)
        rhs, q = cube * b, 3Int128(k) + j
        _compare_scaled(lhs, power, rhs, q) > 0 || return false
        i == length(terms) && return true
        # The remaining terms are in this binade or smaller. Bound their
        # combined size before subtracting, to avoid a shift across a gap.
        top = ndigits(rhs; base = 2) + q
        limit = top + ndigits(length(terms) - i + 1; base = 2)
        ndigits(lhs; base = 2) + power > limit && return true
        common = min(power, q)
        lhs = (lhs << Int(power - common)) - (rhs << Int(q - common))
        power = common
    end
    return true
end

@inline function _coulomb_large_angle_exact(rate::_CoulombPrescribedRate, wmax, wbar, speed, cache)
    total = cache[]
    if isnothing(total)
        total = _coulomb_weight_terms(rate.weights)
        cache[] = total
    end
    return _coulomb_above_one(rate.factors, rate.pair, length(rate.weights), speed, total)
end

# Both laws turn the relative velocity by an angle θ with the variance ⟨δ²⟩ of tan(θ/2) for short
# collisions. The mean of P_l(cosθ) should be exp(-l(l+1)⟨δ²⟩), as for diffusion on a sphere.
#   :takizuka_abe  δ = tan(θ/2) is Gaussian, and above ⟨δ²⟩ = 1 every direction is equally likely.
#                  The means are wrong from second order in ⟨δ²⟩.
#   :exact_mean    cos²(θ/2) = U^tanh⟨δ²⟩ with a uniform U. The mean of P_l is the product of
#                  (1 - k tanh⟨δ²⟩)/(1 + k tanh⟨δ²⟩) for k = 1..l. It is exact for l = 1 and correct
#                  through second order for every l, and long collisions make all directions equal.
function _coulomb_angle_law(angle_law)
    angle_law === :takizuka_abe && return :takizuka_abe
    angle_law === :exact_mean && return :exact_mean
    throw(ArgumentError("angle_law must be :takizuka_abe or :exact_mean"))
end

@inline function _coulomb_sample_increment(
    gx::T,
    gy::T,
    gz::T,
    gmag::T,
    gcdt::T,
    wmax::T,
    wbar,
    uf::T,
    twoπ::T,
    rng,
    rate_factors,
    exact_mean::Bool,
    weight_total = nothing,
) where {T}
    # Takizuka-Abe ⟨δ²⟩, weight-corrected: × max(wᵢ,wⱼ)/w̄ (Higginson 2020 eq. 31).
    # The ordinary-range path avoids transcendental work in this hot loop.
    # Binary scaling retains the original factors when a product leaves the
    # normal range. A narrow exact comparison resolves the model boundary.
    speed = max(gmag, uf)
    weight_ratio = T(wmax / wbar)
    numerator = gcdt * weight_ratio
    speed2 = speed * speed
    denominator = speed2 * speed
    use_fast =
        wmax >= floatmin(T) &&
        isfinite(weight_ratio) &&
        weight_ratio >= floatmin(T) &&
        isfinite(numerator) &&
        numerator >= floatmin(T) &&
        isfinite(denominator) &&
        denominator >= floatmin(T) &&
        isfinite(gcdt) &&
        gcdt >= floatmin(T)
    ratio, rate_power = gcdt, 0
    if use_fast
        var = numerator / denominator
    else
        ratio, rate_power = _coulomb_scaled_variance(rate_factors, wmax, wbar, speed)
        var = ldexp(ratio, rate_power)
    end
    # At most eight rounded products/divisions contribute to the variance.
    # Sixteen eps covers their forward error for the supported hardware floats
    # and ordinary BigFloat precision. Coarser BigFloat always takes the exact
    # comparison, where a relative forward-error bound would be too wide.
    large_angle = !exact_mean && var > one(T)
    if !exact_mean && (eps(T) >= one(T) / 16 || abs(var - one(T)) <= 16eps(T))
        large_angle =
            isnothing(weight_total) ? _coulomb_large_angle_exact(rate_factors, wmax, wbar, speed) :
            _coulomb_large_angle_exact(rate_factors, wmax, wbar, speed, weight_total)
    end
    # Isotropic sampling does not use the tangent; reuse a scalar for that field.
    tangent, tangent_power, complete = gx, 0, false
    if large_angle                           # large-angle regime → isotropic scatter
        cosθ = 2 * rand(rng, T) - one(T)
        cosθ_minus_one = cosθ - one(T)
        sinθ = sqrt(max(zero(T), one(T) - cosθ * cosθ))
        identity = cosθ == one(T) && iszero(sinθ)
    else
        # Below eps the exact-mean law is δ² = -⟨δ²⟩ log U, so it has the form of the other law.
        curved = exact_mean && var >= eps(T)
        if exact_mean
            # 1 - rand lies in (0, 1], so the logarithm is finite.
            exponential = -log1p(-rand(rng, T))
            draw = sqrt(exponential)
        else
            draw = randn(rng, T)
        end
        isfinite(draw) ||
            throw(ArgumentError("collide_coulomb!: sampled scattering angle must be finite"))
        δ = curved ? sqrt(expm1(tanh(var) * draw^2)) : sqrt(var) * draw
        identity = iszero(draw)
        tangent = δ
        if !iszero(draw) &&
           !curved &&
           (!use_fast || var < floatmin(T) || !isfinite(δ) || abs(δ) < floatmin(T))
            # A rounded variance or tangent can vanish while the final
            # physical kick remains representable. Near variance one, rounding
            # can also overflow a finite draw's tangent after the exact branch
            # selects Gaussian scattering. Retain either case's binary scale.
            if use_fast
                ratio, rate_power = _coulomb_scaled_variance(rate_factors, wmax, wbar, speed)
            end
            tangent, tangent_power = _coulomb_scaled_tangent(ratio, rate_power, draw)
            complete = true
        elseif !iszero(δ)
            # Both tangent and reciprocal-tangent forms must retain their
            # squares; the lost term may survive after multiplication by g.
            small = abs(δ) <= one(T) ? abs(δ) : inv(abs(δ))
            complete = (!exact_mean && abs(δ) > one(T)) || small * small < floatmin(T)
        end
        if abs(δ) <= one(T)
            δ2 = δ * δ
            denom = one(T) + δ2
            cosθ = (one(T) - δ2) / denom
            cosθ_minus_one = -2δ2 / denom
            sinθ = 2δ / denom
        else
            invδ = one(T) / δ
            invδ2 = invδ * invδ
            denom = one(T) + invδ2
            cosθ = (invδ2 - one(T)) / denom
            cosθ_minus_one = -2 / denom
            sinθ = 2invδ / denom
        end
    end
    φ = twoπ * rand(rng, T)
    (isfinite(cosθ) && isfinite(sinθ) && isfinite(φ)) ||
        throw(ArgumentError("collide_coulomb!: sampled scattering direction must be finite"))
    sinφ, cosφ = sincos(φ)

    # Build the physical increment directly; reconstructing a normalized
    # rotated vector would add angle-independent noise before subtraction.
    invgmag = inv(gmag)
    if isfinite(invgmag)
        ugx = gx * invgmag
        ugy = gy * invgmag
        ugz = gz * invgmag
    else
        ugx = gx / gmag
        ugy = gy / gmag
        ugz = gz / gmag
    end
    dugx, dugy, dugz = ugx, ugy, ugz
    ugperp = hypot(ugx, ugy)
    if ugperp > 0                           # Takizuka & Abe 1977 rotation
        invugperp = inv(ugperp)
        if isfinite(invugperp)
            xperp = ugx * invugperp
            yperp = ugy * invugperp
        else
            xperp = ugx / ugperp
            yperp = ugy / ugperp
        end
        polar_term = ugz * sinθ * cosφ
        azimuthal_term = sinθ * sinφ
        lx, ly, lz = ugx * cosθ_minus_one, ugy * cosθ_minus_one, ugz * cosθ_minus_one
        px, py = xperp * polar_term, yperp * polar_term
        ax, ay = yperp * azimuthal_term, xperp * azimuthal_term
        pz = ugperp * sinθ * cosφ
        dugx, dugy, dugz = lx + px - ax, ly + py + ay, lz - pz
    else                                    # g along ±z
        dugx, dugy, dugz = sinθ * cosφ, sinθ * sinφ, ugz * cosθ_minus_one
    end
    complete |= !isfinite(dugx) || !isfinite(dugy) || !isfinite(dugz)
    increment = (gmag * dugx, gmag * dugy, gmag * dugz)
    return (;
        increment,
        tangent,
        tangent_power,
        isotropic = large_angle,
        cosine = cosθ,
        sine = sinθ,
        cosφ,
        sinφ,
        complete,
        identity,
    )
end

@noinline function _coulomb_mass_update_exact(va::T, vb::T, ma::T, mb::T, increment::T) where {T}
    a, b = _exact_rational(ma), _exact_rational(mb)
    # The caller routes nonfinite increments to the complete sampled-angle
    # owner; this path completes a finite mass-weighted addition.
    change = _exact_rational(increment)
    return _from_exact(T, _exact_rational(va) + b * change / (a + b)),
    _from_exact(T, _exact_rational(vb) - a * change / (a + b))
end

@inline function _coulomb_mass_update(va::T, vb::T, ma::T, mb::T, fa::T, fb::T, change::T) where {T}
    # A null relative change is the identity even when the two original
    # velocities have very different magnitudes. Reconstructing a midpoint
    # first would discard the smaller velocity through cancellation.
    iszero(change) && return va, vb
    kick_a, kick_b = fb * change, fa * change
    newa, newb = va + kick_a, vb - kick_b
    if isfinite(newa) && isfinite(newb) && fa >= floatmin(T) && fb >= floatmin(T)
        return newa, newb
    end
    return _coulomb_mass_update_exact(va, vb, ma, mb, change)
end

# One physical expression for widened and exact complete-angle arithmetic.
@inline function _coulomb_complete_expression(
    ga,
    gb,
    a,
    b,
    magnitude,
    radius,
    phase_cos,
    phase_sin,
    cosine_change,
    sine,
)
    g = map(-, ga, gb)
    rotation = if iszero(radius)
        (magnitude * phase_cos, magnitude * phase_sin, zero(magnitude))
    else
        (
            (g[1] * g[3] * phase_cos - g[2] * magnitude * phase_sin) / radius,
            (g[2] * g[3] * phase_cos + g[1] * magnitude * phase_sin) / radius,
            -radius * phase_cos,
        )
    end
    change = ntuple(c -> g[c] * cosine_change + rotation[c] * sine, 3)
    newa = ntuple(c -> ga[c] + b * change[c] / (a + b), 3)
    newb = ntuple(c -> gb[c] - a * change[c] / (a + b), 3)
    return newa, newb, change
end

@inline function _coulomb_widened_update(va, vb, ma, mb, speed, sample)
    if sample.isotropic
        cosine_change = Float64(sample.cosine) - 1
        sine = Float64(sample.sine)
    else
        tangent = ldexp(Float64(sample.tangent), sample.tangent_power)
        iszero(sample.tangent) && return va, vb
        squared = tangent * tangent
        (isfinite(squared) && squared >= floatmin(Float64)) || return nothing
        cosine_change = -2squared / (1 + squared)
        sine = 2tangent / (1 + squared)
    end
    ga, gb = map(Float64, va), map(Float64, vb)
    radius = Float64(hypot(va[1] - vb[1], va[2] - vb[2]))
    newa, newb, change = _coulomb_complete_expression(
        ga,
        gb,
        Float64(ma),
        Float64(mb),
        Float64(speed),
        radius,
        Float64(sample.cosφ),
        Float64(sample.sinφ),
        cosine_change,
        sine,
    )
    # Cancellation can occur inside the rotation before the final sum. Bound
    # acceptance by the pair scale, including coordinates whose rounded change
    # is zero. Reserve four extra bits beyond half of Float64's significand
    # for accumulated arithmetic error before rounding back to Float32.
    scale = max(Float64(speed), maximum(abs, ga), maximum(abs, gb))
    threshold = 16sqrt(eps(Float64)) * scale
    # A widened sum can round across Float32's overflow midpoint even when
    # its exact result rounds to a finite Float32. Complete that boundary
    # exactly instead of converting an already rounded midpoint to infinity.
    limit = Float64(floatmax(Float32))
    all(x -> isfinite(x) && threshold <= abs(x) <= limit, (newa..., newb...)) || return nothing
    return ntuple(c -> iszero(change[c]) ? va[c] : Float32(newa[c]), 3),
    ntuple(c -> iszero(change[c]) ? vb[c] : Float32(newb[c]), 3)
end

# Bounded compensated operands reuse the same complete physical expression.
@inline function _coulomb_compensated_update(
    va::NTuple{3,Float64},
    vb::NTuple{3,Float64},
    ma,
    mb,
    speed,
    sample,
)
    DP = Base.TwicePrecision{Float64}
    margin =
        fld(min(exponent(floatmax(Float64)), -exponent(floatmin(Float64))) - 4precision(Float64), 8)
    low, high = ldexp(1.0, -margin), ldexp(1.0, margin)
    inrange(x) = iszero(x) || (low <= abs(x) <= high)
    radius = hypot(va[1] - vb[1], va[2] - vb[2])
    all(inrange, (va..., vb..., ma, mb, speed, radius, sample.cosφ, sample.sinφ)) || return nothing
    if sample.isotropic
        all(inrange, (sample.cosine, sample.sine)) || return nothing
        cosine_change = DP(sample.cosine) - 1
        sine = DP(sample.sine)
    else
        iszero(sample.tangent) && return va, vb
        sample.tangent_power == 0 && inrange(sample.tangent) || return nothing
        tangent = DP(sample.tangent)
        squared = tangent * tangent
        cosine_change = -2squared / (1 + squared)
        sine = 2tangent / (1 + squared)
    end
    newa, newb, change = _coulomb_complete_expression(
        map(DP, va),
        map(DP, vb),
        DP(ma),
        DP(mb),
        DP(speed),
        DP(radius),
        DP(sample.cosφ),
        DP(sample.sinφ),
        cosine_change,
        sine,
    )
    all(x -> isfinite(x.hi) && isfinite(x.lo), (newa..., newb..., change...)) || return nothing
    any(x -> iszero(x.hi) && iszero(x.lo), change) && return nothing
    a, b = map(Float64, newa), map(Float64, newb)
    scale = max(speed, maximum(abs, va), maximum(abs, vb))
    all(x -> abs(x) > 256eps(Float64) * scale, (a..., b...)) || return nothing
    return a, b
end

# Retain the sampled angle through the final physical velocity, instead of
# trying to recover information from a rounded cosine or increment.
@noinline function _coulomb_complete_update(
    va::NTuple{3,T},
    vb::NTuple{3,T},
    ma::T,
    mb::T,
    speed::T,
    sample,
) where {T}
    if T === Float32
        widened = _coulomb_widened_update(va, vb, ma, mb, speed, sample)
        widened === nothing || return widened
    elseif T === Float64
        compensated = _coulomb_compensated_update(va, vb, ma, mb, speed, sample)
        compensated === nothing || return compensated
    end
    a, b = _exact_rational(ma), _exact_rational(mb)
    ga = map(_exact_rational, va)
    gb = map(_exact_rational, vb)
    if sample.isotropic
        cosine_change = _exact_rational(sample.cosine) - 1
        sine = _exact_rational(sample.sine)
    else
        tangent = _exact_rational(sample.tangent)
        power = sample.tangent_power
        tangent = power >= 0 ? tangent * (BigInt(1) << power) : tangent / (BigInt(1) << -power)
        squared = tangent * tangent
        cosine_change = -2squared / (1 + squared)
        sine = 2tangent / (1 + squared)
    end
    phase_cos, phase_sin = _exact_rational(sample.cosφ), _exact_rational(sample.sinφ)
    magnitude = _exact_rational(speed)
    perpendicular = hypot(va[1] - vb[1], va[2] - vb[2])
    result_a, result_b, change = _coulomb_complete_expression(
        ga,
        gb,
        a,
        b,
        magnitude,
        _exact_rational(perpendicular),
        phase_cos,
        phase_sin,
        cosine_change,
        sine,
    )
    # Preserve exact identities, including the sign of an unchanged zero.
    newa = ntuple(c -> iszero(change[c]) ? va[c] : _from_exact(T, result_a[c]), 3)
    newb = ntuple(c -> iszero(change[c]) ? vb[c] : _from_exact(T, result_b[c]), 3)
    return newa, newb
end

# Normwise: range-loss triggers only — non-finite intermediates or results,
# subnormal mass fractions, and a pair whose whole scale is subnormal.
@inline function _coulomb_complete_needed(va::T, vb::T, change::T, fa::T, fb::T) where {T}
    isfinite(change) || return true
    iszero(change) && return false
    kick_a, kick_b = fb * change, fa * change
    newa, newb = va + kick_a, vb - kick_b
    return fa < floatmin(T) ||
           fb < floatmin(T) ||
           abs(kick_a) < floatmin(T) ||
           abs(kick_b) < floatmin(T) ||
           !isfinite(newa) ||
           !isfinite(newb)
end
