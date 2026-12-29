# A necessary limit for a represented one-dimensional Ampère row.
# This analysis reads neither the stalled iterate nor the trial current.
# x, h, S, τ are the stored opening field, step, field scale and tolerance.
const RowQ = Rational{BigInt}
power2q(n) = RowQ(2)^n

function lattice_pitch(x, bound)
    # The binary32 exponent range is finite. Every number is a multiple
    # of 2^-149 and no nonzero one reaches 2^128. Distance to successively
    # coarser power-of-two lattices cannot decrease.
    abs(x) <= bound && return nothing
    lo = min(-149, -trailing_zeros(denominator(x)))
    hi = max(129, 1 + ndigits(abs(numerator(x)), base = 2))
    while hi - lo > 1
        p = (lo + hi) ÷ 2
        g = power2q(p)
        if abs(x - round(x / g) * g) <= bound
            lo = p
        else
            hi = p
        end
    end
    return hi
end

function last_below(p)
    # A float which is not a multiple of 2^p must meet this bound.
    p <= -149 && return zero(RowQ)
    p > 104 && return RowQ(floatmax(Float32))
    return RowQ(prevfloat(ldexp(1.0f0, p + 23)))
end

function floor32(x)
    z = Float32(clamp(x, -RowQ(floatmax(Float32)), RowQ(floatmax(Float32))))
    return RowQ(z) <= x ? z : prevfloat(z)
end

function axial_limits(x::Float32, h::Float32, S::Float32, τ::Float32)
    all(isfinite, (x, h, S, τ)) && h > 0 && S > 0 && τ >= 0 ||
        throw(ArgumentError("Expected finite inputs, h > 0, S > 0 and nonnegative tolerance"))
    X, H = RowQ(x), RowQ(h)
    B = RowQ(S) * RowQ(τ)
    return exact_limits(X, H, B)
end

function exact_limits(X::RowQ, H::RowQ, B::RowQ)
    @assert ispow2(denominator(X)) && ispow2(denominator(H)) && H > 0 && B >= 0
    p = lattice_pitch(X, B)
    p === nothing && return nothing
    q = trailing_zeros(numerator(H)) - trailing_zeros(denominator(H))
    # If E and J are multiples of 2^p and 2^(p-q), E+hJ must be a
    # multiple of 2^p. Such a pair misses X. Otherwise at least one
    # magnitude is small, and the row inequality bounds the other.
    A, C = last_below(p), last_below(p - q)
    function signed_limit(s)
        # Maximize j = s*J and e = -s*E. For every admissible pair,
        # |H*j-s*X-e| <= B. First bound j, independent of e.
        maxj = min(RowQ(floatmax(Float32)), max(C, (A + B + s * X) / H))
        j = floor32(maxj)
        # On the benchmark H = 3*2^q, E near -H*j has spacing 2g,
        # H*j has spacing 3g/2, g=2^p. Four current values cover
        # each residue modulo 2g. No conclusion below requires this
        # heuristic to hold. A missing witness gives a safe outer bound.
        for _ = 1:4
            j < 0 && break
            t = H * RowQ(j) - s * X
            e = floor32(t + B)
            if isfinite(e) && abs(RowQ(e) - t) <= B
                # No larger j was skipped. Since H is positive, no
                # smaller j can increase e. Both extrema are attained.
                return (; current = RowQ(j), field = RowQ(e), witness = true)
            end
            j = prevfloat(j)
        end
        maxe = min(RowQ(floatmax(Float32)), H * maxj - s * X + B)
        return (; current = maxj, field = maxe, witness = false)
    end
    a, b = signed_limit(1), signed_limit(-1)
    return (
        pitch = p,
        Jlo = -b.current,
        Jhi = a.current,
        Elo = -a.field,
        Ehi = b.field,
        witnessed = a.witness && b.witness,
    )
end

function axial_error_floor(limits, reference)
    # The reference is supplied by the caller. Its rationalized value
    # defines the comparison, not the unknown exact continuous solution.
    y = RowQ.(reference)
    E = maximum(abs, y)
    err = zero(RowQ)
    for i in eachindex(y, limits)
        band = limits[i]
        band === nothing && continue
        err = max(err, y[i] - band.Ehi, band.Elo - y[i])
    end
    return E > 0 ? err / E : nothing
end
