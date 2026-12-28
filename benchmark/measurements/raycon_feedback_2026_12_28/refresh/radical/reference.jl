module Reference
import HybridPlasmaPIC:
    _from_exact, _sqrt_from_exact, _inverse_root_sum_sign, _compare_scaled, _round_finite_component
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
        result = _sqrt_from_exact(T, b^2 / norm2, Int128(0), RoundNearest, b < 0)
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
    return _round_finite_component(T, compare, direction < 0, context)
end


end
