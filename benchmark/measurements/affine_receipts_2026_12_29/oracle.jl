using HybridPlasmaPIC, LinearAlgebra, Test, Random
const H = HybridPlasmaPIC
const Q = Rational{BigInt}
@show VERSION Threads.nthreads() BLAS.get_num_threads() pathof(H)
pow2(e) = Q(2)^e
sgn(x) = x > 0 ? 1 : x < 0 ? -1 : 0
# Determine the sign of a + b/sqrt(c) relative to an exact point x
# from the order and squared distances to a. No integer-root or rounded estimates.
function relation(a, b, c, x)
    d = x - a
    u, v = sgn(b), sgn(d)
    u == v || return sgn(u - v)
    return u * sgn(b * b - c * d * d)
end
word(T) = T === Float16 ? UInt16 : T === Float32 ? UInt32 : UInt64
function check_point(::Type{T}, a, b, c, output) where {T}
    at_zero = relation(a, b, c, Q(0))
    edge = (Q(floatmax(T)) + pow2(exponent(floatmax(T)) + 1)) / 2
    if output === nothing
        return relation(a, b, c, edge) >= 0 || relation(a, b, c, -edge) <= 0
    end
    isfinite(output) || return false
    if iszero(output)
        return signbit(output) == (at_zero < 0) &&
               relation(a, b, c, Q(nextfloat(zero(T))) / 2) <= 0 &&
               relation(a, b, c, -Q(nextfloat(zero(T))) / 2) >= 0
    end
    signbit(output) == (at_zero < 0) || return false
    even = iseven(reinterpret(word(T), output))
    prev = prevfloat(output)
    succ = nextfloat(output)
    lo = isfinite(prev) ? (Q(prev) + Q(output)) / 2 : -edge
    hi = isfinite(succ) ? (Q(succ) + Q(output)) / 2 : edge
    y, z = relation(a, b, c, lo), relation(a, b, c, hi)
    return (y > 0 || (y == 0 && even)) && (z < 0 || (z == 0 && even))
end
