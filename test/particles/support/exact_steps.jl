# Exact velocity updates, and the accuracy that every guarded update promises.
using LinearAlgebra: cross, dot

const Q = Rational{BigInt}

"The number of type `T` nearest to `x`, which is infinite beyond the range of `T`."
nearest(::Type{T}, x) where {T} = T(BigFloat(x; precision = 4096))

"The unit in the last place of numbers as large as `scale`, and at least the smallest number."
unit(::Type{T}, scale) where {T} =
    Q(2)^(exponent(max(BigFloat(scale), floatmin(T))) - precision(T) + 1)

"Whether each component is within four units of the exact one, or infinite where that is."
function accurate(out::NTuple{3,T}, exact, scale) where {T}
    return all(zip(out, exact)) do (a, x)
        b = nearest(T, x)
        isfinite(a) && isfinite(b) ? abs(Q(a) - x) <= 4unit(T, scale) : a === b
    end
end

magnitude(x) = sqrt(BigFloat(dot(x, x)))
# The Cayley transform of w -> w x t, a turn about t by twice the arctangent of its length.
turn(w, t) = ((1 - dot(t, t)) * w + 2dot(t, w) * t + 2cross(w, t)) / (1 + dot(t, t))

"""
The Boris step for the exact charge-to-mass ratio, and its scale: the larger length of the
velocity and of one half kick.
"""
function exact_kick(v, E, B, ratio, dt)
    v, E, B = map(x -> collect(Q, x), (v, E, B))
    h = ratio * Q(dt) / 2
    k = h * E
    return Tuple(turn(v + k, h * B) + k), max(magnitude(v), magnitude(k))
end
