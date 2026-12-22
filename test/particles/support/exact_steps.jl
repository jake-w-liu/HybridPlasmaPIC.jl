# Exact velocity updates, and the contract that every guarded update keeps.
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

"""
A guarded update keeps the plain result only if that is accurate, and otherwise rounds the
exact one once. No certificate may admit an inaccurate plain result.
"""
function check_update(out::NTuple{3,T}, plain, (exact, scale); certificates...) where {T}
    good, kept = accurate(plain, exact, scale), isequal(out, plain)
    @test kept ? good : out == nearest.(T, exact)
    @test good || !any(values(certificates))
    return (; good, kept, certificates...)
end

species(q, m) = HybridPlasmaPIC._BorisSpeciesFactors(q, m, q / m)

"The result of `f` on a processor that flushes subnormal numbers to zero."
function while_flushing(f)
    set_zero_subnormals(true)
    try
        return f()
    finally
        set_zero_subnormals(false)
    end
end

"""
Charge, mass, velocity, fields and time step for half kicks of about `kick` and rotation
vectors of about `angle`. A component is zero now and then.
"""
function draw(rng, ::Type{T}, kick, angle) where {T}
    q, m, dt = ntuple(_ -> T(exp2(2rand(rng) - 1)), 3)
    h = q / m * dt / 2
    vector(scale) = ntuple(_ -> T(rand(rng) < 0.1 ? 0 : scale * randn(rng)), 3)
    return q, m, vector(1), vector(kick / h), vector(angle / h), dt
end

"""
Steps from rest, as in `draw`, whose kick stays in the range of `T` although the factor `q dt/m`
or the quotient `q/m` alone leaves it.
"""
function extreme_factors(::Type{T}) where {T}
    tiny, large, still = floatmin(T), inv(floatmin(T)), (0, 0, 0)
    rows = (
        # The kicks q dt/m E are 2^-60 and 2^60.
        (tiny, 1, still, (large, 0, 0), still, exp2(-60)),
        (large, 1, still, (tiny, 0, 0), still, exp2(60)),
        # The kicks are 2^-30 and 2^30.
        (tiny, exp2(60), still, (large, 0, 0), still, exp2(30)),
        (large, exp2(-60), still, (tiny, 0, 0), still, exp2(-30)),
        # The factor is 2.2 times the smallest number, which rounds to 2.
        (tiny / eps(T), 1, still, (large, 0, 0), still, 2.2eps(T)^2),
    )
    return map(row -> map(x -> T.(x), row), rows)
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

"The forward Euler step `v + h (q/m) (E + v x B)`, and the largest length among its terms."
function exact_euler(v, E, B, ratio, h)
    v, E, B = map(x -> collect(Q, x), (v, E, B))
    H = ratio * Q(h)
    terms = (magnitude(v), abs(H) * magnitude(E), abs(H) * magnitude(v) * magnitude(B))
    return Tuple(v + H * (E + cross(v, B))), maximum(terms)
end
