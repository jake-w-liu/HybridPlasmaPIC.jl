# Exercise the production moment builder and acceptance rule independently.
# The exact solution in the plane uses a 2x2 linear solve and includes
# inputs with zero, opposite, subnormal, and near-parallel currents.
using HybridPlasmaPIC, Random, Test
const H = HybridPlasmaPIC
const Q = Rational{BigInt}
dot2(u, v) = sum(Q(u[i]) * Q(v[i]) for i = 1:2)
function admissible(a, b, x, y, bound)
    p, q = map(Q, a)
    r, s = map(Q, b)
    d = p * s - r * q
    if !iszero(d)
        e = ((x * s - q * y) / d, (p * y - r * x) / d)
        return dot2(e, e) <= bound
    end
    if iszero(p) && iszero(q)
        return iszero(x) && y^2 <= bound * dot2(b, b)
    end
    # One common normal. Its shortest solution is along a.
    return x^2 <= bound * dot2(a, a) && x * dot2(a, b) == y * dot2(a, a)
end
function verify(T)
    rng = Xoshiro(114)
    state = (g = (dx = (one(T),), n = (1,)), c = one(T))
    v(a, b) = ([T(a)], [T(b)], [zero(T)])
    fields(a, b) = (E = v(0, 0), B = v(0, 0), J = v(a...), Jraw = v(b...))
    bound = 2 * (1 + 4Q(eps(T))^2)
    z = (zero(T), zero(T))
    tiny = nextfloat(zero(T))
    bigx = floatmax(T)
    e = (one(T), zero(T))
    targets = (
        (e, z),
        (z, z),
        (z, e),
        (e, e),
        (e, (-one(T), zero(T))),
        (e, (T(2), tiny)),
        ((bigx, tiny), (bigx, zero(T))),
        ((tiny, tiny), (tiny, -tiny)),
    )
    counts = zeros(Int, 2)
    for i = 1:208
        a, b =
            i <= length(targets) ? targets[i] :
            (ntuple(_ -> T(rand(rng, -20:20) / 8), 2), ntuple(_ -> T(rand(rng, -20:20) / 8), 2))
        recorded = H._implicit_em_field_moments(state, fields(a, b))
        @test recorded == (0, 0, dot2(a, a), 0, dot2(b, b), dot2(a, b))
        x, y = dot2(a, e), dot2(b, e)
        for (left, right) in (
            (x, y),
            (x, -y),
            (2x, 2y),
            (x, y + Q(tiny)),
            (0 // big(1), y),
            (Q(rand(rng, -15:15)) / 8, Q(rand(rng, -15:15)) / 8),
        )
            report = (
                scales = (one(T), one(T), one(T)),
                delta_field = -big(1) // 2,
                dt = one(T),
                current_work = left / 2,
                raw_work = right / 2,
            )
            wanted = admissible(a, b, left, right, bound)
            ok = try
                H._implicit_em_check_field_history(state, report, recorded) == 0
            catch err
                err isa ArgumentError && occursin("current differs", err.msg) || rethrow()
                false
            end
            @test ok == wanted
            counts[1+Int(ok)] += 1
        end
    end
    @show T counts
end
@testset "Common midpoint, independent direct solution" begin
    verify(Float32)
    verify(Float64)
end
