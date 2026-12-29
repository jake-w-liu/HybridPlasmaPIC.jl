using HybridPlasmaPIC, Random, FFTW, Test, LinearAlgebra
FFTW.set_num_threads(1)
const H = HybridPlasmaPIC
@show VERSION Sys.CPU_NAME Threads.nthreads() BLAS.get_num_threads() FFTW.get_num_threads() pathof(
    H,
)
@assert startswith(pathof(H), pwd())
@assert Threads.nthreads() == BLAS.get_num_threads() == FFTW.get_num_threads() == 1
module Fixture
using HybridPlasmaPIC, Test
include(joinpath(pwd(), "test/particles/support/collisions.jl"))
end
function directions(T)
    violations = zeros(Int, 3, 3)
    compared = zeros(Int, 3, 3)
    under = zeros(Int, 3, 3)
    for d = 1:3,
        imp = 1:3,
        m in (1, 2, 3),
        n in (1, 2, 3, 4, 7),
        x in T.((0.875, -3.125, 1.0, 8.0)),
        k in (1, 2, 4, 16)

        y, t = T.(((0.75, 0.25), (0.25, 0.5), (0.5, 0.0625))[d])
        r = T(k) * eps(T) / 2
        if d == 3
            y = imp == 1 ? y + r : imp == 2 ? y - r : y
        else
            t = imp == 1 ? t + r : imp == 2 ? t - r : t
        end
        v = Base.setindex(T.((3, 4, 5)), x, d)
        u = Base.setindex(v, v[mod1(d + 1, 3)] - T(1.5), mod1(d + 1, 3))
        rng = Fixture.Draws(fill(:normal => 0, 3)..., :uniform => 0, :uniform => y, :uniform => t)
        ps = Fixture.particles(T, collect(v); m)
        collide_neutral_mcc!(ps, one(T); nσ = 64, T_n = 0, m_n = n, u_n = u, rng)
        @assert length(rng.record) == 6
        z = BigFloat(2y - 1)
        dir = d == 3 ? z : sqrt(1 - z^2) * (d == 2 ? sinpi(2BigFloat(t)) : cospi(2BigFloat(t)))
        expected = T(BigFloat(x) + dir * BigFloat(n) * 1.5 / (n + m))
        observed = only(ps.v[d])
        compared[imp, d] += 1
        violations[imp, d] += observed != expected
        under[imp, d] += (observed == x) != (expected == x)
    end
    @show T compared violations under
    @assert iszero(violations) && iszero(under)
end
for T in (Float32, Float64)
    directions(T)
end
@show Sys.maxrss()
