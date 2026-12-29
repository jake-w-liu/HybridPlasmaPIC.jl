using Random, HybridPlasmaPIC, Test, LinearAlgebra, FFTW
const H = HybridPlasmaPIC
FFTW.set_num_threads(1)
@show VERSION Sys.CPU_NAME Threads.nthreads() BLAS.get_num_threads() FFTW.get_num_threads() pathof(
    H,
)
@assert startswith(pathof(H), pwd())
@assert Threads.nthreads() == BLAS.get_num_threads() == FFTW.get_num_threads() == 1
module Fixture
using HybridPlasmaPIC, Test
include(joinpath(pwd(), "test/particles/support/collisions.jl"))
end
function run(T)
    rejected = zeros(Int, 3)
    missed = zeros(Int, 3)
    recoverable = 0
    for (m, n) in ((1, 2), (3, 20), (20, 3), (1, 24), (1, 11), (2, 3)),
        s in (-1, 1),
        d = 1:3,
        kick in (-1, 1),
        near in (0, 1)

        M = floatmax(T)
        v = Base.setindex(T.((M / 2, M / 2, M / 2)), s * M, d)
        c = mod1(d + 1, 3)
        u = Base.setindex(Base.setindex(v, s * prevfloat(M, near), d), zero(T), c)
        t = T(d == 2 ? (kick * s == 1 ? 1 / 4 : 3 / 4) : (kick * s == 1 ? 0 : 1 / 2))
        z = T(d == 3 ? s * kick / 2 : 1 / 2)
        desired = setprecision(BigFloat, 320) do
            yy, xx = sincospi(2BigFloat(t))
            rr = sqrt(1 - BigFloat(z)^2)
            a, b = BigFloat.(v), BigFloat.(u)
            T.(
                (
                    m .* a .+ n .* b .+
                    n * sqrt(sum(abs2, a .- b)) .* (rr * xx, rr * yy, BigFloat(z))
                ) ./ (m + n)
            )
        end
        ok = all(isfinite, desired)
        recoverable += ok
        p = Fixture.particles(T, collect(v); m)
        rng = Fixture.Draws(
            fill(:normal => 0, 3)...,
            :uniform => 0,
            :uniform => (1 + z) / 2,
            :uniform => t,
        )
        actual = try
            collide_neutral_mcc!(p, 1; nσ = 1, T_n = 0, u_n = u, m_n = n, rng)
            map(only, p.v)
        catch ex
            @assert ex isa ArgumentError &&
                    occursin("scattered velocity must be finite", sprint(showerror, ex))
            @assert map(only, p.v) == v
            nothing
        end
        if ok && isnothing(actual)
            rejected[d] += 1
            rejected[d] == 1 && println((; T, d, v, u, z, t, desired, m, n))
        elseif !ok && !isnothing(actual)
            missed[d] += 1
        elseif ok
            @assert maximum(abs, (BigFloat.(actual) .- BigFloat.(desired)) ./ M) <= 64eps(T)
        end
    end
    println((; T, recoverable, rejected, missed))
    return sum(rejected) + sum(missed)
end
n = run(Float32) + run(Float64)
@show n Sys.maxrss()
@assert n == 0
