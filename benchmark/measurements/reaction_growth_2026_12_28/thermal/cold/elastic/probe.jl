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
function forward(T, v, u, z, t, m, n)
    setprecision(BigFloat, 320) do
        z = BigFloat(z)
        y, x = sincospi(2BigFloat(t))
        radial = sqrt(1 - z * z)
        dir = (radial * x, radial * y, z)
        v, u = BigFloat.(v), BigFloat.(u)
        speed = sqrt(sum(abs2, v .- u))
        T.((m .* v .+ n .* u .+ speed * n .* dir) ./ (m + n))
    end
end
function direct(T)
    wrong = zeros(Int, 3)
    compared = zeros(Int, 3)
    sizes = (nextfloat(zero(T)), floatmin(T), T(0.875), T(-0.875), T(1.75), T(-3.125), T(8))
    for d = 1:3, m in (1, 2, 3), n in (1, 2, 3, 4, 7), x in sizes
        z, t = T.(((0.5, 1 / 4), (-0.5, 0), (0, 1 / 16))[d])
        v = Base.setindex(T.((3, 4, 5)), x, d)
        u = Base.setindex(v, v[mod1(d + 1, 3)] - T(1.5), mod1(d + 1, 3))
        rng = Fixture.Draws(
            fill(:normal => 0, 3)...,
            :uniform => 0,
            :uniform => (1 + z) / 2,
            :uniform => t,
        )
        ps = Fixture.particles(T, collect(v); m)
        collide_neutral_mcc!(ps, one(T); nσ = 64, T_n = 0, m_n = n, u_n = u, rng)
        @assert length(rng.record) == 6
        observed = map(only, ps.v)
        expected = forward(T, v, u, z, t, m, n)
        @assert expected[d] == x
        compared[d] += 1
        wrong[d] += observed[d] != x
        if m == 1 && n == 2 && x == T(0.875)
            println((; T, d, v, u, z, t, observed, expected))
        end
    end
    println((; T, compared, wrong))
    return sum(wrong)
end
function setup(T, d, δ = 0; hi = false)
    words = (UInt64(1) << 56, 0, 0, 0)
    if d == 3
        words = (UInt64(1) << 56, UInt64(1) << 56, UInt64(1) << 56, 0)
    end
    r = Xoshiro(words...)
    ntuple(_ -> randn(r, T), 3)
    b, z, t = rand(r, T), 2rand(r, T) - 1, rand(r, T)
    v, u =
        d == 2 ? (T.((8, 0.875, 1)), T.((8, 0.875, -0.5))) :
        (T.((8, 1, 0.875)), T.((8, -0.5, 0.875)))
    w = forward(T, v, u, z, t, 1, 2)
    @assert w[d] == v[d] "unexpected draws ($T,$d,$b,$z,$t,$w)"
    target = Base.setindex(w, nextfloat(w[d], δ), d)
    grid = FourierGrid((4,), (one(T),))
    ps = [ParticleSet{1,T}(1; q, m = q < 0 ? 1 : 4) for q in (-1, 1)]
    ps[2].id[1] = hi ? typemax(UInt64) - UInt64(1) : UInt64(2)
    for p in ps
        p.x[1][1] = T(0.125)
        for c = 1:3
            p.v[c][1] = v[c]
        end
    end
    elastic_neutral = (; nσ = 64, velocity = u, mass = 2, rng = Xoshiro(words...))
    st = init!(
        IonizingElectrostaticPIC(
            grid,
            ps;
            neutral_inventory = 4,
            cross_section = 128 / eps(T),
            E_iz = 0,
            neutral_velocity = target,
            rng = Xoshiro(612),
            elastic_neutral,
        ),
        ps,
    )
    return (; st, ps, w, target, r, z, t)
end
function combined(T, d, δ)
    (; st, ps, w, target, r, z, t) = setup(T, d, δ)
    step!(st, ps, one(T))
    observed = map(first, ps[1].v)
    println((;
        T,
        d,
        δ,
        z,
        t,
        w,
        target,
        observed,
        births = st.last.events,
        expected = Int(!iszero(δ)),
        nextid = st.nextid,
        elastic = st.elastic.rng == r,
        unchanged = st.rng == Xoshiro(612),
    ))
    return observed != w || st.last.events != Int(!iszero(δ))
end
failures = Ref(0)
for T in (Float32, Float64)
    failures[] += direct(T)
    for d in (2, 3), δ in (-1, 0, 1)
        failures[] += combined(T, d, δ)
    end
end
@show failures[] Sys.maxrss()
@assert iszero(failures[])
