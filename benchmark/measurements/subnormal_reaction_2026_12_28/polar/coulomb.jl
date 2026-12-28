using HybridPlasmaPIC, Random, LinearAlgebra, FFTW, Test
FFTW.set_num_threads(1)
@show VERSION Threads.nthreads() BLAS.get_num_threads() FFTW.get_num_threads() pathof(
    HybridPlasmaPIC,
)
@assert VERSION == v"1.13.5" &&
        Threads.nthreads() == BLAS.get_num_threads() == FFTW.get_num_threads() == 1
@assert startswith(pathof(HybridPlasmaPIC), pwd())
function reference(law, s)
    if law === :exact_mean
        t = tanh(s)
        a = exp(-2s)
        b = 1 - 4 / (1 + t) + 4 / (1 + 2t)
    elseif s > 1
        a, b = 0.0, 1 / 3
    else
        # Midpoint quadrature for the cosine (1-sx²)/(1+sx²), x standard normal.
        dx = 2.0^-11
        a = b = 0.0
        for x = (-10+dx/2):dx:10
            c = (1 - s * x * x) / (1 + s * x * x)
            w = exp(-x * x / 2) * dx / sqrt(2pi)
            a += w * c
            b += w * c * c
        end
    end
    a, b
end
function check(T, law, unequal, s, n = 65536)
    grid = FourierGrid((n,), (T(n),))
    u = ParticleSet{1,T}(n; q = -1, m = 1)
    v = ParticleSet{1,T}(n; q = 1, m = 4)
    v.id .+= n
    u.x[1] .= v.x[1] .= (0:n-1) .+ 0.25
    u.v[3] .= 1
    a, b = unequal ? (3.0, 0.5) : (1.0, 1.0)
    u.weight .= T(a)
    v.weight .= T(b)
    V = T(1)
    mu = 4 / 5
    target = T(8pi * mu^2 * V / a)
    rates = T[0 target; target 0]
    pair = (u, v)
    workspace = CoulombCollisionWorkspace(pair, grid)
    function batch()
        foreach(x -> fill!(x, 0), u.v)
        foreach(x -> fill!(x, 0), v.v)
        u.v[3] .= 1
        rng = Xoshiro(7745)
        collide_coulomb!(
            pair,
            grid,
            T(s);
            epsilon0 = 1,
            weight_to_number = 1,
            coulomb_log = rates,
            angle_law = law,
            rng,
            workspace,
        )
        rng
    end
    before = (copy(u.id), copy(v.id), copy(u.x[1]), copy(v.x[1]))
    batch()
    times = [@timed batch() for k = 1:4]
    @test before == (u.id, v.id, u.x[1], v.x[1])
    @test first(times).value == last(times).value
    # Each ion always accepts. The initial relative velocity is +z.
    measured = 1 .- 5 .* Float64.(v.v[3])
    aa, bb = reference(law, Float64(target) * s * a / (8pi * mu^2 * V))
    zmean = (sum(measured) - n * aa) / sqrt(n * (bb - aa^2))
    accept = count(!iszero, u.v[1])
    p = b / a
    # A heavy trial retains the old electron with probability 1-p.
    zaccept = unequal ? (accept - n * p) / sqrt(n * p * (1 - p)) : 0.0
    massP = zeros(3)
    dK = 0.0
    maxp = maxe = 0.0
    max_sphere = 0.0
    for j = 1:n
        w = ntuple(c -> c == 3 ? 1.0 : 0.0, 3)
        ue = ntuple(c -> Float64(u.v[c][j]), 3)
        vi = ntuple(c -> Float64(v.v[c][j]), 3)
        axis = w .- 5 .* vi
        max_sphere = max(max_sphere, abs(sum(abs2, axis) - 1))
        dp = a .* (ue .- w) .+ 4b .* vi
        de = (a * (sum(abs2, ue) - 1) + 4b * sum(abs2, vi)) / 2
        maxp = max(maxp, maximum(abs, dp))
        maxe = max(maxe, abs(de))
        massP .+= dp
        dK += de
    end
    zp = ze = 0.0
    if unequal
        err = mu * a * sqrt(n * p * (1 - p) * (1 - 2aa + bb))
        transverse = mu * a * sqrt(n * p * (1 - p) * (1 - bb) / 2)
        zp = max(abs(massP[3]) / err, maximum(abs, massP[1:2]) / transverse)
        ze = abs(dK) / (0.2 * err)
    else
        @test max(maxp, maxe) < 64eps(T)
    end
    @test max_sphere < 64eps(T)
    @test maximum(abs, (zmean, zaccept, zp, ze)) < 4.5
    println((;
        T,
        law,
        unequal,
        s,
        n,
        aa,
        bb,
        zmean,
        zaccept,
        zp,
        ze,
        max_sphere,
        maxp,
        maxe,
        bytes = minimum(t.bytes for t in times),
        ms = 1e3 * minimum(t.time for t in times),
    ))
    flush(stdout)
end
@testset "Independent cell-pair moments and statistics" begin
    for T in (Float32, Float64),
        law in (:takizuka_abe, :exact_mean),
        unequal in (false, true),
        s in (0.25, 2.0)

        check(T, law, unequal, s)
    end
end
@show Sys.maxrss()
