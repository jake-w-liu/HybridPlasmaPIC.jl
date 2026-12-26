using HybridPlasmaPIC, Random, Statistics, SHA, Test
include(joinpath(@__DIR__, "../../../test/particles/support/collisions.jl"))

function probe(T, w, rate, interval, speed)
    ps = particles(T, [[0, 0, i == 1 ? speed : zero(T)] for i in eachindex(w)]; weight = w)
    rng = Draws(:normal => 0.5, :uniform => 0.0)
    collide_coulomb!(ps, rate, interval; rng, u_floor = speed)
    Q = Rational{BigInt}
    left = length(w) * Q(rate) * Q(interval) * Q(max(w[1], w[2]))
    right = sum(Q, w) * Q(speed)^3 * (isodd(length(w)) ? 2 : 1)
    return (first(rng.record[1]) === :uniform) == (left > right)
end

function trials(T)
    rng = Xoshiro(9823)
    hits = 0
    for i = 1:256
        w = T.(rand(rng, 1:32, rand(rng, 3:12)))
        speed = T(rand(rng, 1:16)) / 8
        dt = T(rand(rng, 1:16)) / 8
        Q = Rational{BigInt}
        rate = T(
            sum(Q, w) * Q(speed)^3 * (isodd(length(w)) ? 2 : 1) /
            (length(w) * Q(dt) * Q(max(w[1], w[2]))),
        )
        for c in (prevfloat(rate), rate, nextfloat(rate))
            hits += probe(T, w, c, dt, speed)
        end
    end
    return hits
end

function measure(T, n, at_edge)
    p = ParticleSet{1,T}(n; q = 1, m = 1)
    order = shuffle!(Xoshiro(83), collect(1:n))
    for k = 1:n
        i = order[k]
        p.weight[i] = k <= n ÷ 2 ? 1 : 4
        p.v[3][i] = isodd(k) && k <= n ÷ 2
    end
    index_work = zeros(Int, n)
    work = ntuple(_ -> zeros(T, n), 3)
    elapsed, bytes = Float64[], Int[]
    for t = 1:14
        copy_ps = deepcopy(p)
        rng = Xoshiro(83)
        rate = at_edge ? T(2.5) : T(0.25)
        r = @timed collide_coulomb!(copy_ps, rate, one(T); rng, work, index_work)
        @test index_work == order
        t <= 3 && continue
        push!(elapsed, r.time)
        push!(bytes, r.bytes)
        if t == 14
            digest = bytes2hex(sha256(reinterpret(UInt8, vcat(copy_ps.v...))))
            println((; T, n, at_edge, elapsed = median(elapsed), bytes = median(bytes), digest))
        end
    end
end

println((; julia = VERSION, threads = Threads.nthreads(), cpu = Sys.CPU_NAME))
for T in (Float32, Float64)
    accepted = trials(T)
    println((; T, accepted, expected = 768))
    for n in (4096, 32768), at_edge in (false, true)
        measure(T, n, at_edge)
    end
    "prior" in ARGS || @test accepted == 768
end
