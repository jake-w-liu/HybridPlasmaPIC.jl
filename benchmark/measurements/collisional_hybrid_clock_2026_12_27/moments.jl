# Repeated physical unequal-weight Coulomb events below the speed floor.
using HybridPlasmaPIC, PencilArrays, PencilFFTs, Statistics, Random
const H = HybridPlasmaPIC
const Ext = Base.get_extension(H, :HybridPlasmaPICPencilFFTSExt)
function sample!(species, g, workspace, dt, logs, rng, stream, step, seed)
    T = eltype(first(species).weight)
    if stream === :stock
        collide_coulomb!(
            species,
            g,
            dt;
            epsilon0 = one(T),
            weight_to_number = one(T),
            u_floor = T(2),
            coulomb_log = logs,
            angle_law = :exact_mean,
            rng,
            workspace,
        )
    else
        counter = H._CounterCellRNG(H._counter_cell_stream(seed, 3, 0, step, 1, 1, 2))
        n = first(g.n)
        policy = Ext._PencilGlobalCollisions((1:n, 1:1, 1:1), (n, 1, 1), counter)
        H._collide_coulomb_prepared!(
            species,
            g.dx,
            dt,
            one(T),
            one(T),
            T(2),
            true,
            logs,
            nothing,
            workspace,
            (s, i) -> i,
            policy,
        )
    end
end
function measure(a, b, step, var)
    # R is the random rotation and E[R g | g] = exp(-2var) g.
    # With p = 1/3 the recoil changes both velocities. Otherwise
    # g' = f g + (1-f) R g with f=1/5. The speed floor stays active.
    p, f, A = 1 / 3, 1 / 5, -expm1(-2var)
    g = 1 - (p * f + 1 - f) * A
    sg = sum(g^k for k = 0:step-1)
    expected =
        (1 - p * f * A * sg, (1 - f) * A * sg, (1 - 2 * (1 - p) * f * (1 - f) * A)^step, 0.0, 0.0)
    N = length(a.weight)
    square(v, i) = sum(c -> Float64(v[c][i])^2, 1:3)
    rows = map(1:N) do i
        d2 = sum(c -> (Float64(a.v[c][i]) - b.v[c][i])^2, 1:3)
        va, vb = Float64(a.v[1][i]), Float64(b.v[1][i])
        (va, vb, d2, 12va + vb - 12, 6square(a.v, i) + square(b.v, i) / 2 - 6)
    end
    @assert maximum(x -> x[3], rows) < 4
    z = ntuple(5) do k
        x = getindex.(rows, k)
        (mean(x) - expected[k]) / (std(x) / sqrt(N))
    end
    @assert maximum(abs, z) < 5
    return (; step, expected, z)
end
function exercise(T, N, stream, seed)
    grid = FourierGrid((N,), (T(N),))
    a, b = ParticleSet{1,T}(N; q = 2, m = 4), ParticleSet{1,T}(N; q = 1, m = 1)
    a.x[1] .= b.x[1] .= T.(1:N) .- T(0.5)
    fill!(a.weight, T(3))
    fill!(a.v[1], one(T))
    species = [a, b]
    work = CoulombCollisionWorkspace(species, grid)
    dt = T(1 / 8)
    logs = T[0 16; 16 0]
    variance = (2 * 1)^2 * 16 * Float64(dt) * 3 / (8π * (4 / 5)^2 * 2^3)
    rng = Xoshiro(seed)
    costs = Float64[]
    bytes = Int[]
    for step = 1:32
        stats = @timed sample!(species, grid, work, dt, logs, rng, stream, step, seed)
        step > 1 && push!(costs, stats.time)
        step > 1 && push!(bytes, stats.bytes)
        if step in (1, 4, 16, 32)
            println((; T, N, stream, seed, measure(a, b, step, variance)...))
        end
    end
    println((;
        T,
        N,
        stream,
        seed,
        median_ms = 1e3 * median(costs),
        median_bytes = median(bytes),
        peak = Sys.maxrss(),
    ))
end
println((; version = VERSION, threads = Threads.nthreads()))
for T in (Float32, Float64), stream in (:stock, :philox), seed in (20261227, 20261228)
    exercise(T, 16384, stream, seed)
end
