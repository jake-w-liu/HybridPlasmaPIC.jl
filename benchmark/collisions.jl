# Controlled complete-call timing/allocation campaign for the serial collision
# owners. This freezes the measurement procedure, not a latency threshold:
# each case warms up once, then reports the minimum of repeated wall-clock
# calls and the allocation of one further warmed call. Random-number generators
# are constructed outside the measured expression so the scratch path reports
# the collision call itself.
#
#   julia --project=. benchmark/collisions.jl
#
# Peak process memory is not reported here because Sys.maxrss is monotone for
# the whole process; a per-case peak campaign needs fresh subprocesses and is
# still open in the P02/M013 resource gate.

module CollisionResourceObservation
using HybridPlasmaPIC, Printf, Random

function fixture(::Type{T}, N) where {T}
    ps = ParticleSet{3,T}(N; q = one(T), m = one(T))
    rng = Xoshiro(7)
    for p = 1:N, c = 1:3
        ps.v[c][p] = T(randn(rng))
    end
    fill!(ps.weight, one(T))
    return ps
end

function best_time(f, reps)
    f()
    return minimum((@elapsed f()) for _ = 1:reps)
end

function measure(label, T, N, scratch, default)
    scratch_time = best_time(scratch, 5)
    scratch_bytes = @allocated scratch()
    default_time = best_time(default, 5)
    default_bytes = @allocated default()
    @printf(
        "%-7s %-7s N=%6d  scratch %7.1f ns/p (%4d B) | default %7.1f ns/p (%8d B, %5.1f B/p)\n",
        label,
        string(T),
        N,
        1e9 * scratch_time / N,
        scratch_bytes,
        1e9 * default_time / N,
        default_bytes,
        default_bytes / N,
    )
end

function compare_homogeneous(::Type{T}, N) where {T}
    initial = fixture(T, N)
    work = ntuple(_ -> similar(initial.v[1]), 3)
    index = zeros(Int, N)
    selection = falses(N)

    coulomb(ps, rng; kwargs...) = collide_coulomb!(ps, T(0.8), T(0.05); rng, kwargs...)
    bgk(ps, rng; kwargs...) = collide_bgk!(ps, T(0.5), T(0.1); rng, kwargs...)
    mcc(ps, rng; kwargs...) =
        collide_neutral_mcc!(ps, T(0.01); nσ = T(1), T_n = T(0.2), m_n = one(T), rng, kwargs...)
    for (label, collide!, scratch) in (
        ("Coulomb", coulomb, (; work, index_work = index)),
        ("BGK", bgk, (; work, selection_work = selection)),
        ("MCC", mcc, (; work)),
    )
        reused, fresh = deepcopy(initial), deepcopy(initial)
        same_rng, fresh_rng = Xoshiro(12), Xoshiro(12)
        measure(
            label,
            T,
            N,
            () -> collide!(reused, same_rng; scratch...),
            () -> collide!(fresh, fresh_rng),
        )
        @assert isequal(reused.v, fresh.v)
        @assert rand(same_rng, UInt64) == rand(fresh_rng, UInt64)
    end
    return nothing
end

function local_population(::Type{T}, cells, markers, charge, mass) where {T}
    count = length(cells) * markers
    ps = ParticleSet{3,T}(count; q = T(charge), m = T(mass))
    rng = Xoshiro(7)
    for (cell, I) in enumerate(cells), slot = 1:markers
        index = (cell - 1) * markers + slot
        # All coordinates are within the selected cell, away from the seam.
        fraction = T(1 / 4) + T(slot) / T(2 * (markers + 1))
        for d = 1:3
            ps.x[d][index] = T(I[d] - 1) + fraction
            ps.v[d][index] = T(randn(rng))
        end
        ps.weight[index] = isodd(slot) ? one(T) : T(1 / 8)
    end
    return ps
end

function compare_local(::Type{T}, clustered) where {T}
    n = (16, 16, 16)
    g = FourierGrid(n, T.(n))
    populated = clustered ? filter(I -> I[1] <= 2, CartesianIndices(n)) : CartesianIndices(n)
    a, b = clustered ? (97, 31) : (13, 5)
    initial = [local_population(T, populated, a, 1, 1), local_population(T, populated, b, 2, 4)]
    reused, fresh = deepcopy(initial), deepcopy(initial)
    work = CoulombCollisionWorkspace(reused, g)
    same_rng, fresh_rng = Xoshiro(12), Xoshiro(12)
    opts = (; coulomb_log = T(3), epsilon0 = one(T), weight_to_number = one(T))
    measure(
        clustered ? "local-clustered" : "local-balanced",
        T,
        length(populated) * (a + b),
        () -> collide_coulomb!(reused, g, T(1 / 1024); opts..., rng = same_rng, workspace = work),
        () -> collide_coulomb!(fresh, g, T(1 / 1024); opts..., rng = fresh_rng),
    )
    @assert all(isequal(reused[i].v, fresh[i].v) for i in eachindex(reused))
    @assert rand(same_rng, UInt64) == rand(fresh_rng, UInt64)
    return nothing
end

println("HybridPlasmaPIC complete collision call (warmed minimum of five, allocation traffic)")
println((julia = VERSION, arch = Sys.ARCH, cpu = Sys.CPU_NAME, threads = Threads.nthreads()))
println("="^96)
for T in (Float32, Float64), N in (101, 1001, 10001)
    compare_homogeneous(T, N)
end
for T in (Float32, Float64), clustered in (false, true)
    compare_local(T, clustered)
end
end
