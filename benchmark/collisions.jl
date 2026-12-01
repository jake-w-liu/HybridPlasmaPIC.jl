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

println("HybridPlasmaPIC collision complete-call campaign (CPU, minimum of repeated runs)")
println("="^96)
for T in (Float32, Float64), N in (101, 1001, 10001)
    ps = fixture(T, N)
    work = ntuple(_ -> similar(ps.v[1]), 3)
    index_work = zeros(Int, N)
    selection = falses(N)

    collide_coulomb!(ps, T(0.8), T(0.05); rng = Xoshiro(11))
    rng_c, rng_cd = Xoshiro(12), Xoshiro(12)
    measure(
        "Coulomb",
        T,
        N,
        () -> collide_coulomb!(
            ps,
            T(0.8),
            T(0.05);
            rng = rng_c,
            work = work,
            index_work = index_work,
        ),
        () -> collide_coulomb!(ps, T(0.8), T(0.05); rng = rng_cd),
    )

    collide_bgk!(ps, T(0.5), T(0.1); rng = Xoshiro(11), work = work, selection_work = selection)
    rng_b, rng_bd = Xoshiro(12), Xoshiro(12)
    measure(
        "BGK",
        T,
        N,
        () ->
            collide_bgk!(ps, T(0.5), T(0.1); rng = rng_b, work = work, selection_work = selection),
        () -> collide_bgk!(ps, T(0.5), T(0.1); rng = rng_bd),
    )

    collide_neutral_mcc!(
        ps,
        T(0.01);
        nσ = T(1),
        T_n = T(0.2),
        m_n = T(1),
        rng = Xoshiro(11),
        work = work,
    )
    rng_m, rng_md = Xoshiro(12), Xoshiro(12)
    measure(
        "MCC",
        T,
        N,
        () -> collide_neutral_mcc!(
            ps,
            T(0.01);
            nσ = T(1),
            T_n = T(0.2),
            m_n = T(1),
            rng = rng_m,
            work = work,
        ),
        () -> collide_neutral_mcc!(ps, T(0.01); nσ = T(1), T_n = T(0.2), m_n = T(1), rng = rng_md),
    )
end
