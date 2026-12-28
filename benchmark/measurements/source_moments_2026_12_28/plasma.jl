const A = 2.0^-12

function make(N, seed; kwargs...)
    g = FourierGrid((1,), (1.0,))
    species = [ParticleSet{1,Float64}(N; q, m = 1.0) for q in (1.0, -1.0)]
    for p in species
        fill!(p.x[1], 0.5)
        fill!(p.v[2], p.q * A / 2)
        fill!(p.weight, 1 / N)
    end
    inner = EMPIC(g, species; c = 1, shape = CIC())
    st = CollisionalEMPICStepper(
        inner,
        species;
        dt = 0.75,
        rng = Xoshiro(seed),
        epsilon0 = 1,
        weight_to_number = 1,
        coulomb_log = [0.0 pi; pi 0.0],
        u_floor = 1.0,
        angle_law = :exact_mean,
        split = :coulomb_field_coulomb,
        collision_velocity_policy = :integer_endpoint,
        kwargs...,
    )
    return init!(st, species), species
end
function measure(st, species, N)
    E = map(x -> only(x) / A, st.inner.E)
    @assert all(x -> iszero(only(x)), st.inner.B)
    D = zeros(3)
    T = zeros(3)
    for p in species, d = 1:3, v in p.v[d]
        y = v / A + p.q * st.inner.last_sub_dt[] * E[d] / 2
        D[d] += p.q * y / N
        T[d] += y * y / N
    end
    @assert sum(T) * N * A^2 < 0.25 # conservative pointwise bound
    return [E[2], sum(abs2, E), T[2] - sum(T) / 3, D[2], sum(abs2, D)]
end
function history(N, h, pattern, seed)
    st, species = make(N, seed)
    count = Int(1 / h)
    record = zeros(5, length(TIMES))
    for i in TIMES
        for j = 1:count
            dt = h * pattern[mod1(j, 2)]
            step!(st, species, dt)
            @assert st.inner.last_sub_dt[] == dt && st.inner.last_dt[] == dt
        end
        @assert st.source_time == i && st.source_count == i * count
        record[:, i] .= measure(st, species, N)
    end
    return record
end
function logerror(Y, ref)
    X = Y .- ref
    n = size(X, 2)
    s = sum(X; dims = 2)
    sq = sum(abs2, X)
    r = sum(abs2, ref)
    logratio(k, S, N) = (v = (sum(abs2, S) - N) / (k * (k - 1) * r); v > 0 ? 0.5 * log2(v) : NaN)
    ell = logratio(n, s, sq)
    jk = [logratio(n - 1, s .- X[:, i], sq - sum(abs2, X[:, i])) for i = 1:n]
    variance = (n - 1) / n * sum(abs2, jk .- sum(jk) / n)
    return (; error = exp2(ell), variance)
end
