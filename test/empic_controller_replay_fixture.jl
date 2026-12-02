module EMPICControllerReplayFixture
using HybridPlasmaPIC
const H = HybridPlasmaPIC

function control(
    ::Type{T};
    hmax = T(1 / 64),
    hmin = hmax / T(64),
    tol = T(1 / 4),
    trials = 128,
) where {T}
    return (
        pair = :projected_euler_heun_v1,
        metric = :component_max_v1,
        domain = :cic_tsc_continuous_v1,
        atol = (x = tol, v = tol, E = tol, B = tol, clock = T(128) * eps(T)),
        rtol = (x = zero(T), v = zero(T), E = zero(T), B = zero(T), clock = zero(T)),
        h_min = hmin,
        h_max = hmax,
        max_trials = trials,
        max_force_evals = 100_000,
        max_deposits = 1_000_000,
        max_fft_calls = 100_000,
        max_report_cells = 2_000_000,
    )
end

function population(
    ::Type{T},
    D;
    weighted = false,
    count = 1,
    knot = nothing,
    seam = false,
) where {T}
    rows = [
        ParticleSet{D,T}(count; q = -2, m = 3),
        ParticleSet{D,T}(1; q = 1, m = 5),
        ParticleSet{D,T}(1; q = 0, m = 1),
        ParticleSet{D,T}(0; q = 3, m = 7),
    ]
    for (s, ps) in enumerate(rows), p in eachindex(ps.weight), d = 1:D
        ps.x[d][p] = T(s == 1 ? (d == 1 ? 7 / 32 : 5 / 16) : (s == 2 ? 21 / 32 : 3 / 4))
        ps.weight[p] = weighted && s <= 2 ? (s == 1 ? T(1 / 2) / T(count) : one(T)) : zero(T)
        if s <= 2
            ps.v[d][p] = T(s == 1 ? 1 / 8 : -1 / 16)
        end
    end
    for ps in rows[1:2]
        fill!(ps.v[2], T(1 / 32))
    end
    if knot !== nothing
        fill!(rows[1].x[1], T(knot))
    end
    if seam
        fill!(rows[1].x[1], prevfloat(one(T)))
        fill!(rows[1].v[1], T(1 / 8))
    end
    return rows
end

function fixture(
    ::Type{T},
    Model;
    D = 1,
    shape = CIC(),
    weighted = false,
    proposal = control(T),
    count = 1,
    knot = nothing,
    seam = false,
    n_sub = 1,
    relativistic = false,
) where {T}
    n = D == 1 ? (4,) : (D == 2 ? (4, 4) : (4, 3, 3))
    g = FourierGrid(n, ntuple(_ -> one(T), D))
    ps = population(T, D; weighted, count, knot, seam)
    if Model === EMPIC
        fill!(ps[1].v[3], T(1 / 64))
        fill!(ps[2].v[3], T(-1 / 128))
    end
    es = Model(
        g,
        ps;
        mobile = Bool[true, true, false, true],
        c = one(T),
        shape,
        n_sub,
        species_dt = T[1/2, 3/4, 0, 1/2],
        event_budget = 256,
        error_control = proposal,
        relativistic,
    )
    if es isa EMPIC
        fill!(es.E[1], T(1 / 32))
        for I in CartesianIndices(g.n)
            es.E[2][I] = T(1 / 16) * T(cos(2pi * (I[1] - 1) / g.n[1]))
            es.B[3][I] = T(1 / 32) * T(sin(2pi * (I[1] - 1) / g.n[1]))
        end
    else
        fill!(es.Ex, T(1 / 32))
        for i in eachindex(es.Ey)
            es.Ey[i] = T(1 / 16) * T(cos(2pi * (i - 1) / g.n[1]))
            es.Bz[i] = T(1 / 32) * T(sin(2pi * (i - 1) / g.n[1]))
        end
    end
    init_empic!(es, ps)
    return es, ps
end

end
