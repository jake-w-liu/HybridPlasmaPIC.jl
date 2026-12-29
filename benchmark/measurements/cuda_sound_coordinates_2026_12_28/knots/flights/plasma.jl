function plasma(n)
    D = length(n)
    # Every spatial direction is active. Every profile has many oblique translates.
    L = (3.81f0, 8.37f0, 5.92f0)[1:D]
    dx = L ./ n
    p = ParticleSet{D,Float32}(prod(n); q = 1, m = 1)
    B = ntuple(_ -> zeros(Float32, n), 3)
    for (j, I) in enumerate(CartesianIndices(n))
        u = (I[1] - 1) / n[1]
        v = (I[2] - 1) / n[2]
        w = D == 3 ? (I[3] - 1) / n[3] : 0.0
        a = cospi(2u + 2v + 2w)
        b = sinpi(4u - 2v + 2w)
        c = cospi(2u - 2v - 4w)
        for d = 1:D
            p.x[d][j] = Float32((I[d] - 1 + 0.20 + 0.10 * (a, b, c)[d]) * dx[d])
        end
        p.v[1][j] = 0.04 + 0.05 * a
        p.v[2][j] = -0.07 + 0.03 * b
        p.v[3][j] = 0.05 + 0.05 * c
        p.weight[j] = prod(dx) * (1 + 0.07 * b - 0.09 * c)
        p.id[j] = j
        # Component d is independent of x_d. Every discrete divergence vanishes.
        B[1][j] = 0.20 + 0.03 * cospi(2v + 2w)
        B[2][j] = -0.12 + 0.02 * sinpi(2u - 2w)
        B[3][j] = 0.35 + 0.03 * cospi(2u - 2v)
    end
    return (; n, L, dx, p, B, h = 1.0f0 / 256, Te = 0.09375f0)
end
function make_hybrid(g, shape, cam, empty = false)
    model = HybridModel(IsothermalElectrons(g.Te))
    p = empty ? ParticleSet{length(g.n),Float32}(0; q = 1, m = 1) : g.p
    kw = (; dt = g.h, shape, B = map(device, g.B), NB = 2, particle_coordinates = :compensated)
    return cam ? cuda_camcl_stepper(g.n, g.L, model, device(p); cartesian = true, kw...) :
           cuda_hybrid_stepper(g.n, g.L, model, device(p); kw...)
end
snap(st, cam) = cam ? cuda_camcl_host_snapshot(st) : cuda_hybrid_host_snapshot(st)
core(a, cam) = cam ? a.core : a
function ignore_runtime(s, cam)
    return cam ? (; s..., core = (; s.core..., runtime = nothing)) : (; s..., runtime = nothing)
end
function rms_difference(a, b, cam)
    ca, cb = core(a, cam), core(b, cam)
    function values(c)
        ps = only(c.species)
        f = c.fields
        (
            ps.x...,
            ps.v...,
            only(c.offsets)...,
            f.n,
            f.ui...,
            f.B...,
            f.E...,
            f.J...,
            f.gradp...,
            f.pe,
            f.ninv,
        )
    end
    return maximum(maximum(abs, x .- y) for (x, y) in zip(values(ca), values(cb)))
end
