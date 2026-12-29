module A251
using HybridPlasmaPIC, LinearAlgebra, Test, Random
const H = HybridPlasmaPIC
function heldout(T, n, m, l, δ, R0)
    rng = Xoshiro(0xa251 + Int(n))
    g = ToroidalGrid(R0, 1, n, m, l; T)
    s, c = sincos(2π * δ / l)
    rot(v) = (T(c * v[1] - s * v[2]), T(s * v[1] + c * v[2]), v[3])
    perm(x) = circshift(x, (0, 0, δ))
    p = ParticleSet{3,T}(181; q = T(1.25), m = T(0.85))
    q = deepcopy(p)
    r0 = T(R0)
    for i in eachindex(p.weight)
        r = i == 1 ? 0.0 : i == 2 ? 0.99 : rand(rng)^2 * 0.97
        th = 2π * rand(rng)
        ph = i in (1, 2) ? 0.0 : i < 6 ? -sqrt(eps(T)) : 2π * rand(rng)
        x = T.(((r0 + r * cos(th)) * cos(ph), (r0 + r * cos(th)) * sin(ph), r * sin(th)))
        v = Tuple(randn(rng, T, 3) ./ 10)
        y, u = rot(x), rot(v)
        for d = 1:3
            p.x[d][i], q.x[d][i] = x[d], y[d]
            p.v[d][i], q.v[d][i] = v[d], u[d]
        end
        p.weight[i] = q.weight[i] = T(rand(rng) / 42)
    end
    a = (zeros(T, n, m, l), zeros(T, n + 1, m, l), zeros(T, n + 1, m, l))
    for k = 1:l, j = 1:m, i = 1:n
        a[1][i, j, k] = T(0.001 * cos(2π * (j + 2k) / m))
        i == 1 && continue
        a[2][i, j, k] = T(0.0003 * sin(2π * (k - 1) / l))
        a[3][i, j, k] = T(0.0004 * cos(2π * (j - 1) / m))
    end
    build(p, A) = ToroidalHybridPIC(
        g,
        p;
        potential = A,
        toroidal_field = 0.85,
        permeability = 1.35,
        background_charge_density = 1.5,
    )
    A, B = build(p, a), build(q, map(perm, a))
    init = toroidal_hybrid_diagnostics(A)
    azimuthal = init.toroidal_flux
    err = 0.0
    function defect(field, target)
        magn(x::Number) = abs(x)
        magn(x::Tuple) = hypot(x...)
        numerator = maximum(magn(a .- b) for (a, b) in zip(field, target))
        peak = max(1, maximum(magn, field), maximum(magn, target))
        err = max(err, numerator / peak)
        @test numerator <= 2048eps(T) * peak
    end
    for dt in (0.0, 2.0^-14, 2.0^-15, 3 * 2.0^-15)
        for st in (A, B)
            dt > 0 && step!(st, T(dt))
            z = toroidal_hybrid_diagnostics(st)
            @test all(isfinite, z)
            @test abs(z.toroidal_flux - azimuthal) <= 256eps(T) * max(1, abs(azimuthal))
            @test abs(z.total_ion_charge - Float64(p.q) * sum(Float64, p.weight)) <=
                  256eps(T) * z.total_ion_charge
        end
        f, u = toroidal_hybrid_snapshot(A), toroidal_hybrid_snapshot(B)
        defect(perm(f.density), u.density)
        for d = 1:3
            defect(perm(f.flux[d]), u.flux[d])
            defect(perm(f.potential[d]), u.potential[d])
        end
        for name in (:ion_current, :current, :electric, :magnetic)
            defect(map(rot, perm(getproperty(f, name))), getproperty(u, name))
        end
        for name in (:x, :v)
            defect(map(rot, getproperty(A.state, name)), getproperty(B.state, name))
        end
        F = [Tuple(randn(rng, T, 3)) for i = 1:n, j = 1:m, k = 1:l]
        # Integrate the exact cell bounds independently in Float64.
        volume(i, j) = begin
            ri, ro = (i - 1) * Float64(g.dr), i * Float64(g.dr)
            lo, hi = 2π * (j - 1.5) / m, 2π * (j - 0.5) / m
            2π / l * (
                (ro^2 - ri^2) / 2 * Float64(g.R0) * (hi - lo) +
                (ro^3 - ri^3) / 3 * (sin(hi) - sin(lo))
            )
        end
        work = [volume(I[1], I[2]) * dot(f.ion_current[I], F[I]) for I in CartesianIndices(F)]
        qsum = sum(volume(I[1], I[2]) * f.density[I] for I in CartesianIndices(F))
        @test abs(qsum - Float64(p.q) * sum(Float64, p.weight)) <= 256eps(T) * qsum
        weights = H._tg_weights(g)
        power = sum(eachindex(p.weight)) do i
            gather = H._tg_gather(g, F, H._tg_shape(g, A.state.x[i], weights), weights)
            Float64(p.q) * p.weight[i] * dot(gather, A.state.v[i])
        end
        @test abs(sum(work) - power) <= 256eps(T) * max(1.0, sum(abs, work))
    end
    println(
        "Held out ",
        (T, n, m, l, δ, R0),
        " maximum normalized defect=",
        err,
        " eps=",
        err / eps(T),
    )
end
@testset "Discrete toroidal rotation covariance and independent volume integrals" begin
    for T in (Float32, Float64),
        cfg in ((3, 4, 5, 2, 1.2), (5, 11, 8, -3, 2.75), (8, 19, 13, 5, 3.5))

        heldout(T, cfg...)
    end
end
end
