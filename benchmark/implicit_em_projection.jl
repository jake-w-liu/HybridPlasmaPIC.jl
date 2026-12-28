# julia --startup-file=no --threads=1 --project=. benchmark/implicit_em_projection.jl
#
# A charge crosses the periodic seam and several cells in one step. A single fixed
# ion keeps this plasma neutral. In grid units dx = 1, Gauss fixes every nonzero
# longitudinal mode of E and Ampere fixes the mean. The only unknown left in the
# coupled midpoint equations is the electron endpoint velocity u.
#
# Use dense odd-grid trigonometric differentiation and a scalar bisection. The
# raw scatter does the particle work. The current from the two electric endpoints
# closes continuity and determines the field work. Their difference persists at
# tight nonlinear tolerances, even with vanishing transverse fields.
module LongitudinalSeam
using HybridPlasmaPIC, LinearAlgebra, Test
const n = 7
const x0, u0, fixed = 6.625, 5.375, 2.875
const h, mean0 = 0.5, 0.125
function weights(x)
    [max(0.0, 1 - abs(rem(j - x, n, RoundNearest))) for j = 0:n-1]
end
const D = [j == k ? 0.0 : (pi / n) * cospi(j - k) / sinpi((j - k) / n) for j = 0:n-1, k = 0:n-1]
# Fix the free DC mode by appending a row for the electric mean.
const L = [D ones(n); ones(1, n) 0.0]
density(x) = weights(fixed) - weights(x)
field(x, average) = (L\[density(x); n * average])[1:n]
const e0 = field(x0, mean0)
function predicted(u; sign = 1, dc = true)
    v = (u + u0) / 2
    x = mod(x0 + h * v, n)
    w = weights(x0 + h * v / 2)
    e = field(x, mean0 + (dc ? h * v / n : 0.0))
    mid = (e0 + e) / 2
    F = u - u0 + sign * h * dot(w, mid)
    raw, corrected = -v .* w, (e0 - e) / h
    wp, wc = h * dot(mid, raw), h * dot(mid, corrected)
    return (; u, x, e, mid, F, raw, corrected, wp, wc, defect = wp - wc)
end
function solve()
    lo, hi = 4.0, 7.0
    @assert predicted(lo).F < 0 < predicted(hi).F
    for _ = 1:60
        mid = (lo + hi) / 2
        if predicted(mid).F < 0
            lo = mid
        else
            hi = mid
        end
    end
    predicted((lo + hi) / 2)
end
function setup(T, tol, reduce_turns, component_forcing)
    g = FourierGrid((n,), (T(n),))
    p = [ParticleSet{1,T}(1; q, m = 1) for q in (-1, 1)]
    p[1].x[1] .= x0
    p[2].x[1] .= fixed
    p[1].v[1] .= u0
    foreach(s -> s.weight .= 1, p)
    st = ImplicitEMPICStepper(
        g,
        CIC(),
        p;
        mobile = [true, false],
        c = 1,
        nonlinear_atol = T(tol),
        nonlinear_rtol = 0,
        reduce_turns,
        component_forcing,
    )
    st.fields.E[1] .= mean0
    init!(st, p)
    return st, p
end
function trial(ref, T, tol, reduce_turns, component_forcing)
    build() = setup(T, tol, reduce_turns, component_forcing)
    st, p = build()
    @test maximum(abs, st.fields.E[1] - e0) <= 16eps(T)
    step!(st, p, T(h))
    diag = implicit_em_diagnostics(st, p)
    r = diag.last_report
    err = maximum((
        abs(only(p[1].x[1]) - ref.x),
        abs(only(p[1].v[1]) - ref.u),
        maximum(abs, st.fields.E[1] - ref.e),
        maximum(abs, st.fields.J[1] - ref.corrected),
        maximum(abs, st.fields.Jraw[1] - ref.raw),
    ))
    @test err <= 40tol
    @test maximum(abs, st.fields.rho_np1 - density(only(p[1].x[1]))) <= 16eps(T)
    @test all(iszero, st.fields.B) && all(iszero, Base.tail(st.fields.E))
    @test all(iszero, Base.tail(st.fields.J)) && all(iszero, Base.tail(st.fields.Jraw))
    @test all(iszero, Base.tail(p[1].v))
    @test diag.mobile == (true, false) && diag.current_time_offset == -h / 2
    du = Rational{BigInt}(only(p[1].v[1])) - Rational{BigInt}(u0)
    @test r.momentum_change == (du, 0, 0)
    @test only(p[2].x[1]) == fixed && all(v -> iszero(only(v)), p[2].v)
    @test maximum((r.gauss, r.continuity, r.magnetic_divergence)) <= 256eps(T)
    @test maximum((r.velocity_residual, r.electric_residual, r.magnetic_residual)) <= T(tol)
    @test abs(r.defects[3]) > 1e-3
    @test r.energy_change == sum(r.defects)
    for (value, expected) in (
        (r.delta_kinetic, ref.wp),
        (r.delta_field, -ref.wc),
        (r.particle_work, ref.wp),
        (r.raw_work, ref.wp),
        (r.current_work, ref.wc),
        (r.defects[3], ref.defect),
    )
        @test abs(value - expected) <= 100tol
    end
    println((;
        T,
        tol,
        reduce_turns,
        component_forcing,
        err,
        defect = Float64(r.defects[3]),
        other = Float64(r.energy_change - r.defects[3]),
    ))
    flush(stdout)
    if tol == 1e-12 || tol == 1e-5
        mktempdir() do dir
            raw, arc = joinpath(dir, "raw"), joinpath(dir, "archive")
            save_checkpoint(raw, st, p)
            archive_run(arc, st, p; rng_seed = 18034)
            step!(st, p, T(h / 2))
            for (restore!, path) in ((load_checkpoint!, raw), (load_archive!, arc))
                a, pa = build()
                restore!(a, pa, path)
                step!(a, pa, T(h / 2))
                for key in (:E, :B, :J, :Jraw, :rho_n, :rho_np1)
                    @test isequal(getfield(a.fields, key), getfield(st.fields, key))
                end
                for key in fieldnames(typeof(st.last_report))
                    @test isequal(getfield(a.last_report, key), getfield(st.last_report, key))
                end
                @test isequal(a.time[], st.time[]) && a.step[] == st.step[]
                for (b, c) in zip(pa, p), key in (:x, :v, :weight, :id, :tag)
                    @test isequal(getfield(b, key), getfield(c, key))
                end
            end
        end
    end
end
@testset "Gauss and continuity after multiple cells across a seam" begin
    ref = solve()
    lost = density(ref.x) - density(x0)
    distances = (
        wrong_sign = abs(predicted(ref.u; sign = -1).F),
        raw = maximum(abs, lost + h * D * ref.raw),
        missing_dc = maximum(abs, ref.e - predicted(ref.u; dc = false).e),
    )
    println((; ref.x, ref.u, ref.wp, ref.wc, ref.defect, distances))
    @test all(x -> x > 0.001, distances)
    @test abs(ref.defect) > 0.001
    @test abs(ref.F) < 1e-14
    @test maximum(abs, lost + h * D * ref.corrected) < 1e-14
    @test ref.x + n - x0 > 2 && ref.x < x0
    @test abs((ref.u^2 - u0^2) / 2 - ref.wp) < 1e-13
    @test abs((sum(abs2, ref.e) - sum(abs2, e0)) / 2 + ref.wc) < 1e-13
    for T in (Float32, Float64), reduce in (false, true), forcing in (false, true)
        for tol in (T == Float32 ? (1e-3, 1e-5) : (1e-7, 1e-10, 1e-12))
            trial(ref, T, tol, reduce, forcing)
        end
    end
end
end
