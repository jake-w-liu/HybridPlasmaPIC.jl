using HybridPlasmaPIC, LinearAlgebra, FFTW, Test
BLAS.set_num_threads(1)
FFTW.set_num_threads(1)
@assert startswith(pathof(HybridPlasmaPIC), pwd()) && precision(BigFloat) == 256
@show VERSION Threads.nthreads() BLAS.get_num_threads() pathof(HybridPlasmaPIC)
const STAGE = only(ARGS)
@assert STAGE in ("before", "shift", "scaled")
function waves(T, magnetic)
    ps = ParticleSet{2,T}[]
    n = (3, 3)
    g = FourierGrid(n, T.(n))
    d(x) = 2big(pi) / (3sqrt(big(3))) .* (circshift(x, -1) - circshift(x, 1))
    cset = T == Float32 ? (-15:5:10) : (-40:5:25)
    kept = bad = total = 0
    worst = 0.0
    for p in (1, 2, 6, 10), phase in (0, 1, 2), cc in cset, sign in (-1, 1)
        a = min(T(0.25), ldexp(sqrt(eps(T)), p))
        c = ldexp(one(T), cc)
        h = magnetic ? inv(c) : T(2)^10
        h * c * a > 10 && continue
        st = ImplicitEMPICStepper(
            g,
            CIC(),
            ps;
            c,
            nonlinear_rtol = zero(T),
            nonlinear_atol = 64eps(T),
        )
        seed = magnetic ? st.fields.B[2] : st.fields.E[3]
        fill!(seed, T(sign))
        seed[1, :] .+= sign * a
        seed[2, :] .-= sign * phase * a / 8
        init!(st, ps)
        E0, B0 = map(x -> BigFloat.(x[:, 1]), (st.fields.E[3], st.fields.B[2]))
        total += 1
        try
            step!(st, ps, h)
        catch e
            e isa ImplicitEMConvergenceError || rethrow()
            continue
        end
        kept += 1
        E1, B1 = map(x -> BigFloat.(x[:, 1]), (st.fields.E[3], st.fields.B[2]))
        rE =
            maximum(abs, E1 - E0 - h * BigFloat(c)^2 .* d((B1 + B0) / 2)) / st.last_report.scales[2]
        rB = maximum(abs, B1 - B0 - h .* d((E1 + E0) / 2)) / st.last_report.scales[3]
        score = Float64(max(rE, rB) / st.last_report.tolerance)
        if score > 1
            bad += 1
            bad <= 2 && println("MISS ", (; T, magnetic, p, phase, sign, c, h, score))
        end
        worst = max(worst, score)
    end
    println("WAVES ", (; T, magnetic, kept, bad, total, worst))
    return bad
end
function weak(T)
    ps = ParticleSet{2,T}[]
    tiny = nextfloat(zero(T))
    bad = kept = total = 0
    worst = 0.0
    for mult in (1, 2, 3, 7, 31, 1023),
        L in T.((24, 48, 384)),
        sign in (-1, 1),
        e in (0, -3, -12, -24)

        c = ldexp(one(T), (T === Float32 ? 72 : 537) + e)
        st = ImplicitEMPICStepper(
            FourierGrid((3, 3), (L, T(3))),
            CIC(),
            ps;
            c,
            nonlinear_rtol = 0,
            nonlinear_atol = 64eps(T),
            max_newton = 0,
        )
        st.fields.B[2][1, :] .= sign * mult * tiny
        init!(st, ps)
        E0, B0 = map(x -> BigFloat.(x[:, 1]), (st.fields.E[3], st.fields.B[2]))
        total += 1
        try
            step!(st, ps, one(T))
        catch e
            e isa ImplicitEMConvergenceError || rethrow()
            continue
        end
        kept += 1
        E1, B1 = map(x -> BigFloat.(x[:, 1]), (st.fields.E[3], st.fields.B[2]))
        m = (B0 + B1) / 2
        d = 2big(pi) / (L * sqrt(big(3))) .* (circshift(m, -1) - circshift(m, 1))
        r = maximum(abs, E1 - E0 - BigFloat(c)^2 .* d) / st.last_report.scales[2]
        score = Float64(r / st.last_report.tolerance)
        bad += score > 1
        worst = max(worst, score)
    end
    println("WEAK ", (; T, kept, bad, total, worst))
    return bad
end
@testset "Published Maxwell rows" begin
    for T in (Float32, Float64)
        missed = waves(T, true) + waves(T, false)
        @test STAGE == "before" ? missed > 0 : missed == 0
        missed = weak(T)
        @test STAGE == "scaled" ? missed == 0 : missed > 0
    end
end
