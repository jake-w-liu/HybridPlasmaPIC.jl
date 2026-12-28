using LinearAlgebra, Test, HybridPlasmaPIC, Random
using HybridPlasmaPIC.Raycon
const R = Raycon
const H = HybridPlasmaPIC
const Q = Rational{BigInt}
@show VERSION, pathof(H), BLAS.get_num_threads(), Threads.nthreads()
@assert VERSION == v"1.13.5" && BLAS.get_num_threads() == Threads.nthreads() == 1
const CMOD = cmod_parameters()
const LAUNCH = (s = 0.55, theta = 0.0, kr = -31.5, kz = 0.0)
const ARGUMENTS = (:cnst, :eq, :amass, :acharge, :n0, :na, :nb, :t0, :ta, :tb, :freq, :kphi, :model)
changed(; changes...) =
    RayconProblem(; (name => getfield(CMOD, name) for name in ARGUMENTS)..., changes...)
function midperp(prob, y)
    r = BigFloat(y[1])
    e = prob.eq
    δ = BigFloat(e.iaspr) * e.r0^2
    s = abs(r^2 - BigFloat(e.r0)^2) / (2δ)
    b = hypot(BigFloat(e.b0) * e.r0 / r, e.psin * (r^2 - BigFloat(e.r0)^2) / δ^2)
    n = BigFloat.(prob.n0) .* (1 .- BigFloat.(prob.na) .* s^2) .^ BigFloat.(prob.nb)
    q = BigFloat.(prob.acharge) .* prob.cnst.e
    m = BigFloat.(prob.amass) .* prob.cnst.mp
    wp2 = n .* q .^ 2 ./ (m .* prob.cnst.eps0)
    Om = q .* b ./ m
    w = BigFloat(prob.omega)
    F = 1 - sum(wp2 ./ (w .* (w .+ Om)))
    G = 1 - sum(wp2 ./ (w .* (w .- Om)))
    x = (BigFloat(prob.cnst.c) * y[3] / w)^2
    return (;
        nr = Float64(x),
        root = Float64(2F * G / (F + G)),
        gap = Float64(x - F - G),
        res = Float64((x * (F + G) / 2 - F * G) / (x - F - G)),
    )
end
function projected_saddle(p, z0, vel, acc)
    A = vel[1] * acc[3] - vel[3] * acc[1]
    v, a = vel ./ sqrt(abs(A)), acc ./ sqrt(abs(A))
    z = copy(z0)
    for k = 1:25
        c = R._detU_core(p, Tuple(z); need2nd = true)
        D = c.DD[1:2, 1:2]
        freduced = (; DD = D, G = map(g -> g[1:2, 1:2], c.G), U = real(det(D)))
        o = R._osculating(freduced, v, a)
        z .+= o.zinzst
        norm(o.zinzst) < 1e-10 && break
    end
    return Tuple(z)
end
function oracle()
    base = changed(model = :cld2x2, freq = 62e6, kphi = 0.0)
    full = changed(model = :cld3x3, freq = 62e6, kphi = 0.0)
    start = launch_ray(base; LAUNCH...)
    event = integrate_ray(base, start, 0, 0.012)
    for model in (base, full)
        y0 = event.y[:, end]
        c = analyze_conversion(model, y0, event.zdot, event.zddot)
        edge = midperp(model, c.transmitted)
        @show model.model, c.saddle, c.transmitted, c.tau^2, edge
        @test edge.gap * midperp(model, c.incoming).gap < 0 && abs(edge.res) < 1e-8
        z = projected_saddle(model, y0, event.zdot, event.zddot)
        co = R._conversion_coefficients(model, z, Tuple(y0))
        @show z, co.tau^2, co.eta2
        @test co.hyperbola_ok && co.transmitted_ok
        for t in (1e-6, 1e-8, 1e-10)
            path = integrate_ray(
                model,
                start,
                0,
                0.012;
                rtol = t,
                atol = t / 10,
                detect_conversion = false,
            )
            minima = [
                (i, path.sigma[i], path.y[3, i]) for
                i = 2:length(path.sigma)-1 if path.mon2[i-1] > path.mon2[i] < path.mon2[i+1]
            ]
            println("minima ", model.model, " ", t, " ", first(minima, min(length(minima), 4)))
            root = trace_rays(
                model;
                LAUNCH...,
                sigma_span = 0.012,
                max_conversions = 1,
                rtol = t,
                atol = t / 10,
                amplitude = true,
                damping = false,
                W0 = [0.0 0.0; 0.0 -900.0],
            )
            cv = only(root.conversions).conversion
            @test abs(midperp(model, cv.transmitted).res) < 1e-8
            @test abs2(cv.beta) + cv.tau^2 ≈ 1 atol = 2eps()
            @test sum(a -> exp(last(a.lnP)), root.amplitude) ≈ 1 atol = 8eps()
            println(
                "split ",
                model.model,
                " ",
                t,
                " kR=",
                cv.incoming[3],
                " power=",
                cv.tau^2,
                " states=",
                map(a -> a.status, root.amplitude),
                " errors=",
                map(ray -> maximum(abs(midperp(model, y).res) for y in eachcol(ray.y)), root.rays),
            )
        end
    end
end
oracle()
function perf()
    T = Float64
    for steps in (8, 256, 1024)
        boundaries = [(Q(i), Q(i)) for i = 1:steps-1]
        cost(x) = H._tah_ion_rf_release_clock(T, copy(x), Q(steps), T(steps), true)
        @assert cost(boundaries)
        bytes = @allocated cost(boundaries)
        dt = minimum((@elapsed cost(boundaries)) for _ = 1:3)
        @show steps, bytes, dt
    end
end
perf()
if isdefined(Main, :Feedback)
    F = Main.Feedback
    TS = Main.TestSupport
    @testset "historical split through raw and archive" begin
        p = R.cmod_parameters(; model = :cld3x3)
        p.t0 .= (1.1, 0.0, 0.0)
        base = R.plasma_profiles(p, 0.4)
        case = (; F.PLAIN..., prob = p)
        heat = F.electrons(case; sigma_span = 0.02, max_conversions = 1)
        n = base.n[1] / case.units.n0
        t = Float64(Q(base.T[1]) / F.KELVIN)
        fresh() = F.plasma(case, [F.beams(case, 1, 1, n, t)], n * t; rf_heating = heat)
        run = fresh()
        Base.ScopedValues.with(() -> step!(run..., F.STEP), R._legacy_midplane_replay => true)
        samples = run[1].rf_feedback.samples
        profile = H._tah_rf_profile_correction(heat.ray, p, 1, samples)
        old = Base.ScopedValues.with(
            () -> H._tah_rf_run_trace(heat.ray, R._with_electron_profile(p, profile)),
            R._legacy_midplane_replay => true,
        )
        @test length(old.conversions) == 1
        @test H._tah_rf_trace_feedback(case.mesh, heat, samples)[1] != run[1].rf_feedback.density
        TS.in_directory() do folder
            raw = joinpath(folder, "rawfile")
            archive = joinpath(folder, "archive")
            save_checkpoint(raw, run...)
            archive_run(archive, run...; rng_seed = 1)
            before = TS.saved_state(run...)
            step!(run..., F.STEP)
            after = TS.saved_state(run...)
            for (reader, path) in ((load_checkpoint!, raw), (load_archive!, archive))
                twin = fresh()
                reader(twin..., path)
                @test isempty(TS.differences(TS.saved_state(twin...), before))
                step!(twin..., F.STEP)
                @test isempty(TS.differences(TS.saved_state(twin...), after))
            end
        end
        @test !R._legacy_midplane_replay[]
    end
end
