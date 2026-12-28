using HybridPlasmaPIC, HybridPlasmaPIC.Raycon, LinearAlgebra, Test, Printf
const H = HybridPlasmaPIC
const R = H.Raycon
BLAS.set_num_threads(1)
@show VERSION pathof(H) Threads.nthreads() BLAS.get_num_threads()
function varied(model, freq = 62; kphi = 0.0)
    p = cmod_parameters(; model)
    RayconProblem(;
        p.eq,
        p.amass,
        p.acharge,
        p.n0,
        p.t0,
        p.ta,
        p.tb,
        p.na,
        p.nb,
        model,
        freq = freq * 1e6,
        kphi,
    )
end
const launch = (; s = 0.55, theta = 0.0, kr = -31.5, kz = 0.0)
const W0 = [0.0 0.0; 0.0 -900.0]
function samplecase(model)
    p = varied(model)
    for f in (62, 63, 64)
        pp = varied(model, f)
        for theta in (0.0, 1e-8, -1e-8, 0.001)
            tr = trace_rays(
                pp;
                launch...,
                theta,
                sigma_span = 0.02,
                max_conversions = 1,
                amplitude = true,
                W0,
                damping = true,
            )
            println((;
                model,
                f,
                theta,
                status = map(a -> a.status, tr.amplitude),
                sigmas = map(a -> isempty(a.sigma) ? NaN : last(a.sigma), tr.amplitude),
                loss = map(a -> isempty(a.sigma) ? NaN : sum(a.dep[:, end]), tr.amplitude),
            ))
            flush(stdout)
        end
    end
    for theta in (0.1, 0.3, 0.5, 0.6, 1.0, 2.0)
        tr = trace_rays(
            p;
            launch...,
            theta,
            sigma_span = 0.012,
            max_conversions = 1,
            amplitude = true,
            W0,
            damping = true,
        )
        println((;
            model,
            theta,
            events = length(tr.conversions),
            geometric = map(a -> a.status, tr.rays),
            amplitude = map(a -> a.status, tr.amplitude),
            sigmas = map(a -> isempty(a.sigma) ? NaN : last(a.sigma), tr.amplitude),
        ))
        flush(stdout)
    end
    for (q, args) in (
        (p, (; launch..., sigma_span = 0.012, max_conversions = 1, W0, damping = false)),
        (
            cmod_parameters(; model),
            (;
                s = 0.4,
                theta = 0.001,
                kr = -31.5,
                kz = 0.0,
                sigma_span = 0.008,
                max_conversions = 0,
                damping = true,
            ),
        ),
        (
            cmod_parameters(; model),
            (;
                s = 0.4,
                theta = 0.001,
                kr = -31.5,
                kz = 0.0,
                sigma_span = 0.018,
                max_conversions = 1,
                damping = true,
            ),
        ),
    )
        go() = trace_rays(q; args..., amplitude = true)
        run(flag) = Base.ScopedValues.with(go, R._legacy_monitor_replay => flag)
        a, b = run(true), run(false)
        println((;
            model,
            q.kphi,
            args.max_conversions,
            old = map(x -> x.status, a.amplitude),
            new = map(x -> x.status, b.amplitude),
        ))
        stats = Dict(flag => [Float64[], Float64[]] for flag in (true, false))
        for flag in (true, false, false, true, true, false)
            GC.gc()
            measurement = @timed run(flag)
            push!(stats[flag][1], measurement.time)
            push!(stats[flag][2], measurement.bytes)
        end
        med(x) = sort(x)[2]
        old = med.(stats[true])
        current = med.(stats[false])
        println((; old, current, ratio = current ./ old))
        flush(stdout)
    end
end
for model in (:cld2x2, :cld3x3)
    samplecase(model)
end
@show Sys.maxrss() Base.gc_live_bytes()
