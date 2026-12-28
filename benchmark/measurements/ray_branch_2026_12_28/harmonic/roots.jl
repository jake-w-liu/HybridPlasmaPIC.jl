using HybridPlasmaPIC, LinearAlgebra
using HybridPlasmaPIC.Raycon
const R = HybridPlasmaPIC.Raycon
println((;
    VERSION,
    blas = BLAS.get_num_threads(),
    threads = Threads.nthreads(),
    pkg = pathof(HybridPlasmaPIC),
))
function trial(model, theta, kr, kphi; s = 0.4, m = 0)
    p = cmod_parameters(; model, kphi)
    wave = (; s, theta, kr, kz = 0.0, m)
    local y
    try
        y = launch_ray(p; wave...)
    catch e
        e isa ArgumentError || rethrow()
        return
    end
    core = R._disp_core(p, y...; need1st = true)
    krho = y[3] * cos(theta) - y[4] * sin(theta)
    dR = core.dU_vec[4] * cos(theta) - core.dU_vec[5] * sin(theta)
    S, D, P = big.((core.st.S, core.st.D, core.st.P))
    n, b, k = big.((core.Nn, core.Nb, core.Np))
    x = n^2 + b^2
    λ = k^2 - S
    residual = if model == :cld2x2
        (λ * (x + λ) - D^2) / (2λ + x)
    else
        (-(x + λ) * (S * x + P * λ) - D^2 * (x - P)) / (x + k^2)^2
    end
    problem = abs(residual) > 1e-4
    if problem || dR > 1e-4
        println((;
            model,
            theta,
            kr,
            kphi,
            s,
            m,
            krho,
            dR,
            core.U,
            err = Float64(residual),
            kpar = core.kp,
            problem,
        ))
    end
end
function launches()
    for model in (:cld2x2, :cld3x3),
        theta in (0.0, 0.0000000001, 0.001, 0.5, 1.0, 2.0, 3.0, pi, -pi / 2),
        kr in (-31.5, -1e3, -1e8, -1e9, -1e10, -1e12),
        kphi in (0.0, -1.0, -10.0, -30.0)

        trial(model, theta, kr, kphi)
    end
end
function transmission(model, theta, kphi, s, m)
    p = cmod_parameters(; model, kphi)
    st = (; s, theta, kr = -31.5, kz = 0.0, m)
    local y, t
    try
        y = launch_ray(p; st...)
        t = integrate_ray(p, y, 0, 0.02)
    catch e
        e isa ArgumentError || rethrow()
        return
    end
    t.status == :conversion_event || return
    local cv
    try
        cv = analyze_conversion(p, t.y[:, end], t.zdot, t.zddot)
    catch e
        e isa Union{ArgumentError,DomainError,ErrorException} || rethrow()
        return
    end
    is_valid(cv) || return
    f = norm(cv.incoming .- cv.transmitted) / norm(cv.incoming .- cv.saddle)
    fact = dot(cv.transmitted .- cv.incoming, cv.saddle .- cv.incoming) < 0 ? -f : f
    u = dispersion_U(p, cv.transmitted)
    a = dispersion_U(p, cv.incoming)
    if !isfinite(u) || abs(u) > 1e-6 || !(fact > 1)
        println((;
            model,
            theta,
            kphi,
            s,
            m,
            fact,
            u,
            a,
            cv.eta2,
            cv.saddle,
            cv.incoming,
            cv.transmitted,
        ))
    end
    return true
end
@time launches()
println("conversion sweep")
flush(stdout)
function transmissions()
    count = 0
    for model in (:cld2x2, :cld3x3),
        theta in (0.001, 0.25, 0.5, 0.8, 1.0, 1.4, 1.8, 2.0, 2.25, 2.8, 3.0),
        kphi in (-1.0, -5.0, -10.0, 10.0, -20.0),
        s in (0.3, 0.4, 0.5, 0.7, 0.97),
        m in (0, 1, -1)

        transmission(model, theta, kphi, s, m) === true && (count += 1)
    end
    println((; valid = count))
end
@time transmissions()
module Probe
include(joinpath(@__DIR__, "probe.jl"))
end
