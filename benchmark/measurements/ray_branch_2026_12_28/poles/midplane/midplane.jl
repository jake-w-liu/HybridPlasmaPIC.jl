using HybridPlasmaPIC, HybridPlasmaPIC.Raycon, LinearAlgebra, Test
BLAS.set_num_threads(1)
const H = HybridPlasmaPIC
const R = H.Raycon
@show VERSION pathof(H) Threads.nthreads() BLAS.get_num_threads()
function varied(model, freq; fraction = 0.48, kphi = 0.0)
    p = cmod_parameters(; model)
    RayconProblem(;
        p.eq,
        p.amass,
        p.acharge,
        n0 = [1.0, 1.0 - fraction, 0.5fraction] .* 1e20,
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
function recalculate(p, tr)
    y = tr.y[:, end]
    A = tr.zdot[1] * tr.zddot[3] - tr.zdot[3] * tr.zddot[1]
    iszero(A) && return nothing
    eqv, epv = tr.zdot ./ sqrt(abs(A)), tr.zddot ./ sqrt(abs(A))
    z = copy(y)
    for it = 1:31
        c = R._detU_core(p, Tuple(z); need2nd = true)
        dz = R._osculating(c, eqv, epv).zinzst
        z .+= dz
        if all(i -> abs(dz[i]) <= 1e-4 * abs(z[i]), eachindex(z)) && it > 1
            coeff = R._conversion_coefficients(p, Tuple(z), Tuple(y))
            coeff.hyperbola_ok && coeff.transmitted_ok || return nothing
            return (; it, z, y, coeff)
        end
    end
    return nothing
end
function events()
    proposals = launches = events = candidates = 0
    for model in (:cld2x2, :cld3x3)
        nfound = 0
        for s in (0.55, 0.7, 0.85, 0.9, 0.95, 0.45, 0.4, 0.35, 0.25),
            freq in (55:1:85),
            fraction in (0.48, 0.25, 0.1)

            proposals += 1
            p = varied(model, freq; fraction)
            try
                kwargs = (; s, theta = 0.0, kr = -31.5, kz = 0.0)
                y = launch_ray(p; kwargs...)
                launches += 1
                tr = integrate_ray(p, y, 0, 0.02; max_steps = 150)
                tr.status == :conversion_event || continue
                events += 1
                all(iszero, tr.y[[2, 4], :]) || continue
                candidates += 1
                pick = recalculate(p, tr)
                pick === nothing && continue
                answer = analyze_conversion(p, tr.y[:, end], tr.zdot, tr.zddot)
                @show model s freq fraction answer.converged pick.it pick.y pick.z pick.coeff.transmitted pick.coeff.tau^2
                @show abs(dispersion_U(p, collect(pick.coeff.transmitted)))
                for angle in (0.0, 1e-8, -1e-8)
                    w = trace_rays(
                        p;
                        kwargs...,
                        theta = angle,
                        sigma_span = 0.020,
                        max_conversions = 1,
                        amplitude = true,
                        W0 = [0.0 0.0; 0.0 -900.0],
                        damping = false,
                    )
                    @show angle getproperty.(w.amplitude, :status) length(w.conversions) map(
                        z -> isempty(z.lnP) ? NaN : exp(last(z.lnP)),
                        w.amplitude,
                    )
                end
                flush(stdout)
                nfound += 1
                nfound >= 3 && break
            catch err
                err isa Union{DomainError,ArgumentError,ErrorException} || rethrow()
            end
        end
    end
    @show proposals launches events candidates
end
events()
