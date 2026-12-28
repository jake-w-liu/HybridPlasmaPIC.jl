using HybridPlasmaPIC, HybridPlasmaPIC.Raycon, Test, LinearAlgebra
const R = HybridPlasmaPIC.Raycon
@show VERSION pathof(HybridPlasmaPIC) Threads.nthreads() BLAS.get_num_threads()
function traced()
    for (kphi, m) in ((9.25, 1), (9.5, 1), (-12.75, 1), (-12.5, 1), (10.0, 0), (-12.0, -1))
        p = cmod_parameters(; model = :cld3x3, kphi)
        for W0 in (nothing, zeros(2, 2), -200.0 * Matrix{Float64}(I, 2, 2)),
            damping in (false, true)

            result = try
                trace_rays(
                    p;
                    s = 0.97,
                    theta = 3.0,
                    kr = -31.5,
                    kz = 0.0,
                    m,
                    sigma_span = 0.02,
                    max_conversions = 1,
                    amplitude = true,
                    damping,
                    W0,
                )
            catch e
                @show kphi m W0 damping e
                continue
            end
            totals = [
                isempty(a.sigma) ? 0.0 : exp(a.lnP[end]) + sum(a.dep[:, end]) for
                a in result.amplitude
            ]
            println((;
                kphi,
                m,
                W0,
                damping,
                length = length(result.conversions),
                rays = [r.status for r in result.rays],
                status = [a.status for a in result.amplitude],
                totals,
                total = sum(totals),
                eta2 = [c.conversion.eta2 for c in result.conversions],
                beta = [c.conversion.beta for c in result.conversions],
            ))
        end
    end
end
traced()
