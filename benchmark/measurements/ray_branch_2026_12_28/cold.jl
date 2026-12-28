using HybridPlasmaPIC, HybridPlasmaPIC.Raycon, Test, LinearAlgebra
const R = HybridPlasmaPIC.Raycon
@show VERSION pathof(HybridPlasmaPIC) Threads.nthreads() BLAS.get_num_threads()
function detailed()
    for (kphi, s, theta, t) in (
        (-1.0, 0.3, 0.1, 0.03),
        (-10.0, 0.4, 0.001, 0.01),
        (-10.0, 0.4, 0.001, 0.03),
        (-10.0, 0.4, 0.001, 0.3),
        (-10.0, 0.4, 0.001, 3.0),
    )
        p = cmod_parameters(; kphi)
        p.t0 .= (0.0, 0.0, t)
        y = launch_ray(p; s, theta, kr = -31.5, kz = 0.0)
        for tol in (1e-4, 1e-6, 1e-8, 1e-10, 1e-12)
            a = integrate_ray_amplitude(p, y, zeros(2, 2), 0, 0.01; rtol = tol, atol = tol / 10)
            args = map(eachcol(a.y)) do state
                c = R._disp_core(p, state...)
                vth = sqrt(2000 * c.st.T[3] * p.cnst.e / (p.amass[3] * p.cnst.mp))
                (p.omega - c.st.omc[3]) / (abs(c.kp) * vth)
            end
            j = findfirst(<(0), args)
            @show (
                kphi,
                s,
                theta,
                t,
                tol,
                length(a.sigma),
                a.status,
                maximum(diff(a.lnP)),
                a.lnP[end],
                a.dep[3, end],
                minimum(abs, args),
                isnothing(j) ? nothing : args[(j-1):j],
            )
        end
    end
end
detailed()
