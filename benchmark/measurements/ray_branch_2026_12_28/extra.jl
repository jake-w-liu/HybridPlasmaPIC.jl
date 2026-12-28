using HybridPlasmaPIC, HybridPlasmaPIC.Raycon, Test, LinearAlgebra
const R = HybridPlasmaPIC.Raycon
@show VERSION pathof(HybridPlasmaPIC) Threads.nthreads() BLAS.get_num_threads()
function checkradius()
    for model in (:cld2x2, :cld3x3)
        p = cmod_parameters(; model)
        for r in (-0.75, -0.65, -0.58, -0.8)
            try
                y = adjust_to_dispersion(p, [r, 0.002, -31.5, 0.0])
                a = integrate_ray_amplitude(p, y, zeros(2, 2), 0, 0.0002)
                @show model r y dispersion_U(p, y) a.status a.dep[:, end]
            catch e
                @show model r e
            end
        end
    end
end
function checkdamp2()
    model = :cld2x2
    positive = total = 0
    worst = 0.0
    case = nothing
    for kphi in (-10.0, -1.0, -5.0, -12.0, 0.0),
        s in (0.4, 0.3, 0.5, 0.6),
        theta in (0.001, 0.1, 0.5, 1.0),
        temperature in (0.0001, 0.001, 0.01, 0.03, 0.1, 0.3, 1.0, 3.0)

        p = cmod_parameters(; model, kphi)
        p.t0 .= (0.0, 0.0, temperature)
        kr = -31.5
        m = 0
        y = try
            launch_ray(p; s, theta, kr, kz = 0.0, m)
        catch
            continue
        end
        a = try
            integrate_ray_amplitude(p, y, zeros(2, 2), 0, 0.01; max_steps = 600)
        catch
            continue
        end
        a.status in (:absorbed, :end_of_span, :left_domain) || continue
        total += 1
        rise, j = findmax(diff(a.lnP))
        if rise > 0
            positive += 1
            if rise > worst
                worst = rise
                case = (
                    kphi,
                    s,
                    theta,
                    temperature,
                    a.status,
                    rise,
                    j,
                    a.sigma[j:j+1],
                    a.lnP[j:j+1],
                    a.dep[:, j:j+1],
                    a.lnP[end],
                    sum(a.dep[:, end]) + exp(a.lnP[end]),
                )
            end
        end
    end
    @show model total positive worst case
end
function checkill()
    for (s, theta, kr, m, kphi) in
        ((0.9, 3.0, -31.5, -2, -10.0), (0.4, 3.0, -1000.0, 0, -10.0), (0.4, 3.0, -100.0, 0, -20.0))
        p = cmod_parameters(; model = :cld3x3, kphi)
        y = try
            launch_ray(p; s, theta, kr, kz = 0.0, m)
        catch e
            @show s theta kr m kphi e
            continue
        end
        c = R._disp_core(p, y...)
        k = y[3] * cos(theta) - y[4] * sin(theta)
        # 256-bit unexpanded determinant from the actual represented Stix values
        S, D, P = big.((c.st.S, c.st.D, c.st.P))
        n, b, z = big.((c.Nn, c.Nb, c.Np))
        A = [b^2+z^2-S (-n*b-im*D) (-n*z); (-n*b+im*D) n^2+z^2-S (-b*z); (-n*z) (-b*z) n^2+b^2-P]
        @show s theta kr m kphi k c.U norm(c.DD * c.pol) Float64(real(det(A)) / (n^2 + b^2 + z^2)^2)
        try
            a = integrate_ray_amplitude(p, y, zeros(2, 2), 0, 1e-8; max_steps = 50)
            @show a.status a.dep[:, end]
        catch e
            @show e
        end
    end
end
checkill()
checkradius()
checkdamp2()
