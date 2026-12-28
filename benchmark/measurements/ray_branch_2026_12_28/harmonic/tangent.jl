using HybridPlasmaPIC, LinearAlgebra, Test
using HybridPlasmaPIC.Raycon
const R = HybridPlasmaPIC.Raycon
function tangent(kp; tref = 0.03, z = -0.13)
    c = cmod_parameters()
    r = c.eq.r0
    rho, theta = R._poloidal_coords(c.eq, r, z)
    g = R.magnetic_geometry(c.eq, rho, theta)
    gr, gz = R._dmagnetic(c.eq, rho, theta)
    f = 2g.b * c.cnst.e / (3c.cnst.mp) / (2pi)
    make(kphi) = R.RayconProblem(;
        eq = c.eq,
        amass = [1 / 1836, 2.0, 3.0],
        acharge = [-1.0, 1.0, 1.0],
        n0 = [1.e20, 9.9e19, 1e18],
        na = fill(0.9, 3),
        nb = ones(3),
        t0 = [0.0, 0.0, tref],
        ta = fill(0.9, 3),
        tb = ones(3),
        freq = f,
        kphi,
    )
    p = make(0.0)
    st = R.stix_elements(p, r, z)
    a = (kp * p.cnst.c / p.omega)^2 - st.S
    kt = sqrt(st.D^2 / a - a) * p.omega / p.cnst.c
    function direction(beta)
        kn, kb = kt * cos(beta), kt * sin(beta)
        kr = kn * g.ener + kb * g.eber + kp * g.eper
        kz = kn * g.enez + kb * g.ebez + kp * g.epez
        kf = kn * g.enef + kb * g.ebef + kp * g.epef
        problem = make(kf)
        state = [r, z, kr, kz]
        v = R.trajectory_rhs(problem, state)
        return (; problem, state, slope = gr * v[1] + gz * v[2])
    end
    b = R._brent(x -> direction(x).slope, pi - 0.7, pi + 0.7)
    return direction(b)
end
function back(p, y, h, n)
    for i = 1:n
        k1 = R.trajectory_rhs(p, y)
        k2 = R.trajectory_rhs(p, y .- 0.5h .* k1)
        k3 = R.trajectory_rhs(p, y .- 0.5h .* k2)
        k4 = R.trajectory_rhs(p, y .- h .* k3)
        y = y .- h / 6 .* (k1 .+ 2 .* (k2 .+ k3) .+ k4)
    end
    return y
end
function run(kp, span, tref)
    d = tangent(kp; tref)
    p = d.problem
    y = back(p, d.state, span * 0.55 / 30, 30)
    @assert abs(R.dispersion_U(p, y)) < 1e-8
    function sample(tol, step)
        w = R.integrate_ray_amplitude(
            p,
            y,
            zeros(2, 2),
            0.0,
            span;
            initial_step = step,
            rtol = tol,
            atol = tol / 10,
            max_steps = 800,
        )
        (; w.status, n = length(w.sigma), Q = w.dep[3, end])
    end
    coarse = sample(1e-6, span)
    medium = sample(1e-8, span * 1e-7)
    fine = sample(1e-11, span * 1e-7)
    discrepancy = abs(coarse.Q - fine.Q) > 1e-5 || abs(medium.Q - fine.Q) > 2e-7
    println((; kp, span, tref, coarse, medium, fine, discrepancy))
    discrepancy && println((; y, p.freq, p.kphi, d.state, d.slope))
end
for kp in (0.01, 0.03, 0.1, 0.3, 1.0), span in (0.00025, 0.0005, 0.001), tref in (0.003, 0.03)
    run(kp, span, tref)
end
flush(stdout)
