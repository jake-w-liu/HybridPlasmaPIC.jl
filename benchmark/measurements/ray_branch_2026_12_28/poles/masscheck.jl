using HybridPlasmaPIC, HybridPlasmaPIC.Raycon, LinearAlgebra, Test
const R = HybridPlasmaPIC.Raycon
@show VERSION pathof(HybridPlasmaPIC) Threads.nthreads() BLAS.get_num_threads()
@testset "Explicit upstream constants keep the normalized species mass" begin
    s = cmod_parameters()
    c = s.cnst
    for mi in (c.mp, 2c.mp, 4c.mp)
        u = PlasmaUnits(1e20, 7.9, mi, c.e, 4e-7 * pi, c.c)
        di = inertial_length(u)
        p = RayconProblem(
            u;
            r0 = s.eq.r0 / di,
            b0 = s.eq.b0 / u.B0,
            s.eq.q0,
            s.eq.iaspr,
            s.eq.elong,
            amass = s.amass .* (s.cnst.mp / mi),
            s.acharge,
            n0 = s.n0 ./ u.n0,
            s.na,
            s.nb,
            t0 = s.t0 ./ (u.mi * alfven_speed(u)^2 / (1000u.e)),
            s.ta,
            s.tb,
            omega = s.omega / gyrofrequency(u),
            kphi = s.kphi * di,
            cnst = c,
        )
        rate = stix_elements(p, 0.75, 0.0).omc
        reference = stix_elements(s, 0.75, 0.0).omc
        actual = HybridPlasmaPIC._tah_raycon_ion_species(Float64, u, p, 2)
        @show mi p.amass actual rate ./ reference
        @test p.amass ≈ s.amass
        @test rate ≈ reference
        @test actual == (1.0, 2 * c.mp / mi)
        s0 = (; s = 0.4, theta = 0.001, kr = -31.5, kz = 0.0)
        expected = launch_ray(s; s0...)
        result = try
            launch_ray(u, p; s0..., kr = s0.kr * di) .* [di, di, 1 / di, 1 / di]
        catch e
            @show e
            fill(NaN, 4)
        end
        @show result expected
        @test result ≈ expected rtol = 1e-10
    end
end
