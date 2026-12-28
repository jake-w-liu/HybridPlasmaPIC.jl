module Recovered
using HybridPlasmaPIC, HybridPlasmaPIC.Raycon, LinearAlgebra, Test
const R = HybridPlasmaPIC.Raycon
function compare()
    misses = 0
    recovered = 0
    conversions = 0
    for model in (:cld2x2, :cld3x3),
        theta in (0.001, 0.25, 0.5, 0.8, 1.0, 1.4, 1.8, 2.0, 2.25, 2.8, 3.0),
        kphi in (-1.0, -5.0, -10.0, 10.0, -20.0),
        s in (0.3, 0.4, 0.5, 0.7, 0.97),
        m in (0, 1, -1)

        p = cmod_parameters(; model, kphi)
        f() = R.launch_ray(p; s, theta, kr = -31.5, kz = 0.0, m)
        err = try
            Base.ScopedValues.with(f, R._legacy_branch_replay => true)
            nothing
        catch err
            err isa ArgumentError || rethrow()
            err
        end
        err isa ArgumentError && occursin("could not bracket", err.msg) || continue
        misses += 1
        local y
        try
            y = f()
        catch err
            err isa ArgumentError || rethrow()
            continue
        end
        recovered += 1
        c = R._disp_core(p, y...; need1st = true)
        k = y[3] * cos(theta) - y[4] * sin(theta)
        g = -(c.dU_vec[4] * cos(theta) - c.dU_vec[5] * sin(theta)) / c.dU_vec[1]
        residue = norm(c.DD * c.pol)
        @test k <= 0 && abs(c.U) < 1e-6 && residue < 1e-6
        println((; model, theta, kphi, s, m, k, g, residue, c.U))
        t = R.integrate_ray(p, y, 0.0, 0.02)
        t.status == :conversion_event || continue
        cv = R.analyze_conversion(p, t.y[:, end], t.zdot, t.zddot)
        R.is_valid(cv) || continue
        conversions += 1
        @test abs(R.dispersion_U(p, cv.transmitted)) < 1e-6
        @test abs2(cv.beta) + cv.tau^2 ≈ 1 atol = 1e-12
        println((;
            recovered_conversion = true,
            model,
            theta,
            kphi,
            s,
            m,
            k,
            g,
            residue,
            c.U,
            cv.tau,
        ))
    end
    @show misses recovered conversions
end
@testset "Recovered launches outside the geometric-sampling search" begin
    compare()
end
flush(stdout)
end
