using Test, HybridPlasmaPIC, LinearAlgebra
const H = HybridPlasmaPIC
const R = H.Raycon
const Q = Rational{BigInt}
const nominal = R.cmod_parameters()
const units = PlasmaUnits(1e20, 7.9, nominal.cnst.mp, nominal.cnst.e, 4e-7 * pi, nominal.cnst.c)
const di = inertial_length(units)
const mesh = ToroidalAnnulusGrid(
    (3, 5, 3);
    R0 = 0.67 / di,
    r_inner = 0.04 / di,
    r_outer = 0.14 / di,
    T = Float64,
)
const names = (:s, :theta, :kr, :kz)
function assess(p, t)
    @test length(t.rays) == 1 + length(t.conversions) == length(t.amplitude)
    powered = filter(a -> a.status !== :parent_absorbed, t.amplitude)
    spent = map(1:3) do s
        sum(a -> Q(a.dep[s, end]), powered)
    end
    launched = exp(first(t.amplitude[1].lnP))
    total = sum(spent) + sum(w -> exp(last(w.lnP)), powered)
    @test Float64(total) ≈ launched rtol = 1e-9 atol = 1e-14
    for c in t.conversions
        cv = c.conversion
        @test abs2(cv.beta) + cv.tau^2 ≈ 1 atol = 1e-12
        @test cv.tau ≈ exp(-π * cv.eta2) rtol = 2eps()
    end
    for policy in (:midpoint, :resolved)
        # Direct summation of the final cumulative ordinates gives the
        # independent calibrated share, including outside absorption.
        single = raycon_annulus_ion_heating(
            mesh,
            units,
            p,
            t;
            ion_species = 2,
            population = 1,
            ion_power = 0.5,
            deposition_scale = 0.25,
            deposition = policy,
        )
        @test single.annulus_power + single.outside_power == spent[2] / 8
        @test 3sum(single.node_power) == single.annulus_power
        receivers = ((ray_species = 2,), (ray_species = 3,))
        c = (; receivers, launch_power = Q(1 // 2), calibration = Q(1 // 4))
        maps, partition = H._tah_joint_ion_ray_maps(mesh, p, t, c, policy)
        @test maps[1] == single.node_power
        @test sum.(partition.receivers) == spent[2:3] ./ 8
        @test partition.other == spent[1] / 8
        @test partition.unallocated == 1 // 2 - sum(spent) / 8
        if spent[1] > 0
            rf = raycon_annulus_heating(
                mesh,
                p,
                t;
                electron_species = 1,
                electron_power = 1.0,
                deposition = policy,
            )
            @test 0 <= rf.annulus_power <= 1
            @test H._tah_rf_integrated_power(mesh, rf.density) == rf.annulus_power
        end
    end
    println((;
        model = p.model,
        source = p.t0,
        launch = launched,
        total = Float64(total),
        rays = length(t.rays),
        status = map(a -> a.status, t.amplitude),
    ))
end
@testset "Converted histories and standalone energy" begin
    for model in (:cld2x2, :cld3x3)
        p = R.cmod_parameters(; model)
        for (T, n, span, seed) in (
            ((3.0, 3.0, 3.0), 3, 0.025, 0.0),
            ((1.1, 0.0, 0.0), 1, 0.02, log(2.0)),
            ((1.1, 0.0, 0.0), 0, 0.01, -Inf),
        )
            p.t0 .= T
            t = R.trace_rays(
                units,
                p;
                s = 0.4,
                theta = 0.001,
                kr = -31.5di,
                kz = 0.0,
                amplitude = true,
                max_conversions = n,
                sigma_span = span,
                lnE20 = seed,
            )
            assess(p, t)
        end
    end
end
println((; peak_bytes = Sys.maxrss()))
