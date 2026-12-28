using HybridPlasmaPIC, Test, LinearAlgebra
const H = HybridPlasmaPIC
const R = H.Raycon
const Q = Rational{BigInt}
function remake(c, args)
    (; u, p) = c
    return R.trace_rays(u, p; args..., amplitude = true)
end
function setup()
    r = H._tah_rf_ray_record(R.cmod_parameters())
    p = H._tah_rf_ray_problem((; r..., freq = 62e6, kphi = 0.0))
    p.t0[1] = 10.0
    u = PlasmaUnits(1e20, 1.0, p.cnst.mp, p.cnst.e, 4e-7 * pi, p.cnst.c)
    di = inertial_length(u)
    mesh = ToroidalAnnulusGrid(
        (3, 5, 3);
        R0 = 0.67 / di,
        r_inner = 0.005 / di,
        r_outer = 0.18 / di,
        T = Float64,
    )
    return (; u, p, di, mesh)
end
function variants()
    c = setup()
    (; u, p, di, mesh) = c
    for m in (0.5, -0.5), s in (0.48983856024558947, 0.4898407602455894), l in (0.0, -16.0, 16.0)
        args = (;
            s,
            m,
            theta = 0.0,
            kr = -31.5di,
            kz = 0.0,
            W0 = di^2 .* [5000.0 0.0; 0.0 5000.0],
            sigma_span = 0.016,
            max_conversions = 1,
            lnE20 = l,
        )
        trace = remake(c, args)
        t = only(trace.conversions).sigma
        a = first(trace.amplitude)
        @test length(trace.rays) == length(trace.amplitude) == 2
        @test all(w -> w.status === :end_of_span && issorted(w.sigma), trace.amplitude)
        k = searchsortedlast(a.sigma, t)
        @test a.sigma[k-1] == a.sigma[k] == t && a.inkspace[k-1] && !a.inkspace[k]
        @test a.dep[:, k-1] == a.dep[:, k]
        balance = sum(w -> exp(last(w.lnP) - l) + sum(w.dep[:, end]) / exp(l), trace.amplitude)
        @test abs(balance - 1) < 1e-12
        dose = sum(w -> Q(w.dep[2, end]), trace.amplitude) * Q(exp(-l))
        @test 0.23 < dose < 0.25
        receivers = ((ray_species = 2,), (ray_species = 3,))
        joint = (; receivers, launch_power = Q(1), calibration = Q(exp(-l)))
        for deposition in (:midpoint, :resolved)
            opts = (;
                ion_species = 2,
                population = 1,
                ion_power = 1.0,
                deposition_scale = exp(-l),
                deposition,
            )
            direct = raycon_annulus_ion_heating(mesh, u, p; opts..., args...)
            bound = raycon_annulus_ion_heating(mesh, u, p, trace; opts...)
            @test direct.node_power == bound.node_power
            maps, shares = H._tah_joint_ion_ray_maps(mesh, p, trace, joint, deposition)
            @test direct.node_power == maps[1]
            @test 3sum(maps[1]) == direct.annulus_power
            @test sum(shares.receivers[1]) == direct.annulus_power + direct.outside_power == dose
            @test sum(sum, shares.receivers) + shares.other + shares.unallocated == 1
        end
        bad = deepcopy(trace)
        bad.amplitude[1].inkspace[k] = true
        @test_throws "representation flags" H._tah_joint_ion_ray_maps(mesh, p, bad, joint)
        bad = deepcopy(trace)
        bad.amplitude[2].lnP[1] = nextfloat(bad.amplitude[2].lnP[1])
        @test_throws "split power" H._tah_joint_ion_ray_maps(mesh, p, bad, joint)
        println((; s, m, l, t, balance, dose = Float64(dose), rss = Sys.maxrss()))
        flush(stdout)
    end
end
@testset "Signed focussing launches, both policies, direct and joint" begin
    variants()
end
