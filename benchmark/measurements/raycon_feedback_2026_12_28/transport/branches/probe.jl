using HybridPlasmaPIC, Test, LinearAlgebra
const H = HybridPlasmaPIC
const R = H.Raycon
const Q = Rational{BigInt}
const p = R.cmod_parameters(; model = :cld3x3)
const units = PlasmaUnits(1e20, 1.0, p.cnst.mp, p.cnst.e, 4e-7 * pi, p.cnst.c)
const di = inertial_length(units)
const launch = (;
    s = 0.4,
    theta = 0.001,
    kr = -31.5di,
    kz = 0.0,
    amplitude = true,
    max_conversions = 1,
    sigma_span = 0.02,
)
const mesh = ToroidalAnnulusGrid(
    (3, 5, 3);
    R0 = 0.67 / di,
    r_inner = 0.04 / di,
    r_outer = 0.14 / di,
    T = Float64,
)
const rec = ((ray_species = 2,), (ray_species = 3,))
const joint = (; receivers = rec, launch_power = Q(1), calibration = Q(1 // 2))
function prepare(t, mode, method)
    if mode === :electron
        return Float64(
            raycon_annulus_heating(
                mesh,
                p,
                t;
                electron_species = 1,
                electron_power = 1,
                deposition = method,
            ).annulus_power,
        )
    elseif mode === :ion
        b = raycon_annulus_ion_heating(
            mesh,
            units,
            p,
            t;
            ion_species = 2,
            population = 1,
            ion_power = 1,
            deposition_scale = 0.5,
            deposition = method,
        )
        return Float64(b.annulus_power + b.outside_power)
    end
    _, shares = H._tah_joint_ion_ray_maps(mesh, p, t, joint, method)
    return Float64(shares.other)
end
function damaged(t, kind)
    b = deepcopy(t)
    r, w = b.rays[2], b.amplitude[2]
    if kind === :rising
        w.lnP[end] = first(w.lnP) + 1
    elseif kind === :extinct
        w.lnP[2] = -Inf
    else
        b.amplitude[2] = (;
            w...,
            sigma = w.sigma[1:1],
            y = w.y[:, 1:1],
            W = w.W[:, 1:1],
            lnE2 = w.lnE2[1:1],
            lnP = w.lnP[1:1],
            phase = w.phase[1:1],
            dep = w.dep[:, 1:1],
            inkspace = [false],
            nmaslov = 0,
            status = kind === :falsely_absorbed ? :absorbed : :end_of_span,
        )
        if kind === :both_cut
            b.rays[2] = (; r..., sigma = r.sigma[1:1], y = r.y[:, 1:1])
        end
    end
    return b
end
function probe()
    @testset "A182 transmitted power and end of span" begin
        for temp in ((1.1, 0.0, 0.0), (1.1, 0.1, 0.1)), method in (:midpoint, :resolved)
            p.t0 .= temp
            t = R.trace_rays(units, p; launch...)
            println((;
                temp,
                method,
                geometry = [(x.parent, first(x.sigma), last(x.sigma), x.status) for x in t.rays],
                waves = [
                    (last(x.sigma), x.status, x.dep[:, end], first(x.lnP), last(x.lnP)) for
                    x in t.amplitude
                ],
            ))
            @test length(t.rays) == 2 &&
                  length(t.conversions) == 1 &&
                  all(x -> x.status === :end_of_span, t.rays)
            @test all(x -> x.status === :end_of_span, t.amplitude)
            for owner in (:electron, :ion, :joint)
                original = prepare(t, owner, method)
                @test isfinite(original)
                for kind in (:both_cut, :falsely_absorbed, :rising, :extinct, :amp_cut)
                    wrong = damaged(t, kind)
                    err = try
                        result = prepare(wrong, owner, method)
                        println((;
                            temp,
                            method,
                            owner,
                            kind,
                            original,
                            accepted = result,
                            delta = result - original,
                        ))
                        nothing
                    catch e
                        println((; temp, method, owner, kind, refused = string(e)))
                        e
                    end
                    @test err isa ArgumentError
                end
            end
            flush(stdout)
        end
    end
end
println((;
    VERSION,
    cpu = Sys.CPU_NAME,
    path = pathof(H),
    threads = Threads.nthreads(),
    blas = BLAS.get_num_threads(),
))
probe()
