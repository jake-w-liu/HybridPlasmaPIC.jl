using HybridPlasmaPIC, HybridPlasmaPIC.Raycon, LinearAlgebra, Serialization, Test
const H = HybridPlasmaPIC
const R = H.Raycon
BLAS.set_num_threads(1)
@show VERSION Threads.nthreads() BLAS.get_num_threads()
function setup(model, theta, deposition)
    p = cmod_parameters(; model)
    p = RayconProblem(;
        p.eq,
        p.amass,
        p.acharge,
        p.n0,
        p.t0,
        p.ta,
        p.tb,
        p.na,
        p.nb,
        model,
        freq = 62e6,
        kphi = 0.0,
    )
    units = cmod_units()
    di = inertial_length(units)
    mesh = ToroidalAnnulusGrid(
        (3, 5, 3);
        R0 = 0.67 / di,
        r_inner = 0.04 / di,
        r_outer = 0.14 / di,
        elongation = 1.6,
    )
    feedback = (
        flux_surfaces = (0.4,),
        blend_span = (0.1, 0.7),
        poloidal_samples = 64,
        deposition_scale = 1.0,
    )
    args = (;
        s = 0.55,
        theta,
        kr = -31.5di,
        kz = 0.0,
        sigma_span = 0.012,
        max_conversions = 1,
        W0 = [0.0 0; 0 -900.0] .* di^2,
    )
    heat = raycon_annulus_heating(
        mesh,
        units,
        p;
        args...,
        feedback,
        electron_species = 1,
        electron_power = 0.25,
        deposition,
    )
    base = plasma_profiles(p, 0.4)
    samples = [(base.n[1], base.T[1])]
    return (; mesh, heat, samples)
end
function history(mode, dir)
    mkpath(dir)
    @test mode in ("write", "read")
    for model in (:cld2x2, :cld3x3), theta in (0.3, 0.5), policy in (:midpoint, :resolved)
        path = joinpath(dir, "$model-$theta-$policy.bin")
        if mode == "write"
            (; mesh, heat, samples) = setup(model, theta, policy)
            density, power = H._tah_rf_trace_feedback(mesh, heat, samples)
            @test sum(power) == 1 / 4 && first(power) > 0
            serialize(path, (; mesh, heat, samples, density, power))
            println((; mode, model, theta, policy, power = Float64.(power)))
        else
            record = deserialize(path)
            (; mesh, heat, samples, density, power) = record
            run() = H._tah_rf_trace_feedback(mesh, heat, samples)
            current = run()
            old = Base.ScopedValues.with(run, R._legacy_monitor_replay => true)
            @test old == (density, power)
            @test first(current) != density && last(current) != power
            @test H._tah_rf_feedback_replay(mesh, heat, (; samples, density, power)) === nothing
            @test !R._legacy_monitor_replay[] && run() == current
            GC.gc()
            cost = @timed run()
            println((;
                mode,
                model,
                theta,
                policy,
                old = Float64.(power),
                current = Float64.(last(current)),
                cost.time,
                cost.bytes,
            ))
        end
        flush(stdout)
    end
end
@testset "Exact prior Raycon maps and power partitions" begin
    history(ARGS[1], ARGS[2])
end
