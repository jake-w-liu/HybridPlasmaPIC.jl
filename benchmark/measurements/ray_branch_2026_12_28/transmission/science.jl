include(joinpath(pwd(), "benchmark/raycon_resolved.jl"))
println((;
    VERSION,
    cpu = Sys.CPU_NAME,
    threads = Threads.nthreads(),
    blas = BLAS.get_num_threads(),
    path = pathof(H),
))
flush(stdout)
const source_text = read("benchmark/raycon_absorption_reference.jl", String)
module WrongPolarization
include_string(@__MODULE__, replace(Main.source_text, "(a - b)^2" => "(a + b)^2"))
end
module WrongLandau
include_string(@__MODULE__, replace(Main.source_text, "(mirror^2 + landau^2)" => "(mirror^2)"))
end
module WrongIntensity
include_string(@__MODULE__, replace(Main.source_text, "2sqrt(pi)" => "sqrt(pi)"))
end
function new_controls()
    @testset "Independent sensitivity of received power" begin
        case = setup()
        mesh, heat = source(case, (3, 5, 3), Float64)
        trace = H.Raycon.trace_rays(case.units, case.problem; heat.ray.launch..., amplitude = true)
        nominal = only(trace.amplitude).dep[1, end]
        for mod in (
            RefRay,
            WrongPolarization.RayconReference,
            WrongLandau.RayconReference,
            WrongIntensity.RayconReference,
        )
            alternative = mod.integrate(mod.gains(), 16384)
            error = abs(nominal - alternative.electron)
            println((; mod, nominal, alternative.electron, error))
            @test (error <= 2e-7) == (mod === RefRay)
        end
    end
    @testset "Held out electron and ion temperatures" begin
        case = setup()
        Q = Rational{BigInt}
        mesh, _ = source(case, (3, 5, 3), Float64)
        ne, te, ti = case.density, 1.25case.temperature, 0.8case.temperature
        expected = reference(RefRay.gains(ne, te, ne, ti))
        for rule in (:midpoint, :resolved)
            ion = ion_source(mesh, case.units, case.problem; deposition = rule)
            moments = [(Q(1), Q(ti) / ion.ray.temperature, Q(te) / ion.ray.temperature)]
            nodes, shares = H._tah_ion_rf_trace_feedback(mesh, ion, moments)
            @test 3sum(nodes) == first(shares)
            @test sum(shares) == POWER
            actualI = Float64(sum(shares[1:2]) / POWER)
            @test abs(actualI - expected.ion) <= 2e-7
            ray = ion.ray
            base = H._tah_rf_ray_problem(ray.problem)
            el = H._tah_rf_profile_correction(ray, base, 1, [(ne, te)])
            heavy = H._tah_rf_profile_correction(ray, base, 2, [(ne, ti)])
            prob = H.Raycon._with_flux_profiles(base, el, heavy)
            tr = H._tah_rf_run_trace(ray, prob)
            w = only(tr.amplitude)
            @test w.status == :end_of_span
            @test abs(sum(w.dep[:, end]) + exp(last(w.lnP)) - 1) <= 1e-12
            @test abs(w.dep[1, end] - expected.electron) <= 2e-7
            @test w.dep[2, end] == actualI
            println((;
                rule,
                expected,
                actualI,
                actualE = w.dep[1, end],
                mapped = Float64(first(shares) / POWER),
                depsteps = length(w.sigma),
            ))
        end
    end
end
module Noise end
module Mixed end
# Keep independent probes running if a prior control raises. The whole job
# fails after all probes in that case.
let failed = 0
    for (name, task) in (
        (:controls, new_controls),
        (:coupled, coupled_main),
        (:feedback, main),
        (:resolved, resolved_main),
        (:noise, () -> Base.include(Noise, joinpath(pwd(), "benchmark/raycon_noise.jl"))),
        (
            :mixed,
            () -> Base.include(
                Mixed,
                joinpath(pwd(), "benchmark/measurements/raycon_power_2026_12_28/mixed.jl"),
            ),
        ),
    )
        try
            println("Start ", name)
            flush(stdout)
            Base.invokelatest(task)
        catch err
            failed += 1
            Base.showerror(stdout, err, catch_backtrace())
            println()
        end
        flush(stdout)
    end
    println("Peak ", Sys.maxrss())
    @assert iszero(failed)
end
