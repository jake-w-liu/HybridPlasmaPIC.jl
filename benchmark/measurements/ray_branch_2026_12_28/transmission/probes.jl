using HybridPlasmaPIC, LinearAlgebra, Test
using HybridPlasmaPIC.Raycon
const R = HybridPlasmaPIC.Raycon
const species = (:amass, :acharge, :n0, :na, :nb, :t0, :ta, :tb)
function replacecase(p; ns = 3, kw...)
    ss = (; (f => getproperty(p, f)[1:ns] for f in species)...)
    RayconProblem(; p.cnst, p.eq, p.freq, p.kphi, p.model, ss..., kw...)
end
function emptyrow()
    p = cmod_parameters()
    r, z = 0.71, -0.05
    freq = stix_elements(p, r, z).omc[end] / (2pi)
    plus = replacecase(p; freq, n0 = [p.n0[1:2]; 0.0])
    minus = replacecase(p; freq, ns = 2)
    s0 = stix_elements(minus, r, z)
    s1 = stix_elements(plus, r, z)
    println(
        "zero density ",
        (;
            r,
            z,
            freq,
            omega = plus.omega,
            detuning = plus.omega - s1.omc[3],
            before = (s1.S, s1.D, s1.P),
            expected = (s0.S, s0.D, s0.P),
        ),
    )
    try
        println(
            "dispersion ",
            dispersion_U(minus, [r, z, -30.0, 0.0]),
            " ",
            dispersion_U(plus, [r, z, -30.0, 0.0]),
        )
    catch e
        println("error ", repr(e))
    end
    try
        q = replacecase(p; t0 = [3.0, -1.0, 0.0])
        println("negative temperature accepted ", plasma_profiles(q, 0.4).T)
    catch e
        println("negative temperature rejected ", repr(e))
    end
    flush(stdout)
end
function conversion_search()
    results = NamedTuple[]
    for model in (:cld2x2, :cld3x3),
        kphi in (-10.0, -4.0, 1.0, 9.25, 14.0),
        theta in (0.001, 0.9, 2.0, 2.7, 3.0, 4.3),
        s in (0.35, 0.67, 0.95)

        p = cmod_parameters(; model, kphi)
        args = (; s, theta, kr = -31.5, kz = 0.0, sigma_span = 0.018, max_conversions = 1)
        tr = try
            trace_rays(p; args...)
        catch e
            e isa Union{ArgumentError,DomainError} || rethrow()
            continue
        end
        for entry in tr.conversions
            cv = entry.conversion
            kv = last(cv.transmitted)
            c = R._disp_core(p, cv.transmitted...)
            det = R._launch_determinant(c)
            err = abs(c.U)
            inc = collect(cv.incoming)
            direction = collect(cv.saddle) - inc
            factor = dot(collect(cv.transmitted) - inc, direction) / sum(abs2, direction)
            record = (;
                model,
                kphi,
                s,
                theta,
                entry.ray,
                entry.sigma,
                err,
                det,
                factor,
                cv.tau,
                cv.eta2,
                cv.incoming,
                cv.transmitted,
                cv.saddle,
            )
            push!(results, record)
            if err > 1e-6 || factor < 0.5
                println("transmission suspect ", record)
                flush(stdout)
            end
        end
    end
    println("transmissions ", length(results))
    isempty(results) || println("worst ", argmax(x -> x.err, results))
    flush(stdout)
end
function rejected_inputs()
    mesh = ToroidalAnnulusGrid((3, 5, 3); R0 = 2, r_inner = 0.25, r_outer = 0.5, T = Float64)
    p = cmod_parameters()
    sig = [0.0, 1.0]
    geo = [2.35 2.45; zeros(3, 2)]
    g = (; status = :end_of_span, sigma = sig, y = geo)
    wave = (; g..., dep = [0.0 0.5; 0.0 0.2; 0.0 0.0])
    zerochild = (; status = :parent_absorbed)
    for (kind, tr) in (
        (
            :badchild,
            (rays = [g, (; g..., status = :max_steps, parent = 1)], amplitude = [wave, zerochild]),
        ),
        (:badflag, (rays = [g], amplitude = [(; wave..., inkspace = [NaN, 0.0])])),
        (:badcounter, (rays = [g], amplitude = [(; wave..., nmaslov = -1)])),
        (:baddep, (rays = [g], amplitude = [(; wave..., dep = [0.0 0.5; 0.0 -0.1; 0.0 0.0])])),
    )
        try
            heating = raycon_annulus_heating(mesh, p, tr; electron_species = 1, electron_power = 1)
            println("history accepted ", kind, " ", heating.annulus_power)
        catch e
            println("history rejected ", kind, " ", repr(e))
        end
    end
    flush(stdout)
end
println((; VERSION, cpu = Sys.CPU_NAME, blas = BLAS.get_num_threads(), th = Threads.nthreads()))
emptyrow()
rejected_inputs()
conversion_search()
println("peak ", Sys.maxrss())
