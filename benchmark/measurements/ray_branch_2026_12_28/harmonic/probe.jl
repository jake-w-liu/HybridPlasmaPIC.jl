using HybridPlasmaPIC, LinearAlgebra, Test
const H = HybridPlasmaPIC
const R = H.Raycon
const Q = Rational{BigInt}
include(joinpath(pwd(), "test", "models", "support", "heated_annulus.jl"))
println((; VERSION, threads = Threads.nthreads(), blas = BLAS.get_num_threads(), pkg = pathof(H)))
const h0 = 1 / 1024
function checkclock(T)
    mesh = ring(T)
    p = R.cmod_parameters()
    sigma = [0.0, 1.0]
    dep = [0.0 0.25; 0.0 0.0; 0.0 0.0]
    y = [2.3 2.4; 0.0 0.0; 0.0 0.0; 0.0 0.0]
    status = :end_of_span
    input = (; rays = [(; status)], amplitude = [(; sigma, y, dep, status)])
    heat = raycon_annulus_heating(
        mesh,
        p,
        input;
        electron_species = 1,
        electron_power = 1.0,
        launch_energy = 4h0,
    )
    st, species = annulus(T; rf_heating = heat)
    foreach(i -> step!(st, species, T(h0)), 1:3)
    before = toroidal_annulus_diagnostics(st).rf_heating
    increment = Q(eps(T(2h0))) / 2
    @assert H._tah_rf_elapsed_valid(st.rf_elapsed + increment, nothing, st.time, 3, st.last_dt)
    st.rf_elapsed += increment
    try
        after = toroidal_annulus_diagnostics(st).rf_heating
        println((;
            T,
            clock = :accepted,
            increment,
            delta = after.cumulative_work - before.cumulative_work,
            changed = after.launch_reservoir != before.launch_reservoir,
        ))
        step!(st, species, zero(T))
        println((; T, zero = :accepted, snapshot = H._checkpoint_state(st).rf_elapsed))
    catch err
        @show err
    end
end
function checkconvergence()
    c = R.cmod_parameters()
    for model in (:cld2x2, :cld3x3)
        p = R.RayconProblem(;
            eq = c.eq,
            amass = [1 / 1836, 2.0],
            acharge = [-1.0, 1.0],
            n0 = fill(1e20, 2),
            na = fill(0.9, 2),
            nb = ones(2),
            t0 = fill(3.0, 2),
            ta = fill(0.9, 2),
            tb = ones(2),
            freq = 60e6,
            kphi = -10.0,
            model,
        )
        y = R.launch_ray(p; s = 0.4, theta = 0.001, kr = -31.5, kz = 0)
        for rtol in (1e-6, 1e-7, 1e-8, 1e-9, 1e-10)
            try
                run = @timed R.integrate_ray_amplitude(
                    p,
                    y,
                    R.antenna_focusing(p, y),
                    0.0,
                    0.008;
                    rtol,
                    atol = 0.1rtol,
                    max_steps = 10000,
                )
                v = run.value
                println((;
                    model,
                    rtol,
                    run.time,
                    run.bytes,
                    v.status,
                    steps = length(v.sigma),
                    endpoint = last(v.sigma),
                    power = v.dep[:, end],
                    resid = maximum(t -> abs(R.dispersion_U(p, t)), eachcol(v.y)),
                ))
            catch err
                println((; model, rtol, err))
            end
        end
    end
end
checkconvergence()
flush(stdout)
for T in (Float32, Float64)
    checkclock(T)
end
