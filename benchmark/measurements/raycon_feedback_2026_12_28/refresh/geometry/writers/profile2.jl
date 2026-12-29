using HybridPlasmaPIC, LinearAlgebra, Test, Profile
include(joinpath(pkgdir(HybridPlasmaPIC), "benchmark", "raycon_history.jl"))
const R = H.Raycon
@show VERSION pkgdir(H) BLAS.get_num_threads() Threads.nthreads()
@assert VERSION == v"1.13.5" && BLAS.get_num_threads() == Threads.nthreads() == 1
flush(stdout)
function oh(f, label)
    s = @timed f()
    println(label, " ", (s.time, s.bytes, s.gctime, s.compile_time, Sys.maxrss()))
    flush(stdout)
    s.value
end
function trace_problem(ray, heat, moments)
    base = H._tah_rf_ray_problem(ray.problem)
    samples = H._tah_ion_rf_si_samples(heat, moments)
    electron = H._tah_rf_profile_correction(
        ray,
        base,
        ray.electron_species,
        [(n, te) for (n, _, te) in samples],
    )
    ion = H._tah_rf_profile_correction(
        ray,
        base,
        heat.ray_species,
        [(n, ti) for (n, ti, _) in samples],
    )
    R._with_flux_profiles(base, electron, ion)
end
function split(tr, prob)
    y0 = first(tr.rays).y[:, 1]
    @show size(first(tr.rays).y)
    geo = oh("geometric") do
        R.integrate_ray(prob, y0, 0.0, 8e-3; rtol = 1e-9, atol = 1e-10, detect_conversion = false)
    end
    amp = oh("amplitude") do
        R.integrate_ray_amplitude(
            prob,
            y0,
            R.antenna_focusing(prob, y0),
            0.0,
            8e-3;
            rtol = 1e-9,
            atol = 1e-10,
        )
    end
    for p in (y0, amp.y[:, end])
        g = R.magnetic_geometry(prob.eq, R._poloidal_coords(prob.eq, p[1], p[2])...)
        oh("stix_1000") do
            for i = 1:1000
                R._stix_local(prob, g)
            end
        end
        oh("core_1000") do
            for i = 1:1000
                R._disp_core(prob, p[1], p[2], p[3], p[4]; need1st = true)
            end
        end
        oh("core2_1000") do
            for i = 1:1000
                R._disp_core(prob, p[1], p[2], p[3], p[4]; need1st = true, need2nd = true)
            end
        end
    end
end
function group(st, saved)
    phase = H._tah_ion_rf_receiver(saved.ion_rf_phase)
    available = fill(one(H._CompositeQ), size(phase.pending))
    for i = 1:3
        groups = oh("group") do
            H._tah_ion_rf_group!(Dict{Int,Vector{Int}}(), only(st.owners), st.mesh, available)
        end
    end
end
function hot()
    st = live(setup(), 8, 4; warm = true, deposition = :resolved)
    saved = deserialize(joinpath(@__DIR__, "old-8.raw"))
    heat = st.ion_rf_heating
    ray = heat.ray
    prob = trace_problem(ray, heat, saved.ion_rf_phase.moments)
    trace() = R.trace_rays(
        prob;
        H._tah_rf_launch_inputs(ray.launch)...,
        kr = ray.launch.kr / inertial_length(setup().units),
        amplitude = true,
    )
    # Use the production normalized trace for profiles.
    trace_norm() = H._tah_rf_run_trace(ray, prob)
    for i = 1:2
        tr = oh(trace, "all")
        split(tr, prob)
        tr = oh(trace_norm, "normalized")
        serialize(joinpath(@__DIR__, "trace-$i.txt"), tr)
    end
    group(st, saved)
    GC.gc(true)
    Profile.Allocs.clear()
    Profile.Allocs.@profile sample_rate = 0.005 trace_norm()
    stats = Profile.Allocs.fetch()
    d = Dict{Tuple{Symbol,Int},Int}()
    totals = Dict{Symbol,Int}()
    for a in stats.allocs
        k = findfirst(f -> occursin("raycon_", String(f.file)), a.stacktrace)
        isnothing(k) && continue
        frame = a.stacktrace[k]
        key = (frame.func, frame.line)
        d[key] = get(d, key, 0) + a.size
        totals[frame.func] = get(totals, frame.func, 0) + a.size
    end
    @show length(stats.allocs) sum(values(totals))
    for (fn, sz) in sort(collect(totals); by = last, rev = true)[1:min(end, 20)]
        println(fn, " ", sz)
    end
    for (fn, sz) in sort(collect(d); by = last, rev = true)[1:min(end, 28)]
        println(fn, " ", sz)
    end
    flush(stdout)
    Profile.clear()
    Profile.@profile for i = 1:22
        trace_norm()
    end
    open(joinpath(@__DIR__, "prof.txt"), "w") do io
        Profile.print(io; format = :flat, sortedby = :count, mincount = 20)
    end
end
hot()
