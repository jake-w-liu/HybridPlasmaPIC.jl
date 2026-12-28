using HybridPlasmaPIC, HybridPlasmaPIC.Raycon, Test, LinearAlgebra
const R = HybridPlasmaPIC.Raycon
@show VERSION pathof(HybridPlasmaPIC) Threads.nthreads() BLAS.get_num_threads()
function study_second()
    for n in (1e15, 1e17, 1e18)
        p = cmod_parameters(; kphi = -1.0)
        p.t0 .= (0.0, 0.0, 0.0)
        for (name, value) in zip(
            (:amass, :acharge, :n0, :na, :nb, :t0, :ta, :tb),
            (6.0, 2.0, n, 0.7, 3.0, 0.03, 1.0, 1.0),
        )
            push!(getfield(p, name), value)
        end
        y = launch_ray(p; s = 0.3, theta = 0.1, kr = -31.5, kz = 0.0)
        for tol in (1e-4, 1e-6, 1e-8, 1e-10, 1e-12)
            probe() =
                integrate_ray_amplitude(p, y, zeros(2, 2), 0, 0.01; rtol = tol, atol = tol / 10)
            for (legacy, a) in (
                (true, Base.ScopedValues.with(probe, R._legacy_branch_replay => true)),
                (false, probe()),
            )
                println((;
                    n,
                    tol,
                    legacy,
                    nsteps = length(a.sigma),
                    a.status,
                    gain = maximum(diff(a.lnP)),
                    depth = -last(a.lnP),
                    loss = a.dep[4, end],
                    closure = sum(a.dep[:, end]) + exp(last(a.lnP)),
                ))
            end
        end
    end
end
function perf()
    p = cmod_parameters()
    y = launch_ray(p; s = 0.4, theta = 0.001, kr = -31.5, kz = 0.0)
    probe() = integrate_ray_amplitude(p, y, zeros(2, 2), 0, 0.005)
    function series(legacy)
        Base.ScopedValues.with(R._legacy_branch_replay => legacy) do
            times = Float64[]
            bytes = Int[]
            for j = 1:40
                sample = @timed probe()
                j <= 5 && continue
                push!(times, sample.time)
                push!(bytes, sample.bytes)
            end
            @show legacy sort(times)[18] sort(bytes)[18]
        end
    end
    @test Base.ScopedValues.with(probe, R._legacy_branch_replay => true).dep == probe().dep
    for l in (true, false, false, true)
        series(l)
    end
end
study_second()
perf()
@show Sys.maxrss()
