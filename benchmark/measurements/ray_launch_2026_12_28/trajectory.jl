using HybridPlasmaPIC, LinearAlgebra, Test
using HybridPlasmaPIC.Raycon
const R = HybridPlasmaPIC.Raycon
function compare_launches()
    for model in (:cld2x2, :cld3x3)
        p = cmod_parameters(; model)
        unchanged = rejected = previously_rejected = rescued = changed = falsepositive = 0
        worst = highk = 0.0
        posk = 0
        for s in (0.4, 0.15, 0.1, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 0.97, 0.99),
            theta in (0.001, 0.1, 0.5, 1.0, 2.0, 3.0, -0.7, -1.5),
            kr in (-31.5, -50.0, -20.0, -40.0, -1.0, -100.0, -10.0, -25.0, -5.0)

            function f()
                try
                    launch_ray(p; s, theta, kr, kz = 0.0)
                catch e
                    e isa Union{DomainError,ArgumentError} || rethrow()
                    return nothing
                end
            end
            old = Base.ScopedValues.with(f, R._legacy_launch_replay => true)
            curr = f()
            if isnothing(old)
                @assert isnothing(curr)
                previously_rejected += 1
            elseif abs(dispersion_U(p, old)) < 1e-6
                if curr != old
                    changed += 1
                else
                    unchanged += 1
                end
            elseif isnothing(curr)
                rejected += 1
            else
                u = abs(dispersion_U(p, curr))
                u > 1e-6 ? (falsepositive += 1) : (rescued += 1)
                worst = max(worst, u)
                highk = max(highk, hypot(curr[3], curr[4]))
                posk += curr[3] * cos(theta) - curr[4] * sin(theta) > 0
            end
        end
        @show model unchanged rejected previously_rejected rescued changed falsepositive worst highk posk
        @test changed == falsepositive == posk == 0
        @test rescued == 13
        @test rejected == 26
        @test unchanged == (model === :cld2x2 ? 342 : 348)
    end
end
compare_launches()
function checktrace()
    launch = (; s = 0.4, theta = 2.0, kr = -31.5, kz = 0.0, max_conversions = 0, amplitude = true)
    for model in (:cld2x2, :cld3x3)
        p = cmod_parameters(; model)
        for sigma_span in (1e-5, 2e-3)
            function run(rtol)
                a = only(trace_rays(p; launch..., sigma_span, rtol, atol = rtol / 10).amplitude)
                (
                    a.status,
                    last(a.sigma),
                    length(a.sigma),
                    maximum(v -> abs(dispersion_U(p, v)), eachcol(a.y)),
                    sum(a.dep[:, end]) + exp(last(a.lnP)) - 1,
                    a.dep[1, end],
                    a.y[:, end],
                )
            end
            @show model sigma_span
            @show Base.ScopedValues.with(() -> run(1e-6), R._legacy_launch_replay => true)
            ref = run(1e-12)
            @show ref
            for tol in (1e-4, 1e-6, 1e-8, 1e-10)
                a = run(tol)
                @show tol a abs(a[6] - ref[6]) norm(a[7] - ref[7])
            end
        end
    end
end
checktrace()
