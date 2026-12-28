using HybridPlasmaPIC, LinearAlgebra, Test, Serialization
const H = HybridPlasmaPIC
const R = H.Raycon
const Q = Rational{BigInt}
println((;
    VERSION,
    cpu = Sys.CPU_NAME,
    threads = Threads.nthreads(),
    blas = BLAS.get_num_threads(),
))
let s = read("test/raycon/annulus_feedback.jl", String)
    include_string(
        @__MODULE__,
        "function setup(" * first(split(last(split(s, "function setup(")), "@testset")),
    )
end
function attempt(run, policy = nothing)
    try
        isnothing(policy) ? run() : Base.ScopedValues.with(run, policy => true)
    catch err
        err isa Union{ArgumentError,DomainError} || rethrow()
        return string(err)
    end
end
function trial()
    count = 0
    for model in (:cld2x2, :cld3x3), theta in (2.0, 4.3)
        prob = R.cmod_parameters(; model, kphi = 1.0)
        case = (; setup(DEUTERIUM)..., prob)
        sampled = R.plasma_profiles(prob, 0.4)
        samples = [(sampled.n[1], sampled.T[1])]
        for W0 in (nothing, zeros(2, 2)),
            dt in (5e-5, 2e-4, 1e-3),
            deposition in (:midpoint, :resolved)

            sigma_span = (theta == 2 ? 0.01204688 : 0.0106828) + dt
            heat = electrons(case; s = 0.67, theta, sigma_span, max_conversions = 1, W0, deposition)
            run = () -> H._tah_rf_trace_feedback(case.mesh, heat, samples)
            older = attempt(run, R._legacy_branch_replay)
            before = attempt(run, R._legacy_transmission_replay)
            now = attempt(run)
            replay = attempt(() -> H._tah_rf_replay_map(run, before, "migration", deposition))
            describe(x) = x isa Tuple ? Float64.(x[2][1:2]) : x
            oldvalid = before isa Tuple
            comparable = oldvalid && before != older && before != now
            ok = oldvalid && replay == first(before)
            println((;
                model,
                theta,
                dt,
                deposition,
                focused = W0 === nothing,
                oldvalid,
                comparable,
                ok,
                before = describe(before),
                now = describe(now),
                older = describe(older),
            ))
            flush(stdout)
            if comparable
                key = "intermediate-$(model)-$(theta)-$(dt)-$(W0===nothing)-$(deposition).raw"
                if "check" in ARGS
                    @assert deserialize(key) == before
                    @assert ok
                else
                    serialize(key, before)
                end
                count += 1
            end
        end
    end
    println((; count))
end
trial()
