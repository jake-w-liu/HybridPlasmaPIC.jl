# Run from a matching private checkout with one Julia and BLAS thread.
using HybridPlasmaPIC, Serialization, Test, LinearAlgebra
const H = HybridPlasmaPIC
const Q = Rational{BigInt}
include(joinpath(pwd(), "test/support/TestSupport.jl"))
using .TestSupport
let src = read(joinpath(pwd(), "test/raycon/annulus_feedback.jl"), String)
    block(a, b) = a * split(split(src, a)[2], b)[1]
    include_string(@__MODULE__, block("function setup(", "@testset"))
    include_string(@__MODULE__, block("function plasma(", "@testset"))
end
function common(T, mode, deposition, scale, span)
    count = mode === :single ? 1 : 2
    case = setup((count == 1 ? [DEUTERIUM] : HALVES)...; T)
    pe = T(Q(case.base.T[1]) / ions(setup(DEUTERIUM)).ray.temperature)
    species = [beams(case, 1, 1, 1 / count, pe) for _ = 1:count]
    receiver = mode === :single ? ions : (mode === :multi ? one_of : joint)
    opts = (; lnE20 = scale, scale = exp(-scale) / 2, sigma_span = span, deposition)
    return plasma(
        case,
        species,
        pe;
        rf_heating = electrons(case; opts...),
        ion_rf_heating = receiver(case; opts...),
    )
end
function timed(name, f)
    result = @timed f()
    println((;
        name,
        time = result.time,
        bytes = result.bytes,
        gc = result.gctime,
        peak = Sys.maxrss(),
    ))
    return result.value
end
function run(mode, output)
    @show VERSION pathof(H) BLAS.get_num_threads() Threads.nthreads() mode
    mkpath(output)
    @testset "Fresh historical Raycon maps and restart" begin
        for (T, receiver) in ((Float64, :single), (Float32, :multi), (Float64, :joint)),
            deposition in (:midpoint, :resolved)

            name = joinpath(output, string(T, "-", receiver, "-", deposition))
            raw = name * ".raw"
            arc = name * ".arc"
            fresh() = common(T, receiver, deposition, -32.0, 0.005)
            println((; name, mode))
            flush(stdout)
            if mode == "write"
                state = timed(:build, fresh)
                timed(:advance, () -> step!(state..., T(STEP)))
                report = timed(:diag, () -> toroidal_annulus_diagnostics(state...))
                @test iszero(report.accounting_defect)
                @test report.rf_heating.cumulative_work > 0
                timed(:raw, () -> save_checkpoint(raw, state...))
                timed(:archive, () -> archive_run(arc, state...))
                @show filesize(raw) filesize(arc)
            else
                a = timed(:build, fresh)
                b = fresh()
                timed(:load, () -> load_checkpoint!(a..., raw))
                timed(:unarchive, () -> load_archive!(b..., arc))
                saved = deserialize(raw)
                for state in (a, b)
                    @test isempty(
                        differences(contents(H._checkpoint_state(state...)), contents(saved)),
                    )
                    timed(:advance, () -> step!(state..., T(STEP)))
                    report = timed(:diag, () -> toroidal_annulus_diagnostics(state...))
                    @test iszero(report.accounting_defect)
                end
                @test isempty(differences(saved_state(a...), saved_state(b...)))
            end
            flush(stdout)
        end
    end
end
run(ARGS...)
