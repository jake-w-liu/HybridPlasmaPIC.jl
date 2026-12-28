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
function build(launch, deposition)
    case = setup(DEUTERIUM)
    pe = Float64(Q(case.base.T[1]) / ions(case).ray.temperature)
    species = [beams(case, 1, 1, 1.0, pe)]
    prob = H.Raycon.cmod_parameters(; kphi = launch === :outward ? -30.0 : -1.0)
    if launch === :narrow
        prob.t0 .= (3.0, 0.0, 0.03)
    end
    proc =
        launch === :outward ? (; theta = 2.0, m = -2, sigma_span = 1e-5) :
        (; s = 0.3, theta = 0.1, sigma_span = 0.01, W0 = zeros(2, 2))
    heat = electrons(
        (; case..., prob);
        proc...,
        deposition,
        feedback = (flux_surfaces = (0.5,), blend_span = (0.45, 0.55), poloidal_samples = 64),
    )
    return plasma(case, species, pe; rf_heating = heat)
end
function exercise(mode)
    @show VERSION pathof(H) BLAS.get_num_threads() Threads.nthreads() mode
    output = mkpath(joinpath(@__DIR__, "history"))
    @testset "Historical payload through a new branch or damping policy" begin
        for launch in (:outward, :narrow), deposition in (:midpoint, :resolved)
            @show launch deposition
            raw = joinpath(output, "$launch-$deposition.raw")
            arc = joinpath(output, "$launch-$deposition.arc")
            if mode == "write"
                state = build(launch, deposition)
                step!(state..., Float64(STEP))
                report = toroidal_annulus_diagnostics(state...)
                @show Float64(report.rf_heating.cumulative_work)
                @test iszero(report.accounting_defect)
                save_checkpoint(raw, state...)
                archive_run(arc, state...)
                @show filesize(raw) filesize(arc)
            else
                a, b = build(launch, deposition), build(launch, deposition)
                load_checkpoint!(a..., raw)
                load_archive!(b..., arc)
                saved = deserialize(raw)
                for state in (a, b)
                    @test isempty(
                        differences(contents(H._checkpoint_state(state...)), contents(saved)),
                    )
                    @test iszero(toroidal_annulus_diagnostics(state...).accounting_defect)
                    if launch === :outward
                        @test_throws ArgumentError step!(state..., Float64(STEP))
                        @test isempty(
                            differences(contents(H._checkpoint_state(state...)), contents(saved)),
                        )
                    else
                        step!(state..., Float64(STEP))
                        @test iszero(toroidal_annulus_diagnostics(state...).accounting_defect)
                    end
                end
                @test isempty(differences(saved_state(a...), saved_state(b...)))
            end
            flush(stdout)
        end
    end
end
@time exercise(ARGS[1])
