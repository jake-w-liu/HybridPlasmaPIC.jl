# Static analysis with JET. A report shows a call that would fail or a name that does not exist.
using HybridPlasmaPIC, Test
import JET
const H = HybridPlasmaPIC

function count_reports(result)
    count = length(JET.get_reports(result))
    count > 0 && show(stdout, MIME"text/plain"(), result)
    return count
end

@testset "The package has no reports of its own" begin
    analyse(; options...) = JET.report_package(H; toplevel_logger = nothing, options...)
    @test count_reports(analyse(; target_modules = (H,))) == 0
    # Measured 2026-11-03 with JET 0.13.1: 86 reports on Julia 1.12.7 and 79 on 1.13.3, all in
    # Base and in other packages, mostly on the paths through Krylov, MPI and Serialization.
    JET_TOTAL_BASELINE = 86
    @test count_reports(analyse()) <= JET_TOTAL_BASELINE
end

@testset "Loading a saved run has known types, $T" for T in (String, SubString{String})
    @test count_reports(JET.report_call(load_run, Tuple{T})) == 0
end

@testset "The electromagnetic model has known types, $T" for T in (Float32, Float64)
    species = [ParticleSet{1,T}(2; q = 0)]
    species[1].x[1] .= (0.25, 0.75)
    model = EMPIC1D(FourierGrid((4,), (one(T),)), species)
    set_empic1d_schedule!(model; n_sub = 2, species_stride = [2])
    init_empic!(model, species)
    arguments = Tuple{typeof(model),typeof(species)}
    saved = typeof(H._checkpoint_state(model, species))
    for (f, types) in (
        (set_empic1d_schedule!, Tuple{typeof(model)}),
        (init_empic!, arguments),
        (step_empic!, Tuple{arguments.parameters...,T}),
        (electromagnetic_diagnostics, arguments),
        (H._checkpoint_state, arguments),
        (H._restore_checkpoint_state!, Tuple{arguments.parameters...,saved}),
    )
        @test count_reports(JET.report_call(f, types)) == 0
    end
end
