# JET static analysis (§21.2). JET is a required test dependency: import or
# analysis failures fail this gate. Every report is printed for triage.
using HybridPlasmaPIC, Test
import JET

@testset "JET static analysis" begin
    rep = JET.report_package(HybridPlasmaPIC; toplevel_logger = nothing)
    reports = JET.get_reports(rep)
    @info "JET package analysis summary" n_reports = length(reports)
    isempty(reports) || show(stdout, MIME"text/plain"(), rep)
    # Package-located reports are always defects; the total is a measured baseline.
    located = JET.report_package(
        HybridPlasmaPIC;
        toplevel_logger = nothing,
        target_modules = (HybridPlasmaPIC,),
    )
    located_reports = JET.get_reports(located)
    @info "JET package-located reports" n_reports = length(located_reports)
    isempty(located_reports) || show(stdout, MIME"text/plain"(), located)
    @test isempty(located_reports)
    # Measured 2026-11-03 with JET 0.13.1 once package-located reports reached
    # zero: 86 on Julia 1.12.7 and 79 on 1.13.3. All remaining reports are
    # located in dependencies or Base, mostly on solver paths through
    # Krylov/MPI/Serialization; the cap is the larger measurement.
    JET_TOTAL_BASELINE = 86
    @test length(reports) <= JET_TOTAL_BASELINE
    # The validated byte-vector payload type survives nested decoding.
    for path_type in (String, SubString{String})
        loader = JET.report_call(load_run, Tuple{path_type})
        isempty(JET.get_reports(loader)) || show(stdout, MIME"text/plain"(), loader)
        @test isempty(JET.get_reports(loader))
    end
end

@testset "Specialized EMPIC1D collection concrete compiler calls" begin
    for T in (Float32, Float64)
        ps = ParticleSet{1,T}(2; q = 0)
        ps.x[1] .= T[0.25, 0.75]
        species = [ps]
        state = EMPIC1D(FourierGrid((4,), (one(T),)), species)
        set_empic1d_schedule!(state; n_sub = 2, species_stride = [2])
        init_empic!(state, species)
        saved = HybridPlasmaPIC._checkpoint_state(state, species)
        calls = (
            (set_empic1d_schedule!, Tuple{typeof(state)}),
            (init_empic!, Tuple{typeof(state),typeof(species)}),
            (step_empic!, Tuple{typeof(state),typeof(species),T}),
            (electromagnetic_diagnostics, Tuple{typeof(state),typeof(species)}),
            (HybridPlasmaPIC._checkpoint_state, Tuple{typeof(state),typeof(species)}),
            (
                HybridPlasmaPIC._restore_checkpoint_state!,
                Tuple{typeof(state),typeof(species),typeof(saved)},
            ),
        )
        for (f, types) in calls
            report = JET.report_call(f, types)
            isempty(JET.get_reports(report)) || show(stdout, MIME"text/plain"(), report)
            @test isempty(JET.get_reports(report))
        end
    end
end
