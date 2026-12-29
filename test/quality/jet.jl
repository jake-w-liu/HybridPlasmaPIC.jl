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
    # The analysis takes minutes, so both counts come from one result.
    result = JET.report_package(H; toplevel_logger = nothing)
    reports = JET.get_reports(result)
    own = filter(reports) do report
        report isa JET.InferenceErrorReport || return true
        return JET.match_report(JET.LastFrameModule(H), report)
    end
    JET.print_reports(stdout, own)
    @test isempty(own)
    # All of these are in Base and in other packages. Their number depends on the test files that
    # ran before in this process. JET 0.13.7 on Julia 1.13.5 gives 75 reports without any and 84
    # within the full suite. The cap was measured with Julia 1.12.7.
    JET_TOTAL_BASELINE = 86
    println(length(reports), " reports in Base and other packages")
    length(reports) > JET_TOTAL_BASELINE && show(stdout, MIME"text/plain"(), result)
    @test length(reports) <= JET_TOTAL_BASELINE
end

@testset "Raycon conversion samples use the geometry and transport indices" begin
    report = JET.report_call(H._tah_ray_conversion_tree, Tuple{Vector,Vector,Vector})
    @test count_reports(report) == 0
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

@testset "Untyped persistent NGP history against its initial records" begin
    for record in (H._ec_zero_costs(), H._planar_ngp_zero_work(), H._planar_ngp_zero_localization())
        @test H._ec_identical(record, deepcopy(record))
        @test !H._ec_identical(Any[record], record)
        @test count_reports(JET.report_call(H._ec_identical, Tuple{Any,typeof(record)})) == 0
    end
end

@testset "A slab mode always samples three wave numbers" begin
    Q = Rational{BigInt}
    args = Tuple{H._ExactNumber,FourierGrid{3},CartesianIndex{3},Q,Q,Q,Nothing}
    @test count_reports(JET.report_call(H._sg_mode_operators, args)) == 0
end
