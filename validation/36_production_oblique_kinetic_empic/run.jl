#!/usr/bin/env julia
if !isdefined(@__MODULE__, :_kempic_run)
    include("observe.jl")
end

function case_36_production_oblique_kinetic_empic(artifact_dir::AbstractString)
    root = abspath(artifact_dir)
    attempt = _new_validation_attempt(root)
    metrics = _kempic_run(attempt; artifact_root = root)
    _publish_validation_attempt(root, _KEMPIC_ID, attempt)
    return metrics
end

VALIDATION_CASE = ValidationCase(
    id = _KEMPIC_ID,
    default = false,
    description = "Production oblique EMPIC damping histories against an independent Vlasov–Maxwell orbit reference.",
    runner = case_36_production_oblique_kinetic_empic,
)

if abspath(PROGRAM_FILE) == abspath(@__FILE__)
    exit(
        _run_single_case_main(
            VALIDATION_CASE,
            ARGS;
            default_artifact_dir = joinpath(@__DIR__, "artifacts"),
        ),
    )
end
