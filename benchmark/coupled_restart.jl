# Run the full-duration restart check of Case 50 without the convergence sweeps.
# julia --project=. benchmark/coupled_restart.jl line_cic plane_pcs event_line_ngp
module CoupledRestart
include(joinpath(@__DIR__, "..", "validation", "50_coupled_error_control", "run.jl"))

names = isempty(ARGS) ? keys(_COUPLED_PROFILES) : Tuple(Symbol.(ARGS))
allunique(names) && all(name -> haskey(_COUPLED_PROFILES, name), names) ||
    throw(ArgumentError("choose distinct profiles from $(keys(_COUPLED_PROFILES))"))
result = _process_rows(names, _COUPLED_SETTING)
foreach(println, result.rows)
length(result.rows) == length(names) && all(row -> iszero(row[5]), result.rows) ||
    error("Case 50 continuation mismatch")
end
