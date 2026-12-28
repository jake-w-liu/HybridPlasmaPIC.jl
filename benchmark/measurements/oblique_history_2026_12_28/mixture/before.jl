using LinearAlgebra, Test
include(joinpath(pwd(), "validation/42_preisser2020_oblique_shock/run.jl"))
include(joinpath(pwd(), "validation/46_oblique_shock_mesh/run.jl"))
@assert VERSION == v"1.13.5" && Threads.nthreads() == BLAS.get_num_threads() == 1
println(
    "Environment ",
    (VERSION, Threads.nthreads(), BLAS.get_num_threads(), pathof(HybridPlasmaPIC)),
)
flush(stdout)
for (case, names) in (
    (case_42_preisser2020_oblique_shock, (:base, :steps, :width, :ten_percent)),
    (case_46_oblique_shock_mesh, (:base, :mesh)),
)
    for mutant in (case === case_46_oblique_shock_mesh ? (:base,) : (:steps, :width))
        runs = map(
            s -> (; s..., cell = 1.0, width = 2.0, protons = 16, helium = 4, steps = 26),
            _OBLIQUE_RUNS[names],
        )
        runs = merge(runs, NamedTuple{(mutant,)}((merge(runs[mutant], (; fraction = 0.10)),)))
        if mutant == :base
            checks = case("before"; runs, reference = pct -> _oblique_reference(pct, "cache"))
            for r in filter(r -> r.reference_kind == "self_convergence", checks)
                println((; mutant, r.metric, r.error, r.tolerance, r.status))
            end
        else
            try
                case(
                    "before";
                    runs,
                    reference = pct -> error("reference reached before rejecting fraction"),
                )
            catch e
                println((; mutant, e))
            end
        end
        flush(stdout)
    end
end
println("peak = ", Sys.maxrss())
