using HybridPlasmaPIC, Test
# Run the unmodified benchmark workload and independently count every retired marker.
@assert VERSION >= v"1.13" && realpath(pkgdir(HybridPlasmaPIC)) == realpath(pwd())
println((; VERSION, threads = Threads.nthreads()))
@assert length(ARGS) == 2 && first(ARGS) in ("measure", "replay")
directory = abspath(last(ARGS))
mkpath(directory)
const write_new = first(ARGS) == "measure"
empty!(ARGS)
append!(
    ARGS,
    [
        write_new ? "measure" : "replay",
        directory,
        "none",
        "gas",
        "equal_pairs",
        "unequal_pairs",
        "atoms",
        "mixed_atoms",
        "atoms_in_cells",
        "atoms_on_paths",
    ],
)
include(joinpath(pwd(), "benchmark/ionizing_electrostatic.jl"))
function check_model(name)
    model, species = build(name)
    for _ = 1:SAMPLES
        step!(model, species, STEP)
    end
    starting_ids = map(ps -> copy(ps.id), species)
    load_checkpoint!(model, species, joinpath(directory, string(name)))
    result = electrostatic_diagnostics(model, species)
    counts = reaction_counts(result, length.(starting_ids), species)
    survivors = map((ps, ids) -> intersect(ids, ps.id), species, starting_ids)
    births = nparticles.(species) .- length.(survivors)
    retired = length.(starting_ids) .- length.(survivors)
    @test counts.created == births[1] == births[2]
    @test (counts.electrons_removed, counts.ions_removed) == Tuple(retired)
    if hasproperty(result, :recombination)
        events = model.recombination.events[end-counts.recombinations+1:end]
        for row = 1:2
            ids = Set(ev.ids[row] for ev in events)
            @test length(ids) == counts.recombinations
            @test issubset(setdiff(starting_ids[row], species[row].id), ids)
        end
        @test max(retired...) <= counts.recombinations <= sum(retired)
    else
        @test counts.recombinations == sum(retired) == 0
    end
    if name === :equal_pairs
        @test counts.recombinations == only(unique(retired)) > 0
    elseif name in (:unequal_pairs, :atoms)
        @test counts.recombinations > maximum(retired) > minimum(retired) > 0
    end
    println("Verified ", name, " ", counts)
    flush(stdout)
end
if write_new
    @testset "Actual sixth-step reaction and ID counts" for name in Symbol.(ARGS[3:end])
        check_model(name)
    end
end
