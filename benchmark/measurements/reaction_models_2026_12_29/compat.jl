using HybridPlasmaPIC, Test, FFTW
@assert VERSION == v"1.13.6"
const root = only(ARGS)
empty!(ARGS)
module Electrostatic
using HybridPlasmaPIC, Test, Serialization
f = joinpath(pwd(), "benchmark", "ionizing_electrostatic.jl")
Base.include_string(@__MODULE__, first(split(read(f, String), "cost(sample) =")), f)
include(joinpath(pwd(), "benchmark/source_restart.jl"))
@testset "Guard incompatible historical RNG before publication" begin
    for name in keys(sources())
        file = joinpath(Main.root, "before", string(name))
        dest = build(name)
        previous = deepcopy(HybridPlasmaPIC._checkpoint_state(dest...))
        for (reader, path) in ((load_checkpoint!, file), (load_archive!, file * ".archive"))
            @test_throws r"runtime|platform" reader(dest..., path)
            @test same(previous, HybridPlasmaPIC._checkpoint_state(dest...))
        end
        println("refused 1.13.5 RNG on 1.13.6 with state intact: ", name)
    end
end
end
module Electromagnetic
push!(ARGS, "replay", joinpath(Main.root, "ebefore"), "pair_line", "pair_plane", "pair_box")
include(joinpath(pwd(), "benchmark/empic_restart.jl"))
end
