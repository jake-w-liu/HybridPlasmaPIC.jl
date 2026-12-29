using Test, LinearAlgebra, FFTW
FFTW.set_num_threads(1)
module A203Linked
include("lineage.jl")
end
module PriorLimits
include(
    joinpath(
        pwd(),
        "benchmark/measurements/raycon_feedback_2026_12_28/transport/partial/limits/noevents.jl",
    ),
)
end
module PriorLineage
include(
    joinpath(
        pwd(),
        "benchmark/measurements/raycon_feedback_2026_12_28/transport/partial/limits/lineage.jl",
    ),
)
end
module PriorExtinction
include(
    joinpath(
        pwd(),
        "benchmark/measurements/raycon_feedback_2026_12_28/transport/partial/extinction/missing_tree.jl",
    ),
)
end
append!(
    ARGS,
    [
        "raycon/annulus_heating",
        "fields/antenna",
        "models/antenna_hybrid",
        "models/radiating_empic",
        "particles/radiation_reaction",
    ],
)
include(joinpath(pwd(), "test/runtests.jl"))
println((; peak = Int(Sys.maxrss())))

module A203Siblings
include("sibling.jl")
end
module ValidationCosts
include("cost.jl")
end

module A203Margins
include("sibling.jl")
@testset "Optional amplitude bounds" begin
    a = g([0.0, 2.0])
    b = g([0.5, 2.0], 1)
    hidden = (; b.parent, b.status)
    at(t) = (rays = Any[a, hidden], amplitude = [w(a), w(g([0.5, t], 1))])
    @test observe(at(2.0)).annulus_power == 1
    @test observe(at(prevfloat(2.0, 96))).annulus_power == 1
    @test_throws "end of span" observe(at(prevfloat(2.0, 97)))
    @test_throws "end of span" observe(at(2.1))
    @test_throws "end of span" observe(at(1.5))
    # A plasma-edge exit can precede a geometric end and an absorbed
    # amplitude need not carry the ray out to the endpoint.
    base = at(1.5)
    for status in (:left_domain, :absorbed)
        case = (; base..., amplitude = [w(a), w(g([0.5, 1.5], 1); status)])
        @test observe(case).annulus_power == 1
    end
end
println((; peak = Int(Sys.maxrss())))
end
