module Impulse
using Test, HybridPlasmaPIC, Serialization
const H = HybridPlasmaPIC
const Q = Rational{BigInt}
include(joinpath(pwd(), "test/models/support/heated_annulus.jl"))
include(joinpath(pwd(), "test/models/support/saved_states.jl"))
data = read("test/models/toroidal_annulus_ion_rf.jl", String)
include_string(@__MODULE__, match(r"(?s)const STEP, SITE.*?(?=@testset)", data).match)
function trial()
    run = stepped(4)
    s = H._checkpoint_state(run...)
    pop = last(last(run))
    M = Q(pop.m) * sum(Q, pop.weight)
    W = s.ion_rf_phase.opening_work.ideal
    limit = 2M * 3 * W
    @show Float64(M) Float64(W) Float64(limit)
    mktempdir() do dir
        archive = joinpath(dir, "saved")
        raw = joinpath(dir, "state")
        archive_run(archive, run...; rng_seed = 1)
        meta = H.load_run(archive).meta
        for d = 1:3
            data = put(x -> x + 5, :ion_rf_phase, :opening_work, :momentum, d)(s)
            observed = sum(abs2, data.ion_rf_phase.opening_work.momentum)
            @test observed > limit
            @show d Float64(observed / limit)
            serialize(raw, data)
            H.save_run(archive, data, meta)
            for (reader, path) in ((load_checkpoint!, raw), (load_archive!, archive))
                dest = stepped(0)
                if only(ARGS) == "before"
                    reader(dest..., path)
                    @test H._checkpoint_state(dest...).ion_rf_phase.opening_work.momentum ==
                          data.ion_rf_phase.opening_work.momentum
                else
                    @test_throws "momentum exceeds" reader(dest..., path)
                    @test first(dest).step == 0
                end
            end
        end
    end
end
@testset "Ion momentum from thermal work" trial()
end
