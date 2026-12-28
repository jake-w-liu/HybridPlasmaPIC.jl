include("helpers91.jl")
include(joinpath(ROOT91, "test", "support", "TestSupport.jl"))
module TestAxis91
using HybridPlasmaPIC, Test, Main.TestSupport, Serialization
include(joinpath(Main.ROOT91, "test", "device", "support", "cuda_hybrid.jl"))
function model_of(n, c, species; B, options...)
    init!(Main.build91(c, n; p = species, B, dt = DT, options...))
end
const txt = read(joinpath(Main.ROOT91, "test", "device", "cuda_hybrid.jl"), String)
include_string(
    @__MODULE__,
    txt[first(findfirst("@testset \"D1 CGL principal pressure", txt)):prevind(
        txt,
        first(findfirst("@testset \"D1 latest stages survive", txt)),
    )],
)
end
flush(stdout)
@testset "policy two from previous build" begin
    path = "before-axis91.chk"
    st = build91(CGLElectrons{Float64}(0x1p60, 1.0), 4; shape = TSC(), p = ions91(1))
    saved = deserialize(path)
    @test saved.policy == 2
    load_checkpoint!(st, path)
    now = snap91(st)
    @test isequal(now, (; saved..., runtime = now.runtime))
    @test step!(st; dt = 1 / 256) === st
end
include("legacy91.jl")
include("extra91.jl")
@testset "two below-normal factors and true loss" begin
    law = CGLElectrons{Float64}(1.0, 0.125)
    tiny = sqrt(0.75floatmin(Float64))
    mesh = (ones(4), fill(tiny, 4), fill(tiny, 4))
    st = build91(law, 4; B = mesh)
    @test init!(st) === st
    @test all(iszero, snap91(st).gyrotropic.fields.divergence[1])
    @test all(!iszero, snap91(st).gyrotropic.fields.stress[2])
    mesh = (ones(4), fill(0x1p-600, 4), zeros(4))
    st = build91(law, 4; B = mesh)
    @test_throws "rejected category 11" init!(st)
end
