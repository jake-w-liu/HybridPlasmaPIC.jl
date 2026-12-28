const rank = 0
const ranks = 1
const total = identity
const largest = identity
const fieldview = identity
include("coupled.jl")
build(g, ps; kwargs...) = ImplicitEMPICStepper(g, CIC(), ps; kwargs...)
include("probe_vacuum.jl")
probe_vacuum(FourierGrid((3, 3, 3), (3.0, 3.0, 3.0)))
@testset "Plane reduction serial" begin
    exercise(FourierGrid(N, L))
end
