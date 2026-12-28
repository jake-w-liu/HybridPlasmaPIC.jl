using Test, LinearAlgebra, HybridPlasmaPIC
println((;
    version = VERSION,
    threads = Threads.nthreads(),
    blas = BLAS.get_num_threads(),
    path = pathof(HybridPlasmaPIC),
))
@assert startswith(pathof(HybridPlasmaPIC), pwd())
module Controls
using Test
include(joinpath(pwd(), "benchmark", "raycon_coupled.jl"))
const reference_source =
    read(joinpath(pwd(), "benchmark", "raycon_absorption_reference.jl"), String)
for (name, from, to) in (
    (:WrongSign, "(a - b)^2", "(a + b)^2"),
    (:DroppedTerm, "(mirror^2 + landau^2)", "(mirror^2)"),
    (:HalfRate, "2sqrt(pi)", "sqrt(pi)"),
)
    @assert length(findall(from, reference_source)) == 1
    include_string(
        @__MODULE__,
        replace(reference_source, from => to, "module RayconReference" => "module $name"),
    )
end
@testset "M063 independent damping challenges" begin
    c = setup()
    m, e = source(c, (3, 5, 3), Float64)
    a = only(H.Raycon.trace_rays(c.units, c.problem; e.ray.launch..., amplitude = true).amplitude)
    for ref in (RayconReference, WrongSign, DroppedTerm, HalfRate)
        expected = ref.integrate(ref.gains(), 16384).electron
        delta = abs(expected - a.dep[1, end])
        println((; ref, expected, measured = a.dep[1, end], delta))
        @test (ref === RayconReference) == (delta <= 2e-7)
    end
end
main()
coupled_main()
end
module Noise
include(joinpath(pwd(), "benchmark", "raycon_noise.jl"))
end
