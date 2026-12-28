using HybridPlasmaPIC, Test, LinearAlgebra
BLAS.set_num_threads(1)
println((VERSION, Threads.nthreads(), BLAS.get_num_threads(), pathof(HybridPlasmaPIC)))
src = read("test/raycon/annulus_heating.jl", String)
function piece(firstline, lastline)
    m = findfirst(firstline, src)
    f = findfirst(lastline, src)
    return src[first(m):prevind(src, first(f))]
end
include_string(Main, piece("const H = HybridPlasmaPIC", "@testset \"The plasma takes the power"))
include_string(
    Main,
    piece("@testset \"Ray and mesh errors", "@testset \"Refused traces and options"),
)
