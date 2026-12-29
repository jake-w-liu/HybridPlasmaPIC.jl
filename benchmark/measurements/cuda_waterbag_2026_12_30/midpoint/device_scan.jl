using HybridPlasmaPIC
import CUDA
@assert CUDA.functional() && realpath(pkgdir(HybridPlasmaPIC)) == realpath(pwd())
CUDA.allowscalar(false)
const K = Base.get_extension(HybridPlasmaPIC, :HybridPlasmaPICCUDAExt)
@show VERSION pkgversion(CUDA) pathof(HybridPlasmaPIC) CUDA.name(CUDA.device())
include("ngp_scan.jl")

function compare!(earlier, current, x, h)
    i = K._ch_index()
    if i <= length(x)
        @inbounds begin
            s = CUDA.div_rn(x[i], h[i])
            a = floor(s)
            earlier[i] = K._cx_ngp_node(x[i], h[i], s, a, true)
            current[i] = K._cx_ngp_node(x[i], h[i], s, a)
        end
    end
    return nothing
end
@testset "Native NGP node and old tie policy on the device" for T in (Float32, Float64)
    coords, widths, truth = T[], T[], Int[]
    function collect_point(x, h, exact)
        push!(coords, x)
        push!(widths, h)
        push!(truth, exact)
    end
    audit(T, collect_point)
    n = length(coords)
    earlier = CUDA.zeros(Int, n)
    current = similar(earlier)
    CUDA.@cuda fastmath = false threads = 256 blocks = cld(n, 256) compare!(
        earlier,
        current,
        CUDA.CuArray(coords),
        CUDA.CuArray(widths),
    )
    before, after = Array(earlier), Array(current)
    @test after == truth
    @test count(before .!= truth) == (T === Float32 ? 649 : 947)
    println((; T, n, old = count(before .!= truth), new = count(after .!= truth)))
end
