include("../cuda_bath_birth_2026_12_28/cross.jl")
@testset "Finite injection before the bath $action" begin
    for T in (Float32, Float64), n in ((7,), (7, 5), (7, 5, 3)), kind in (:pairs, :photo)
        @testset "$T $n $kind" begin
            compare(n, T, kind; order = :birth_then_bath)
        end
        GC.gc()
        CUDA.reclaim()
    end
end
@show Sys.maxrss()
