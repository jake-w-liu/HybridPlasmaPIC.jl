include("../cuda_bath_birth_2026_12_28/cost.jl")
@testset "Transfers with immediate bath exposure" begin
    for T in (Float32, Float64), cold in (false, true)
        a, b = map((64, 4096)) do batch
            trace = profile((9, 7, 5), T, batch; cold, order = :birth_then_bath)
            GC.gc()
            CUDA.reclaim()
            trace
        end
        @test map(x -> (x.downloaded, x.uploaded, x.calls), a) ==
              map(x -> (x.downloaded, x.uploaded, x.calls), b)
    end
end
@show Sys.maxrss()
