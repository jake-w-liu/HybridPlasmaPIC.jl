include("wave.jl")

@testset "Convergence of the fundamental ion acoustic mode" begin
    for T in (Float32, Float64), g in (4 / 3, 5 / 3, 3)
        @testset "$T gamma=$g" begin
            errors = [wave(T, g, n, 1 / 128) for n in (8, 16, 32, 64)]
            for k in (:density, :pressure, :velocity)
                e = getproperty.(errors, k)
                orders = log2.(e[1:end-1] ./ e[2:end])
                println((; T, g, k, orders))
                @test minimum(orders) > 1.7
                @test e[end] < 0.003
            end
        end
    end
end
