# Additional quarter-period control. Use the original launch, closure,
# observables and mesh thresholds, with eight time steps per grid cell.
include(joinpath(@__DIR__, "..", "cuda_polytropic_power_2026_12_27", "wave.jl"))
include("linear.jl")

@testset "Quarter-period mode at eight steps per cell" begin
    for T in (Float32, Float64), gamma in (4 / 3, 5 / 3, 3)
        @testset "$T gamma=$gamma" begin
            errors = map((8, 16, 32, 64)) do m
                result = wave(T, gamma, m, 1 / 128; steps = 8m, detail = true)
                linear = linear_density(m, 8m, result.c)
                defect = max(
                    abs(result.density - linear),
                    abs(result.pressure - result.c^2 * linear),
                )
                println((; T, gamma, m, steps = 8m, linear, defect))
                @test defect < 0.0002
                result.err
            end
            for quantity in (:density, :pressure, :velocity)
                e = getproperty.(errors, quantity)
                p = log2.(e[1:end-1] ./ e[2:end])
                println((; T, gamma, quantity, p))
                @test minimum(p) > 1.7
                @test e[end] < 0.003
            end
            flush(stdout)
        end
    end
end
