include("wave.jl")
include("symbol.jl")

# Preserve the entire quarter-period screen in acoustic.jl. Repeat here
# against the discrete equations and at a phase away from the density peak.
@testset "Independent symbols and mode phase" begin
    for T in (Float32, Float64), gamma in (4 / 3, 5 / 3, 3)
        @testset "$T $gamma" begin
            for duration in (1 / 4, 1 / 8)
                errors = map((8, 16, 32, 64)) do n
                    result = wave(T, gamma, n, 1 / 128; duration, detail = true)
                    reference = symbol(n, 4, duration, n, result.c)
                    defect = maximum(
                        k -> abs(getproperty(result, k) - getproperty(reference, k)),
                        (:density, :pressure, :velocity),
                    )
                    println((; T, gamma, n, duration, reference, defect))
                    @test defect < 0.0002
                    if duration == 1 / 4
                        @test sign(result.density - 1) == sign(reference.density - 1)
                    end
                    result.err
                end
                if duration == 1 / 8
                    for k in (:density, :pressure, :velocity)
                        e = getproperty.(errors, k)
                        orders = log2.(e[1:end-1] ./ e[2:end])
                        println((; T, gamma, k, duration, orders))
                        @test minimum(orders) > 1.7
                        @test e[end] < 0.003
                    end
                end
            end
        end
    end

    # In the small-amplitude limit distinguish grid, cadence and loading.
    for n in (16, 32), steps in (n, 4n), ppc in (1, 4, 16)
        defects = map((1 / 128, 1 / 1024)) do amplitude
            result = wave(Float64, 5 / 3, n, amplitude; ppc, steps, detail = true)
            reference = symbol(n, ppc, 1 / 4, steps, result.c)
            defect = maximum(
                k -> abs(getproperty(result, k) - getproperty(reference, k)),
                (:density, :pressure, :velocity),
            )
            println((; n, steps, ppc, amplitude, reference, defect))
            defect
        end
        @test defects[2] < defects[1] / 4
        @test defects[2] < 1e-5
    end
end
