# Compare the shared existing replay primitive with all adjacent controls
# from oracle.py. Generate oracle.csv in the same directory first.
using HybridPlasmaPIC, Test
function compare(bits, n, cap, last, target, expected)
    T = bits == 32 ? Float32 : Float64
    U = bits == 32 ? UInt32 : UInt64
    value(code) = reinterpret(T, parse(U, code))
    limits = (2floatmin(T), value(cap) / n)
    actual = HybridPlasmaPIC._substep_first_clock(value(target), n, limits, value(last))
    return actual == (expected == "1")
end
@testset "Independent first and combined substep clocks" begin
    for row in Iterators.drop(eachline(joinpath(@__DIR__, "oracle.csv")), 1)
        bits, n, rest... = split(row, ',')
        @test compare(parse(Int, bits), parse(Int, n), rest...)
    end
end
