# Isolate the exceptional nonuniform pressure path on a Case 25 sized grid.
using HybridPlasmaPIC, Statistics
function trial(T, p)
    sh = PerpShock(201, T(200); Te = p, γe = 2, η = 0, closure = :energy, κe = 0.02)
    fill!(sh.pe, p)
    fill!(sh.ux, 1)
    sh.ux[101] = T(1.25)
    fill!(sh.Fb, p / 4)
    # dx = 1. At the two neighbors the work rate -2p du/dx is ∓p/4.
    expected = fill(p / 4, 201)
    expected[1] = expected[end] = expected[100] = zero(T)
    expected[102] = p / 2
    rate!() = HybridPlasmaPIC._pe_energy_rhs!(sh.k1, sh.pe, sh, sh.γe)
    @assert rate!() == expected
    bytes = @allocated rate!()
    times = map(1:9) do _
        1e6 * @elapsed rate!()
    end
    @assert sh.k1 == expected
    println((; T, p, bytes, median_us = median(times), times))
end
println((; VERSION, threads = Threads.nthreads(), cpu = Sys.CPU_NAME))
for T in (Float32, Float64), p in (one(T), floatmax(T))
    trial(T, p)
end
