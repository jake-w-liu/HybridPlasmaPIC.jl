using HybridPlasmaPIC
include(joinpath(pkgdir(HybridPlasmaPIC), "benchmark", "cuda_spectral_implicit_wave.jl"))
@show VERSION Base.pkgversion(CUDA) CUDA.name(CUDA.device()) pathof(HybridPlasmaPIC)

function prescribed(n, T, cycles)
    h = T(1 / (4cycles))
    st = init!(wave(n, T, 1 / 8; variable_dt = true))
    start = snapshot(st)
    balance = zero(Rational{BigInt})
    iterations = 0
    phase = 0.0
    for _ = 1:cycles, dt in (h, 3h)
        step!(st; dt)
        report = st.latest
        balance += report.work[1] + report.work[5]
        phase += 2atan(W * Float64(dt) / 2)
        iterations += report.iterations
    end
    finish = snapshot(st)
    continuum = errors(finish, W)
    cayley = errors(finish, phase)
    drift = abs(energy(finish) / energy(start) - 1)
    println((; n, T, cycles, h, iterations, continuum, cayley, drift, transfer = Float64(balance)))
    flush(stdout)
    @test st.time == 1 && st.step == 2cycles
    @test finish.interval === (start = one(T) - 3h, prior = 2cycles - 1, dt = 3h)
    @test isequal(start.species[2], finish.species[2])
    @test maximum(cayley) <= (T === Float64 ? 2e-7 : 64eps(T))
    @test drift <= (T === Float64 ? 2e-8 : 32eps(T))
    @test abs(energy(finish) - energy(start) - Float64(balance)) <= 1e-12 * energy(start)
    @test errors(finish, LIGHT * K)[1] > 0.1
    @test errors(finish, 1.0)[3] > 0.4
    @test errors(finish, W + π)[2] > 1.8
    @test errors(finish, 4cycles * atan(W / (4cycles)))[1] > 1e-4
    return continuum
end

@testset "Unequal circular wave intervals" begin
    for T in (Float32, Float64), n in ((9,), (9, 9), (9, 9, 9))
        results = map(count -> prescribed(n, T, count), (2, 4, 8))
        for (j, component) in enumerate((:electric, :magnetic, :velocity))
            e = map(x -> x[j], results)
            orders = log2.((e[1] / e[2], e[2] / e[3]))
            println((; n, T, component, orders))
            @test all(x -> 1.8 < x < 2.2, orders)
            @test e[end] < 0.01
        end
        GC.gc()
        CUDA.reclaim()
    end
end
