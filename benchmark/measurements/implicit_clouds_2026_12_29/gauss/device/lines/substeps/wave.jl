function substeps(n, T, variable_dt, n_sub)
    st = init!(wave(n, T, 1; variable_dt, n_sub))
    start = snapshot(st)
    phase = 0.0
    for dt in (variable_dt ? (T(0.25), T(0.75)) : (T(1),))
        before = snapshot(st)
        step!(st; dt)
        phase += 2n_sub * atan(W * Float64(dt / n_sub) / 2)
        f = snapshot(st)
        @test f.interval_opening.fields.E == before.fields.E
        last = (; f.opening.species, f.opening.fields, f.configuration)
        change = energy(f) - energy(last)
        @test abs(change - Float64(f.latest.work[1] + f.latest.work[5])) <= 1e-12 * energy(last)
    end
    finish = snapshot(st)
    continuum = errors(finish, W)
    cayley = errors(finish, phase)
    drift = abs(energy(finish) / energy(start) - 1)
    println((; n, T, variable_dt, n_sub, continuum, cayley, drift))
    flush(stdout)
    @test st.time == 1 && st.step == (variable_dt ? 2 : 1)
    @test isequal(start.species[2], finish.species[2])
    @test maximum(cayley) <= (T === Float64 ? 2e-7 : 64eps(T))
    @test drift <= (T === Float64 ? 2e-8 : 32eps(T))
    @test errors(finish, LIGHT * K)[1] > 0.1
    @test errors(finish, 1.0)[3] > 0.4
    @test errors(finish, W + π)[2] > 1.8
    return continuum
end

@testset "Coupled circular waves with common substeps" begin
    for T in (Float32, Float64), n in ((9,), (9, 9), (9, 9, 9)), variable in (false, true)
        @testset "$T $n $variable" begin
            e = map(k -> substeps(n, T, variable, k), (2, 4, 8))
            for j = 1:3
                q = map(a -> a[j], e)
                orders = log2.((q[1] / q[2], q[2] / q[3]))
                println((; n, T, variable, j, orders))
                @test all(r -> 1.8 < r < 2.2, orders)
                @test q[3] < 0.01
            end
        end
    end
end
