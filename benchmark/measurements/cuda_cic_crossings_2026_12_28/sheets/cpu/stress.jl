using HybridPlasmaPIC, FFTW, Test, Serialization
const H = HybridPlasmaPIC
FFTW.set_num_threads(1)
const Q = Rational{BigInt}
@show VERSION pathof(H) Threads.nthreads()
function warm(dims, L, n, shape; initialize = true)
    D = length(L)
    rows = [ParticleSet{D,Float32}(k; q = 0, m = 1) for k in (n, n ÷ 2, 0)]
    for (r, ps) in enumerate(rows), d = 1:D, i in eachindex(ps.id)
        ps.x[d][i] = i == 1 ? 0 : mod(i * d / 16, L[d])
        ps.v[d][i] = (i == 1 ? -1 : 1) * (i == 2 ? 2.0^36 : (1 + i * d) * 2.0^-25) / 2^(r - 1)
    end
    g = FourierGrid(dims, L)
    es = ElectrostaticPIC(g, rows; shape, particle_coordinates = :compensated)
    initialize && init_espic!(es, rows)
    return es, rows
end
function expected(rows, start, L, t, offsets)
    bad = 0
    for (i, (a, b)) in enumerate(zip(rows, start)), d in eachindex(L), p in eachindex(a.id)
        z = mod(Q(b.x[d][p]) + Q(b.v[d][p]) * t, Q(L[d]))
        closest = H._from_exact(Float32, z)
        bad += (a.x[d][p] != (closest == L[d] ? 0.0f0 : closest))
        bad += (Q(offsets[i][p][d]) != z - Q(closest))
    end
    return bad
end
@testset "drift stress" begin
    for (dims, L, shape) in (
        ((8,), (8.0f0,), CIC()),
        ((5, 6), (8.0f0, 3.0f0), NGP()),
        ((6, 4, 3), (8.0f0, 3.0f0, 5.0f0), PCS()),
    )
        es, rows = warm(dims, L, 11, shape)
        start = deepcopy(rows)
        t = zero(Q)
        for k = 1:2049
            h = (1.0f0, 0.0f0, 1.0f0 / 16, 1.0f0 / 4, 1.0f0 / 64)[mod1(k, 5)]
            t += Q(h)
            step_espic!(es, rows, h)
            if k % 43 == 0
                poisson_E!(es)
            end
            if k % 257 == 1
                state = H._checkpoint_state(es, rows)
                @test expected(rows, start, L, t, state.offsets) == 0
            end
        end
        before = deepcopy(H._checkpoint_state(es, rows))
        @test expected(rows, start, L, t, before.offsets) == 0
        n = joinpath(first(ARGS), "drift.raw")
        a = joinpath(first(ARGS), "drift.arc")
        save_checkpoint(n, es, rows)
        archive_run(a, es, rows; rng_seed = 1)
        step_espic!(es, rows, 1 / 64)
        for (load, path) in ((load_checkpoint!, n), (load_archive!, a))
            u, v = warm(dims, L, 1, shape)
            step_espic!(u, v, 1)
            load(u, v, path)
            @test isequal(H._checkpoint_state(u, v), before)
            step_espic!(u, v, 1 / 64)
            @test isequal(H._checkpoint_state(u, v), H._checkpoint_state(es, rows))
        end
        u, v = warm(dims, L, 0, shape; initialize = false)
        save_checkpoint(n, u, v)
        load_checkpoint!(es, rows, n)
        @test_throws ArgumentError step_espic!(es, rows, 1)
        init_espic!(es, rows)
        step_espic!(es, rows, 1)
    end
end
@show Sys.maxrss()
