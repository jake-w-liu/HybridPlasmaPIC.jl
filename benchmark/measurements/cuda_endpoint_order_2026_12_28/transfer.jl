using HybridPlasmaPIC, Statistics, Test
import CUDA
CUDA.functional() && CUDA.cuFFT.functional() || error("NVIDIA and cuFFT required")
CUDA.allowscalar(false)
include(joinpath(pwd(), "benchmark/support/cuda_calls.jl"))

function problem(n::NTuple{D}, T, k, shape, order) where {D}

    rows = map(1:2) do s
        count = (k - s + 1) * prod(n)
        p = ParticleSet{D,T}(count; q = T(2s - 3) / 8, m = T(s))
        for j in eachindex(p.id)
            cell = CartesianIndices(n)[cld(j, k - s + 1)]
            for d = 1:D
                p.x[d][j] = T(cell[d] - 0.5) + T(mod(7j + s, 8) - 3) / 32
            end
            for d = 1:3
                p.v[d][j] = T(mod(5j + 3d + s, 13) - 6) / 16
            end
            p.id[j] = (s - 1) * k * prod(n) + j
            p.weight[j] = T(1 + mod(j + s, 3)) / (2k)
        end
        device(p)
    end
    bath = (; frequency = (0.5, 0.75), temperature = 1 / 8, seed = 209)
    cross = (; species = (1, 2), gcoeff = 1 / 16, pairing = :reuse)
    coulomb = (;
        gcoeff = (1 / 8, 1 / 4),
        cross,
        u_floor = 1 / 32,
        weight_policy = :stochastic,
        seed = 427,
    )
    return init!(
        cuda_electrostatic_stepper(
            n,
            map(T, n),
            rows;
            shape,
            dt = 1 / 128,
            velocity_bath = bath,
            coulomb,
            source_order = order,
            charge_sum = :signed_bins,
        ),
    )
end

function measure(n, T, k, order)
    st = problem(n, T, k, CIC(), order)
    tick() = (step!(st); CUDA.synchronize())
    for _ = 1:5
        tick()
    end
    copies = [transfers(tick) for _ = 1:3]
    @show n T k order copies
    for t in copies
        @test 0 < t.downloaded < 4096
        @test t.calls > 0
        @test t.uploaded < 4096
    end
    GC.gc(true)
    rows = [@timed(tick()) for _ = 1:16]
    ms = [1000r.time for r in rows]
    bytes = [r.bytes for r in rows]
    println((;
        n,
        T,
        k,
        order,
        markers = (2k - 1) * prod(n),
        median_ms = median(ms),
        median_bytes = median(bytes),
        ms,
        bytes,
    ))
    flush(stdout)
    @test st.step == 24
    s = cuda_electrostatic_host_snapshot(st)
    @test s.coulomb_source.phase.cross.pair_events > 0
    @test s.coulomb_source.phase.pair_events > 0
    @test !iszero(s.bath_source.last_work)
    @test any(!iszero, s.fields.E[1])
    return first(copies)
end

@show VERSION Base.pkgversion(CUDA) CUDA.name(CUDA.device()) pathof(HybridPlasmaPIC)
@testset "Ordered endpoint device transfers" begin
    for T in (Float32, Float64), n in ((256,), (16, 16), (8, 8, 4))
        for k in (4, 64)
            orders = (:bath_then_coulomb, :coulomb_then_bath)
            forward, reverse = map(order -> measure(n, T, k, order), orders)
            @test forward == reverse
            GC.gc(true)
            CUDA.reclaim()
        end
    end
end
