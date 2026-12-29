include("source.jl")
using Statistics

function profile(n, T, batch; cold = false, order = :bath_then_birth)
    st = make(
        n,
        T,
        :pairs;
        bath = cold ? COLD : WARM,
        order,
        rate = 8batch,
        cap = 3batch,
        weight = 1 / batch,
    )
    tick() = (step!(st); CUDA.synchronize())
    tick()
    tick()
    growth = transfers(tick)
    @test st.step == 3
    @test st.pair_supply.last_born == batch && st.pair_supply.born == 3batch
    tick()
    fixed = transfers(tick)
    @test st.step == 5
    @test st.pair_supply.last_born == 0
    for t in (growth, fixed)
        @test 0 < t.downloaded < 4096
        @test t.uploaded < 4096
        @test t.calls > 0
    end
    # Only the pre-existing prefix of weights, IDs and tags is copied
    # when allocating a larger pair of particle sets.
    @test growth.internal == 4batch * (sizeof(T) + sizeof(UInt64) + sizeof(UInt32))
    @test fixed.internal == 0
    GC.gc(true)
    a = map(1:15) do _
        t = CUDA.@timed step!(st)
        (t.time, t.cpu_bytes, t.gpu_bytes)
    end
    med = ntuple(i -> median(v[i] for v in a), 3)
    @test st.step == 20
    @test all(x -> x[3] == 0, a)
    r = cuda_electrostatic_host_diagnostics(st)
    @test r.pair_source.remaining == 0
    @test isfinite(r.total_energy) && isfinite(r.bath_source.total_work)
    cold && @test all(iszero, snapshot(st).fields.rho)
    println((; n, T, batch, cold, order, markers = 6batch, growth, fixed, med, samples = a))
    flush(stdout)
    return growth, fixed
end
@testset "Transfers during and after growth" begin
    for T in (Float32, Float64), cold in (false, true)
        a, b = map((64, 4096)) do batch
            trace = profile((9, 7, 5), T, batch; cold)
            GC.gc()
            CUDA.reclaim()
            trace
        end
        @test map(x -> (x.downloaded, x.uploaded, x.calls), a) ==
              map(x -> (x.downloaded, x.uploaded, x.calls), b)
    end
end
