using HybridPlasmaPIC, Test, Statistics
import CUDA
include(joinpath(@__DIR__, "src/test/device/support/cuda_implicit_yee_em.jl"))
function monitor(n, ppc, steps)
    p = ParticleSet{1,Float64}(n * ppc; q = -1, m = 1)
    p.x[1] .= repeat(collect(0:n-1); inner = ppc)
    p.weight .= 1 / ppc
    p.v[2] .= 0.125
    h = 1 / 8
    st = init!(
        cuda_implicit_yee_em_stepper(
            (n,),
            (Float64(n),),
            resident(p);
            dt = h,
            c = 2.0,
            background_charge = 1.0,
            response_frequency = 1.0,
            atol = 1e-14,
            rtol = 1e-13,
        ),
    )
    times = Float64[]
    host = Int[]
    for b = 1:6
        for t = 1:steps
            m = @timed step!(st)
            if b > 1
                push!(times, 1e3 * m.time)
                push!(host, m.bytes)
            end
        end
        phase = 2st.step * atan(h / 2)
        a = snapshot(st)
        vr = maximum(abs, a.species[1].v[2] .- cos(phase) / 8)
        er = maximum(abs, a.fields.E[2] .- sin(phase) / 8)
        @test max(vr, er) < 1e-10
        for _ = 1:3
            GC.gc(true)
            CUDA.synchronize(st.stream)
            CUDA.synchronize()
        end
        println((; n, ppc, steps = st.step, live = CUDA.used_memory(), vr, er))
        flush(stdout)
    end
    println((; n, ppc, median_ms = median(times), host = median(host), samples = length(host)))
end
@testset "Sustained resident oscillator" begin
    monitor(4096, 16, 16)
end
