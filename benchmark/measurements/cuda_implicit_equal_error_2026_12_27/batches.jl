# Same initial conditions admitted by both Boris policies. One uniform
# transverse oscillator has no magnetic field or longitudinal drift.
using HybridPlasmaPIC, Test, Statistics
import CUDA
CUDA.functional() && CUDA.cuFFT.functional() || error("A physical NVIDIA GPU is required")
CUDA.allowscalar(false)
dev(a::Vector{T}) where {T} = CUDA.CuArray{T,1,CUDA.DeviceMemory}(a)
const N = 1024
const H = 1 / 128
function build(ppc, policy)
    p = ParticleSet{1,Float64}(N * ppc; q = -1)
    p.x[1] .= repeat(0:N-1; inner = ppc)
    p.weight .= 1 / ppc
    p.v[2] .= 5 / 8
    row = ParticleSet{1,Float64}(
        map(dev, p.x),
        map(dev, p.v),
        dev(p.weight),
        dev(p.id),
        dev(p.tag),
        p.q,
        p.m,
    )
    return init!(
        cuda_yee_em_stepper(
            (N,),
            (Float64(N),),
            row;
            dt = H,
            c = 2,
            shape = CIC(),
            background_charge = 1,
            boris_certificate = policy,
        ),
    )
end
function trace(st)
    events = (CUDA.@profile external = false step!(st)).device
    copies = Dict{String,Tuple{Int,Int}}()
    for i in eachindex(events.name)
        name = strip(events.name[i])
        startswith(name, "[copy ") || continue
        n, b = get(copies, name, (0, 0))
        copies[name] = (n + 1, b + Int(events.size[i]))
    end
    return copies
end
function bytes(st)
    w = only(st.motion)
    history =
        st.opening_position === nothing ? () :
        (st.opening_position.accepted..., st.opening_position.candidate...)
    return sum(sizeof, (w.Ep..., w.Bp..., w.scales..., history...))
end
function test(ppc)
    solvers = map(k -> build(ppc, k), (:batch, :particle))
    for _ = 1:3, st in solvers
        step!(st)
    end
    samples = (NamedTuple[], NamedTuple[])
    for k = 1:24
        for i in (isodd(k) ? (1, 2) : (2, 1))
            CUDA.synchronize()
            t = CUDA.@timed step!(solvers[i])
            push!(samples[i], (; us = t.time * 1e6, host = t.cpu_bytes, device = t.gpu_bytes))
        end
    end
    outputs = map(trace, solvers)
    for i = 1:2
        st = solvers[i]
        us, host, device = map(k -> median(getproperty.(samples[i], k)), (:us, :host, :device))
        a = cuda_yee_em_host_snapshot(st)
        @test a.step == 28
        theta = 2a.step * asin(H / 2)
        dv = maximum(abs, only(a.species).v[2] .- (5 / 8) * cos(theta))
        dE = maximum(abs, a.fields.E[2] .- (5 / 8) * sin(theta) / sqrt(1 - (H / 2)^2))
        @test max(dv, dE) < 64eps()
        @test all(iszero, a.fields.B)
        println((;
            ppc,
            i,
            us,
            host,
            device,
            transfers = outputs[i],
            scratch = bytes(st),
            dv,
            dE,
            data = samples[i],
        ))
        flush(stdout)
    end
    @test bytes(first(solvers)) - bytes(last(solvers)) == 64N * ppc
    @test all(!isempty, outputs)
    @test sum(first, values(outputs[1])) > sum(first, values(outputs[2]))
end
println((; julia = VERSION, cuda = pkgversion(CUDA), device = CUDA.name(CUDA.device())))
@testset "Uniform oscillator and transfer count" begin
    for ppc in (1, 16, 128)
        test(ppc)
    end
end
