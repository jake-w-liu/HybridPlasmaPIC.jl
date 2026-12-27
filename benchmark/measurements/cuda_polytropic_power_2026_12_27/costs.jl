# Compare the same steady D2 plasma without a pressure gradient.
using HybridPlasmaPIC, Test, Statistics
import CUDA
CUDA.functional() && CUDA.cuFFT.functional() || error("A physical NVIDIA GPU is required")
CUDA.allowscalar(false)
println((; julia = VERSION, cuda = pkgversion(CUDA), device = CUDA.name(CUDA.device())))
dev(a::Vector{T}) where {T} = CUDA.CuArray{T,1,CUDA.DeviceMemory}(a)
function uniform(T, gamma, policy)
    n = (64, 64)
    ions = ParticleSet{2,T}(4prod(n))
    ions.weight .= T(1 / 4)
    for (j, I) in enumerate(CartesianIndices(n)), k = 1:4, d = 1:2
        ions.x[d][4*(j-1)+k] = T(I[d] - 1 + (k - 1) / 4)
    end
    p = ParticleSet{2,T}(
        map(dev, ions.x),
        map(dev, ions.v),
        dev(ions.weight),
        dev(ions.id),
        dev(ions.tag),
        ions.q,
        ions.m,
    )
    model = HybridModel(PolytropicElectrons(T(1 / 2), one(T), T(gamma)))
    return init!(
        cuda_hybrid_stepper(
            n,
            T.(n),
            model,
            p;
            dt = T(1 / 16),
            shape = CIC(),
            polytropic_power = policy,
        ),
    )
end
function sample(st)
    CUDA.synchronize()
    m = CUDA.@timed step!(st)
    return (; us = 1e6 * m.time, host = Int(m.cpu_bytes), device = Int(m.gpu_bytes))
end
function inspect(st)
    CUDA.synchronize()
    trace = (CUDA.@profile external = false step!(st)).device
    copies = Dict{String,Tuple{Int,Int}}()
    for i in eachindex(trace.name)
        name = strip(trace.name[i])
        startswith(name, "[copy ") || continue
        previous = get(copies, name, (0, 0))
        copies[name] = (previous[1] + 1, previous[2] + Int(trace.size[i]))
    end
    @test !isempty(copies)
    return copies
end

@testset "Complete warmed steps on an equilibrium $T" for T in (Float32, Float64)
    runs = (uniform(T, 2, nothing), uniform(T, 2, :scaled), uniform(T, 5 / 3, :scaled))
    labels = (:quadratic, :scaled_square, :scaled_five_thirds)
    for st in runs, _ = 1:4
        sample(st)
    end
    observations = [NamedTuple[] for _ = 1:3]
    for i = 1:21
        for j in mod1.(i .+ (0:2), 3)
            push!(observations[j], sample(runs[j]))
        end
    end
    copies = map(inspect, runs)
    @test copies[1] == copies[2] == copies[3]
    for (policy, st, v, transfers) in zip(labels, runs, observations, copies)
        s = cuda_hybrid_host_snapshot(st)
        @test all(isone, s.fields.n)
        @test all(==(T(1 / 2)), s.fields.pe)
        @test all(iszero, s.fields.E)
        @test all(iszero, only(s.species).v)
        println((;
            T,
            policy,
            us = median(getproperty.(v, :us)),
            host = median(getproperty.(v, :host)),
            device = median(getproperty.(v, :device)),
            transfers,
            samples = v,
        ))
        flush(stdout)
    end
end
