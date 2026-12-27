# A transverse loading variation, same represented weights, opposite charges.
# All initial charges cancel except a small sinusoidal imbalance in the ions.
using HybridPlasmaPIC, Test, Statistics, Serialization
import CUDA
CUDA.functional() && CUDA.cuFFT.functional() || error("Physical CUDA device required")
CUDA.allowscalar(false)
println((; julia = VERSION, cuda = pkgversion(CUDA), device = CUDA.name(CUDA.device())))
resident(a::Vector{T}) where {T} = CUDA.CuArray{T,1,CUDA.DeviceMemory}(a)
device(p::ParticleSet{D,T}) where {D,T} = ParticleSet{D,T}(
    map(resident, p.x),
    map(resident, p.v),
    resident(p.weight),
    resident(p.id),
    resident(p.tag),
    p.q,
    p.m,
)
snap(st) = cuda_electrostatic_host_snapshot(st)
function build(n::NTuple{D,Int}, T, shape, speed; proper = true, empty = false) where {D}
    count = empty ? 0 : 4prod(n)
    particles = map((1, 2)) do s
        p = ParticleSet{D,T}(count; q = s == 1 ? -1 : 1, m = s == 1 ? 1 : 4)
        if !empty
            for (i, I) in enumerate(CartesianIndices(n)), k = 1:4
                j = 4(i - 1) + k
                for d = 1:D
                    p.x[d][j] = T(I[d] - 1 + (2mod(k + d, 4) + 1) / 8)
                end
                a = sum(d -> Float64(p.x[d][j]) / n[d], 1:D)
                p.weight[j] = T((1 + (s == 2 ? cospi(2a) / 64 : 0)) / 4)
                p.v[3][j] = T(speed + cospi(2a) / 128)
                p.v[1][j] = T(sinpi(2a) / 128)
                p.id[j] = j + (s - 1) * count
            end
        end
        device(p)
    end
    return cuda_electrostatic_stepper(
        n,
        T.(n),
        collect(particles);
        dt = T(1 / 64),
        shape,
        charge_sum = :signed_bins,
        relativistic_c = proper ? one(T) : nothing,
    )
end
function transfers(st)
    CUDA.synchronize()
    trace = (CUDA.@profile external = false step!(st)).device
    copies = Dict{String,Tuple{Int,Int}}()
    for i in eachindex(trace.name)
        name = strip(trace.name[i])
        startswith(name, "[copy ") || continue
        old = get(copies, name, (0, 0))
        copies[name] = (old[1] + 1, old[2] + Int(trace.size[i]))
    end
    @test !isempty(copies)
    return copies
end
function compare(T, n)
    models = (init!(build(n, T, CIC(), 3 / 4; proper = false)), init!(build(n, T, CIC(), 3 / 4)))
    for _ = 1:3, st in models
        step!(st)
    end
    samples = (NamedTuple[], NamedTuple[])
    for t = 1:21
        for i in (isodd(t) ? (1, 2) : (2, 1))
            CUDA.synchronize()
            m = CUDA.@timed step!(models[i])
            push!(samples[i], (; us = m.time * 1e6, host = m.cpu_bytes, device = m.gpu_bytes))
        end
    end
    for i = 1:2
        st = models[i]
        transfers_now = transfers(st)
        report = cuda_electrostatic_host_diagnostics(st)
        @test report.step == 25
        @test report.projected_gauss_error < 64eps(T)
        us, host, device = map(k -> median(getproperty.(samples[i], k)), (:us, :host, :device))
        println((;
            T,
            n,
            i,
            us,
            host,
            device,
            transfers_now,
            raw = sizeof(st.raw),
            gauss = Float64(report.projected_gauss_error),
            data = samples[i],
        ))
    end
    flush(stdout)
end
function history(mode, directory, T, n, shape, speed)
    k = length(n)
    base = joinpath(directory, "$T-$k-$speed")
    current = build(n, T, shape, speed; empty = mode == "read")
    if mode == "write"
        init!(current)
    end
    for step in (0, 1)
        stem = base * "-step$step"
        raw = stem * ".ser"
        archive = stem * ".arc"
        if mode == "write"
            save_checkpoint(raw, current)
            archive_run(archive, current; rng_seed = 34)
            before = snap(current)
            step!(current)
            after = snap(current)
            @test after.step == step + 1
            serialize(stem * ".ref", (before, after))
        else
            before, after = deserialize(stem * ".ref")
            for (loader, path) in ((load_checkpoint!, raw), (load_archive!, archive))
                loader(current, path)
                actual = snap(current)
                @test isequal((; actual..., runtime = before.runtime), before)
                step!(current)
                advance = snap(current)
                @test isequal((; advance..., runtime = after.runtime), after)
                println((;
                    T,
                    n,
                    shape,
                    speed,
                    step,
                    loader,
                    schema = actual.schema,
                    from = before.runtime.cuda,
                    to = actual.runtime.cuda,
                ))
            end
        end
    end
end
function main(args)
    if args == ["cost"]
        @testset "Proper velocity cost for $T" for T in (Float32, Float64)
            for n in ((64, 64), (16, 16, 16))
                compare(T, n)
            end
        end
    else
        mode, directory = args
        @assert mode in ("write", "read")
        mkpath(directory)
        @testset "Fresh Cartesian proper velocity replay" begin
            for (n, shape) in (((7,), TSC()), ((5, 4), CIC()), ((5, 3, 2), PCS())),
                T in (Float32, Float64),
                speed in (0, 3 / 4)

                history(mode, directory, T, n, shape, speed)
            end
        end
    end
end
if abspath(PROGRAM_FILE) == @__FILE__
    main(ARGS)
end
