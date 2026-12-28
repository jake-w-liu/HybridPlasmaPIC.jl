# Measure one synchronized step excluding construction, archive and snapshot.
using HybridPlasmaPIC, Test, Statistics
import CUDA
CUDA.functional() && CUDA.cuFFT.functional() || error("NVIDIA GPU and cuFFT required")
CUDA.allowscalar(false)
@show VERSION Base.pkgversion(CUDA) CUDA.name(CUDA.device()) pathof(HybridPlasmaPIC)
dev(a::Vector{T}) where {T} = CUDA.CuArray{T,1,CUDA.DeviceMemory}(a)
function build(n::NTuple{D}, T) where {D}
    rows = 4prod(n)
    p = ParticleSet{D,T}(rows; q = -1, m = 1)
    inds = CartesianIndices(n)
    for i = 1:rows
        p.id[i] = i
        p.weight[i] = T(1 / 4)
        p.v[2][i] = T(1 / 8)
        for j = 1:D
            p.x[j][i] = inds[mod1(i, prod(n))][j] - 1
        end
    end
    a = ParticleSet{D,T}(
        map(dev, p.x),
        map(dev, p.v),
        dev(p.weight),
        dev(p.id),
        dev(p.tag),
        p.q,
        p.m,
    )
    st = cuda_implicit_empic(
        n,
        T.(n),
        a;
        dt = T(1 / 8),
        c = 2,
        background_charge = 1,
        nonlinear_atol = T === Float32 ? eps(T) / 8 : 64eps(T),
    )
    return init!(st)
end
function trace_step(st)
    result = CUDA.@profile external = false step!(st)
    rows = result.device
    copies = Dict{Tuple{String,Int},Int}()
    calls = Dict{String,Int}()
    for i in eachindex(rows.name)
        name = strip(rows.name[i])
        if startswith(name, "[copy ")
            key = (String(name), Int(rows.size[i]))
            copies[key] = get(copies, key, 0) + 1
        elseif !startswith(name, "[")
            calls[name] = get(calls, name, 0) + 1
        end
    end
    @test !isempty(calls) && !isempty(copies)
    external = filter(row -> !occursin("device to device", first(row)[1]), copies)
    bytes = sum(k[2] * v for (k, v) in external)
    @test all(
        k[2] <= 8 || (startswith(k[1], "[copy device to ") && k[2] in (72, 3600)) for
        k in keys(external)
    )
    @test count(k -> k[2] == 3600, keys(external)) == 1
    reports = sum(k[2] * v for (k, v) in external if k[2] >= 72)
    @test reports <= 3600 + 72 * (4 + 2st.latest.iterations)
    @test bytes - reports <= 8
    return (;
        iterations = st.latest.iterations,
        bytes,
        kernels = sum(values(calls)),
        copies = sort!(collect(copies); by = first),
    )
end
function sample(st)
    r = CUDA.@timed step!(st)
    return (r.time, r.cpu_bytes, r.gpu_bytes, st.latest.iterations)
end
function check(st, T)
    s = cuda_implicit_em_host_snapshot(st)
    phase = 2s.step * atan(1 / 16)
    @test maximum(abs, s.fields.E[2] .- sin(phase) / 8) < 100eps(T)
    @test maximum(abs, only(s.species).v[2] .- cos(phase) / 8) < 100eps(T)
    @test maximum(abs, s.fields.rho) <= 32eps(T)
    @test maximum(x -> maximum(abs, x), s.fields.B) <= 32eps(T)
    return s.step
end
function measure(n, T)
    st = build(n, T)
    for i = 1:4
        sample(st)
    end
    @test check(st, T) == 4
    trace = trace_step(st)
    GC.gc(true)
    data = map(_ -> sample(st), 1:15)
    med = ntuple(d -> median(x[d] for x in data), 4)
    @test check(st, T) == 20
    println((; n, T, trace, med, data))
    flush(stdout)
    nothing
end
@testset "Synchronized uniform plasma oscillation" begin
    for T in (Float32, Float64), n in ((9, 9, 9), (17, 17, 17), (33, 33, 33))
        @testset "$T $n" begin
            measure(n, T)
        end
        GC.gc(true)
        CUDA.reclaim()
    end
end
