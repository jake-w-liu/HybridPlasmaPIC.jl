# Run outside MPI with one Julia thread. Use the same initially absent
# reference directory on both runs, first "save" then "check".
# julia ... resources.jl save|check DIR [oscillator|passive|all] [short|full]
module SpectralWorkTransfers
using HybridPlasmaPIC, Test, Statistics, Serialization
import CUDA
@assert VERSION >= v"1.13" && Threads.nthreads() == 1
@assert 2 <= length(ARGS) <= 4 && ARGS[1] in ("save", "check")
CUDA.functional() && CUDA.cuFFT.functional() || error("Physical CUDA and cuFFT required")
CUDA.allowscalar(false)
const X = Base.get_extension(HybridPlasmaPIC, :HybridPlasmaPICCUDAExt)
const SMALL = get(ARGS, 4, "short") == "short"
const MODE = get(ARGS, 3, "all")
const DIR = abspath(ARGS[2])
const SAVE = ARGS[1] == "save"
const COMPACT = isdefined(X, :_cpem_work)
@assert MODE in ("all", "oscillator", "passive")
SAVE && mkpath(DIR)
@show VERSION pathof(HybridPlasmaPIC) pkgversion(CUDA) CUDA.name(CUDA.device()) SAVE COMPACT
cu(a::Array{T,D}) where {T,D} = CUDA.CuArray{T,D,CUDA.DeviceMemory}(a)
dev(p::ParticleSet{D,T}) where {D,T} =
    ParticleSet{D,T}(map(cu, p.x), map(cu, p.v), cu(p.weight), cu(p.id), cu(p.tag), p.q, p.m)
function build(T, k, n_sub, kind)
    n = (k, k, k)
    oscillating = kind === :oscillator
    rows = if oscillating
        p = ParticleSet{3,T}(4prod(n); q = -1, m = 1)
        p.weight .= T(1 / 4)
        p.v[2] .= T(1 / 8)
        for i in eachindex(p.weight)
            p.id[i] = i
            index = CartesianIndices(n)[mod1(i, prod(n))]
            for d = 1:3
                p.x[d][i] = index[d] - 1
            end
        end
        [dev(p)]
    else
        tracer = ParticleSet{3,T}(2; q = 0, m = 1)
        tracer.x[1] .= (T(1 / 64), T(k - 1 / 64))
        tracer.v[1] .= (-1, 1)
        tracer.weight .= 1
        if kind === :stationary
            fixed = ParticleSet{3,T}(1; q = 1, m = 1)
            fixed.weight[1] = 1
            negative = ParticleSet{3,T}(1; q = -1, m = 1)
            negative.weight[1] = 1
            [dev(tracer), dev(fixed), dev(negative)]
        else
            [dev(tracer)]
        end
    end
    E = if kind === :wave
        fields = ntuple(_ -> zeros(T, n), 3)
        for i = 1:k
            fields[2][i, :, :] .= T(cospi(2 * (i - 1) / k) / 8)
        end
        map(cu, fields)
    end
    st = cuda_implicit_empic(
        n,
        T.(n),
        rows;
        E,
        n_sub,
        dt = T(1 / 8),
        c = 2,
        background_charge = Int(oscillating),
        mobile = kind === :stationary ? (true, false, false) : (true,),
        nonlinear_atol = oscillating && T === Float32 ? eps(T) / 8 : 64eps(T),
    )
    return init!(st)
end
function rawwork(st)
    words = Array(st.work_digits)
    exact = ntuple(5) do k
        total = sum(big(words[k+5j]) << (24j) for j = 0:89)
        total // (big(1) << 1074)
    end
    @test st.latest.work == exact
    left, right = findfirst(!iszero, words), findlast(!iszero, words)
    left === nothing && return 0
    return 80 * (1 + (right - 1) ÷ 10 - (left - 1) ÷ 10)
end
function profile(st)
    measured = CUDA.@profile external = false step!(st)
    trace = measured.device
    copies = Dict{Tuple{String,Int},Int}()
    kernels = 0
    for i in eachindex(trace.name)
        name = strip(trace.name[i])
        if startswith(name, "[copy ")
            occursin("device to device", name) && continue
            key = (String(name), Int(trace.size[i]))
            copies[key] = get(copies, key, 0) + 1
        elseif !startswith(name, "[")
            kernels += 1
        end
    end
    compact_bytes = rawwork(st)
    expected = COMPACT ? compact_bytes : 3600
    @test kernels > 0
    @test all(
        bytes <= 8 || (startswith(name, "[copy device to ") && bytes in (72, expected)) for
        (name, bytes) in keys(copies)
    )
    @test sum((v for (k, v) in copies if k[2] > 72); init = 0) == Int(expected > 0)
    bytes = sum(k[2] * v for (k, v) in copies)
    return (; kernels, bytes, compact_bytes, copies = sort!(collect(copies); by = first))
end
function sample(st)
    cost = CUDA.@timed step!(st)
    rawwork(st)
    return (cost.time, cost.cpu_bytes, cost.gpu_bytes, st.latest.iterations)
end
snap(st) = (; cuda_implicit_em_host_snapshot(st)..., runtime = nothing)
function check(T, k, n_sub, kind)
    st = build(T, k, n_sub, kind)
    for _ = 1:4
        sample(st)
    end
    trace = profile(st)
    GC.gc(true)
    data = map(_ -> sample(st), 1:15)
    med = ntuple(d -> median(x[d] for x in data), 4)
    @test all(x -> iszero(x[3]), data)
    a = snap(st)
    @test a.step == 20
    if kind === :oscillator
        phase = 2a.step * n_sub * atan(1 / (16n_sub))
        @test maximum(abs, a.fields.E[2] .- sin(phase) / 8) < 100eps(T)
        @test maximum(abs, only(a.species).v[2] .- cos(phase) / 8) < 100eps(T)
    else
        @test all(f -> all(iszero, f), (a.fields.J..., a.fields.Jraw..., a.fields.rho))
        @test all(iszero, a.latest.work[1:4])
        @test first(a.species).x[1] == T[k+1/64-20/8, 20/8-1/64]
    end
    path = joinpath(DIR, string(T, "-", k, "-", n_sub, "-", kind))
    if SAVE
        save_checkpoint(path, st)
        archive_run(path * ".archive", st; rng_seed = 17)
        serialize(path * ".next", snap(step!(st)))
    else
        before = snap(step!(st))
        expected = deserialize(path * ".next")
        @test isequal(before, expected)
        for (read!, file) in ((load_checkpoint!, path), (load_archive!, path * ".archive"))
            read!(st, file)
            @test isequal(snap(st), a)
            @test isequal(snap(step!(st)), expected)
        end
    end
    println((; T, k, kind, n_sub, trace, med, data))
    flush(stdout)
end
@testset "Spectral CUDA masks, transfers, zero-current paths and exact replay" begin
    for T in (Float32, Float64)
        if MODE != "passive"
            for k in (SMALL ? (9,) : (3, 9, 17)), n_sub in (SMALL ? (1, 4) : (1, 2, 4))
                check(T, k, n_sub, :oscillator)
            end
        end
        if MODE != "oscillator"
            for k in (SMALL ? (17,) : (9, 33, 65)), n_sub in (SMALL ? (2,) : (1, 4))
                for kind in (:stationary, :wave)
                    check(T, k, n_sub, kind)
                end
            end
        end
        GC.gc(true)
        CUDA.reclaim()
    end
end
end
