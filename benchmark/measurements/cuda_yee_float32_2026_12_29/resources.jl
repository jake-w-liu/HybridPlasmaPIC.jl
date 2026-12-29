using HybridPlasmaPIC, Test, LinearAlgebra
import CUDA
@assert CUDA.functional() && CUDA.cuFFT.functional()
@assert realpath(pathof(HybridPlasmaPIC)) == realpath("src/HybridPlasmaPIC.jl")
@assert Threads.nthreads() == BLAS.get_num_threads() == 1
CUDA.allowscalar(false)
@show VERSION pathof(HybridPlasmaPIC) pkgversion(CUDA) CUDA.name(CUDA.device())
const X = Base.get_extension(HybridPlasmaPIC, :HybridPlasmaPICCUDAExt)

device(a::Vector{T}) where {T} = CUDA.CuArray{T,1,CUDA.DeviceMemory}(a)
function model(T, n, ppc, proof)
    p = ParticleSet{1,T}(n * ppc; q = -1, m = 1)
    for i in eachindex(p.weight)
        p.x[1][i] = mod(i - 1, n) + 0.125f0
        p.weight[i] = 1 / ppc
        p.v[2][i] = 0.125f0
        p.v[3][i] = -0.0625f0
    end
    ps = ParticleSet{1,T}(
        map(device, p.x),
        map(device, p.v),
        device(p.weight),
        device(p.id),
        device(p.tag),
        p.q,
        p.m,
    )
    return cuda_yee_em_stepper(
        (n,),
        (T(n),),
        ps;
        dt = 1 / 32,
        shape = TSC(),
        background_charge = 1,
        mean_electric_x = 1 / 8,
        subcycles = 2,
        boris_certificate = proof,
        current_correction = :longitudinal,
    )
end

function record(label, pass, name, f)
    x = CUDA.@timed f()
    pass > 0 && println(
        "sample ",
        label,
        " ",
        pass,
        " ",
        name,
        " ",
        x.time,
        " ",
        x.cpu_bytes,
        " ",
        x.gpu_bytes,
    )
    return nothing
end

function profile(st)
    p = CUDA.@profile external = false step!(st)
    copies = Dict{String,Tuple{Int,Int,Int}}()
    t = p.device
    for i in eachindex(t.name)
        name = strip(t.name[i])
        startswith(name, "[copy ") || continue
        count, bytes, peak = get(copies, name, (0, 0, 0))
        v = Int(t.size[i])
        copies[name] = (count + 1, bytes + v, max(peak, v))
    end
    @test any(s -> occursin("device to ", s) && !occursin("device to device", s), keys(copies))
    return copies
end

function measure(n, proof)
    states = map(T -> init!(model(T, n, 4, proof)), (Float64, Float32))
    for (j, st) in enumerate(states)
        T = (Float64, Float32)[j]
        for k = 1:4
            step!(st)
        end
        addr(a) = sort!(UInt.(pointer.(X._cye_owned(a))))
        old = addr(st)
        rows = profile(st)
        @test addr(st) == old
        println("profile ", n, " ", proof, " ", T, " ", sum(sizeof, X._cye_owned(st)), " ", rows)
        flush(stdout)
    end
    mktempdir() do dir
        for pass = 0:11
            for j in (iseven(pass) ? (1, 2) : (2, 1))
                T = (Float64, Float32)[j]
                state = states[j]
                path = joinpath(dir, string(T))
                label = string(n, " ", proof, " ", T)
                record(label, pass, "setup", () -> init!(model(T, n, 4, proof)))
                record(label, pass, "step", () -> step!(state))
                record(label, pass, "diagnostics", () -> cuda_yee_em_host_diagnostics(state))
                record(label, pass, "save", () -> save_checkpoint(path, state))
                s = cuda_yee_em_host_snapshot(state)
                record(label, pass, "restore", () -> load_checkpoint!(state, path))
                @test isequal(cuda_yee_em_host_snapshot(state), s)
                @test s.step == 6 + pass
                @test eltype(s.fields.rho) == T
                flush(stdout)
            end
        end
    end
    @show Sys.maxrss()
    return nothing
end
@testset "Physical Yee resource comparison" begin
    for proof in (:batch, :particle), n in (257, 4096)
        measure(n, proof)
    end
end
