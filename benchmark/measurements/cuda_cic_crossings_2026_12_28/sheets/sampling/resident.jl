include("line.jl")
using HybridPlasmaPIC
import CUDA
@assert !haskey(ENV, "PMI_RANK")
@assert VERSION == v"1.13.5" && Threads.nthreads() == 1 && BLAS.get_num_threads() == 1
@assert CUDA.functional() && CUDA.cuFFT.functional()
CUDA.allowscalar(false)
@assert samefile(joinpath(@__DIR__, "..", "..", "..", "..", ".."), pkgdir(HybridPlasmaPIC))
println((; VERSION, cuda = pkgversion(CUDA), gpu = CUDA.name(CUDA.device())))
device(x::Vector{T}) where {T} = CUDA.CuArray{T,1,CUDA.DeviceMemory}(x)
function physical(T, m, P, p, N, ref)
    a, q = labels(m, P)
    host = ParticleSet{1,T}(m * P; q = -1, m = 1)
    host.x[1] .= a
    host.v[1] .= q
    host.weight .= L / (m * P)
    host.id .= eachindex(a)
    row = ParticleSet{1,T}(
        map(device, host.x),
        map(device, host.v),
        device(host.weight),
        device(host.id),
        device(host.tag),
        host.q,
        host.m,
    )
    shape = (CIC(), TSC(), PCS())[p]
    st = init!(
        cuda_electrostatic_stepper((m,), (T(L),), row; dt = T(1 / N), shape, background_charge = 1),
    )
    for _ = 1:N-1
        step!(st)
    end
    CUDA.synchronize()
    sample = CUDA.@timed step!(st)
    CUDA.synchronize()
    snapshot = cuda_electrostatic_host_snapshot(st)
    r = only(snapshot.species)
    @test snapshot.time == 1 && snapshot.step == N && r.id == host.id
    x = Float64.(r.x[1]) - a
    v = Float64.(r.v[1])
    @. x -= L * round(x / L)
    error(X, V) = (maximum(abs, x - X), maximum(abs, v - V)) ./ A
    delta = error(ref.x, ref.v)
    @test maximum(delta) < (T === Float32 ? 6e-5 : 1e-9)
    measured = error(q * sin(1), q * cos(1))
    println((;
        T,
        shape = SHAPES[p],
        P,
        N,
        m,
        measured,
        delta,
        seconds = sample.time,
        bytes = sample.cpu_bytes,
        gpu_bytes = sample.gpu_bytes,
    ))
    return measured
end
function sequence(p, P, N)
    data = map(MESH) do m
        ref = line(m, P, p; N)
        z = map(T -> physical(T, m, P, p, N, ref), (Float32, Float64))
        (z..., ref.err)
    end
    for (i, T) in enumerate((:Float32, :Float64, :reference))
        e = getindex.(data, i)
        ps = orders.(e[1:end-1], e[2:end])
        ok = all(pass, ps)
        println((; T, shape = SHAPES[p], P, N, ok, ps))
    end
    flush(stdout)
end
@testset "Resident one-dimensional trajectories and discrete reference" begin
    for (p, loads) in enumerate(((1, 8, 32), (1, 2, 4), (1,))), P in loads, N in (128, 256)
        sequence(p, P, N)
    end
    println((; peak = Int(Sys.maxrss()), pool = CUDA.used_memory()))
end
