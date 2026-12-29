using HybridPlasmaPIC, Test, LinearAlgebra
import CUDA
@assert CUDA.functional() && CUDA.cuFFT.functional()
@assert realpath(pathof(HybridPlasmaPIC)) == realpath("src/HybridPlasmaPIC.jl")
@assert Threads.nthreads() == BLAS.get_num_threads() == 1
CUDA.allowscalar(false)
@show VERSION pathof(HybridPlasmaPIC) pkgversion(CUDA) CUDA.name(CUDA.device())
const X = Base.get_extension(HybridPlasmaPIC, :HybridPlasmaPICCUDAExt)

device(a::Vector{T}) where {T} = CUDA.CuArray{T,1,CUDA.DeviceMemory}(a)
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

function build(label, n)
    if label === :layer
        j = zeros(n + 1)
        j[2] = 0.25
        st = cuda_yee_em_stepper(
            (n,),
            (Float64(n),);
            dt = 1 / 32,
            boundaries = (:pec,),
            conductive_layer = (cells = ((2, 2),), peak_rate = ((1.0, 2.0),)),
            prescribed_current = true,
            E = (j, zeros(n + 1)),
        )
        current_impulse = (device(-j), device(j))
        return st, () -> step!(st; current_impulse), cuda_yee_em_host_snapshot
    end
    p = ParticleSet{1,Float64}(2n; q = -1, m = 1)
    for j in eachindex(p.weight)
        p.x[1][j] = mod(j - 1, n) + 0.125
        p.weight[j] = 0.5
        p.v[1][j] = 0.125
    end
    ps = ParticleSet{1,Float64}(
        map(device, p.x),
        map(device, p.v),
        device(p.weight),
        device(p.id),
        device(p.tag),
        p.q,
        p.m,
    )
    if label === :es
        st = init!(
            cuda_implicit_electrostatic_stepper(
                n,
                Float64(n),
                [ps];
                dt = 1 / 32,
                background_charge = 1,
            ),
        )
        return st, () -> step!(st), cuda_implicit_electrostatic_host_snapshot
    end
    @assert label === :batch
    st = init!(cuda_yee_em_stepper((n,), (Float64(n),), ps; dt = 1 / 32, background_charge = 1))
    return st, () -> step!(st), cuda_yee_em_host_snapshot
end

function measure(label, n, st, advance, snapshot)
    for _ = 1:3
        advance()
    end
    mktempdir() do dir
        raw, arc = joinpath(dir, "raw"), joinpath(dir, "archive")
        save() = save_checkpoint(raw, st)
        archive() = archive_run(arc, st; rng_seed = 88)
        loadraw() = load_checkpoint!(st, raw)
        loadarc() = load_archive!(st, arc)
        key = string(label, " ", n)
        for pass = 0:11
            record(key, pass, "step", advance)
            s = snapshot(st)
            @test s.step == 4 + pass
            record(key, pass, "save", save)
            record(key, pass, "archive", archive)
            @test isequal(s, snapshot(st))
            record(key, pass, "raw", loadraw)
            @test isequal(s, snapshot(st))
            record(key, pass, "read", loadarc)
            @test isequal(s, snapshot(st))
            flush(stdout)
        end
    end
    @show Sys.maxrss()
end
@testset "Warm physical step, write and replay" begin
    for label in (:es, :layer, :batch), n in (64, 1024)
        measure(label, n, build(label, n)...)
    end
end
