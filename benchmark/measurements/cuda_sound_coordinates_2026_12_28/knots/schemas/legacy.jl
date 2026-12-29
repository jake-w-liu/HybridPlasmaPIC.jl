using HybridPlasmaPIC, Test, LinearAlgebra, Serialization
import CUDA, MPI
@assert !MPI.Initialized() && !haskey(ENV, "PMI_RANK")
@assert VERSION == v"1.13.5"
@assert CUDA.functional() && CUDA.cuFFT.functional()
CUDA.allowscalar(false)
BLAS.set_num_threads(1)
@assert BLAS.get_num_threads() == 1
const cu = Base.get_extension(HybridPlasmaPIC, :HybridPlasmaPICCUDAExt)
@assert startswith(pathof(HybridPlasmaPIC), pwd())
println(
    "Path ",
    pathof(HybridPlasmaPIC),
    " Julia ",
    VERSION,
    " CUDA.jl ",
    Base.pkgversion(CUDA),
    " ",
    CUDA.name(CUDA.device()),
    " scalar off, BLAS ",
    BLAS.get_num_threads(),
)
flush(stdout)
device(x::Array{T,D}) where {T,D} = CUDA.CuArray{T,D,CUDA.DeviceMemory}(x)
device(p::ParticleSet{D,T}) where {D,T} = ParticleSet{D,T}(
    map(device, p.x),
    map(device, p.v),
    device(p.weight),
    device(p.id),
    device(p.tag),
    p.q,
    p.m,
)
function experiment(mode, T, phase)
    n = (5,)
    L = phase == :regular ? (T(5),) : (T(1),)
    p = ParticleSet{1,T}(1; q = -1, m = 1)
    p.x[1][1] = T(phase == :regular ? 3.0 : 0.6)
    p.v[1][1] = T(0.1)
    p.weight[1] = L[1]
    p.id[1] = 1
    make() =
        cuda_implicit_empic(n, L, device(p); dt = T(1 / 64), shape = CIC(), background_charge = 1)
    st = init!(make())
    for j = 0:2
        a = cuda_implicit_em_host_snapshot(st)
        dir = joinpath(ARGS[2], "historical-$(T)-$(phase)-$(j)")
        raw = dir * ".dat"
        println((T, phase, j, a.schema, a.species[1].x[1], a.offsets[1][1], a.fields.rho))
        if mode == "write"
            save_checkpoint(raw, st)
            archive_run(dir, st; rng_seed = 17)
            println("old write ok")
        else
            old = deserialize(raw)
            println("peak new vs old density delta ", maximum(abs, old.fields.rho .- a.fields.rho))
            for (load, path) in ((load_checkpoint!, raw), (load_archive!, dir))
                b = make()
                try
                    load(b, path)
                    restored = cuda_implicit_em_host_snapshot(b)
                    @test isequal((; old..., runtime = restored.runtime), restored)
                    if j < 2
                        oldnext =
                            deserialize(joinpath(ARGS[2], "historical-$(T)-$(phase)-$(j+1).dat"))
                        next = cuda_implicit_em_host_snapshot(step!(b))
                        @test isequal((; oldnext..., runtime = next.runtime), next)
                    end
                    println(load, " passed")
                catch err
                    println(load, " failed: ", sprint(showerror, err))
                    mode == "verify" && rethrow()
                end
            end
        end
        flush(stdout)
        j == 2 || step!(st)
    end
end
@assert ARGS[1] in ("write", "verify", "probe")
@testset "Earlier implicit spectral raw and archive states" for T in (Float64, Float32),
    phase in (:fractional, :regular)

    experiment(ARGS[1], T, phase)
end
