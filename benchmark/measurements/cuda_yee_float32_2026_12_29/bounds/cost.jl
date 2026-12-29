using HybridPlasmaPIC, Test, LinearAlgebra
import CUDA
@assert CUDA.functional() && CUDA.cuFFT.functional()
@assert realpath(pathof(HybridPlasmaPIC)) == realpath("src/HybridPlasmaPIC.jl")
@assert Threads.nthreads() == BLAS.get_num_threads() == 1
CUDA.allowscalar(false)
@show VERSION pathof(HybridPlasmaPIC) pkgversion(CUDA) CUDA.name(CUDA.device())
const X = Base.get_extension(HybridPlasmaPIC, :HybridPlasmaPICCUDAExt)

device(a::Vector{T}) where {T} = CUDA.CuArray{T,1,CUDA.DeviceMemory}(a)
function model(T, n, ppc, proof, spread)
    p = ParticleSet{1,T}(n * ppc; q = -1, m = 1)
    for i in eachindex(p.weight)
        p.x[1][i] = mod(i - 1, n) + (spread ? T(0.125 + mod(i * 0.38196601125, 0.75)) : T(0.125))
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

function costs(T, n, proof, spread)
    st = init!(model(T, n, 4, proof, spread))
    for i = 1:9
        step!(st)
    end
    mktempdir() do dir
        state = cuda_yee_em_host_snapshot(st)
        raw = joinpath(dir, "raw")
        arc = joinpath(dir, "archive")
        mismatch() = X._cye_charge_mismatch(state, st, nothing, state.fields.rho)
        validate() = X._cye_validate_saved_charge(state, st)
        @assert iszero(mismatch())
        ops = (
            (:replay, validate),
            (:save, () -> save_checkpoint(raw, st)),
            (:load, () -> load_checkpoint!(st, raw)),
            (:archive, () -> archive_run(arc, st; rng_seed = 13)),
            (:read, () -> load_archive!(st, arc)),
        )
        for (_, f) in ops
            f()
        end
        @assert isequal(cuda_yee_em_host_snapshot(st), state)
        GC.gc()
        for i = 1:11
            for (label, f) in ops
                x = @timed f()
                println(
                    "sample ",
                    n,
                    " ",
                    T,
                    " ",
                    proof,
                    " ",
                    spread,
                    " ",
                    i,
                    " ",
                    label,
                    " ",
                    x.time,
                    " ",
                    x.bytes,
                    " ",
                    x.gctime,
                )
            end
            @assert isequal(cuda_yee_em_host_snapshot(st), state)
            flush(stdout)
        end
        println(
            "sizes ",
            n,
            " ",
            T,
            " ",
            proof,
            " ",
            spread,
            " ",
            filesize(raw),
            " ",
            filesize(arc),
        )
    end
    @show Sys.maxrss()
end
for n in (257, 4096), T in (Float32, Float64), proof in (:batch, :particle), spread in (false, true)
    costs(T, n, proof, spread)
end
