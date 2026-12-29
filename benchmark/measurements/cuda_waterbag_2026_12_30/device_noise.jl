module WarmNoiseCUDA
using Test, HybridPlasmaPIC, LinearAlgebra
import CUDA
include("noise.jl")
const Noise = WaterbagNoise
const W = Noise.W
@assert realpath(pathof(HybridPlasmaPIC)) == realpath(joinpath(pwd(), "src", "HybridPlasmaPIC.jl"))
@assert CUDA.functional() && CUDA.cuFFT.functional()
if !isnothing(Base.find_package("MPI"))
    import MPI
    @assert !MPI.Initialized()
end
CUDA.allowscalar(false)
println(
    "backend ",
    (;
        VERSION,
        threads = Threads.nthreads(),
        blas = BLAS.get_num_threads(),
        source = pathof(HybridPlasmaPIC),
        cuda = pkgversion(CUDA),
        driver = CUDA.driver_version(),
        runtime = CUDA.runtime_version(),
        device = CUDA.name(CUDA.device()),
    ),
)

gpu(x::Vector{T}) where {T} = CUDA.CuArray{T,1,CUDA.DeviceMemory}(x)
function setup(K)
    p = ParticleSet{1,Float64}(Noise.M * K; q = W.q, m = W.mass)
    p.weight .= W.density / K
    row = ParticleSet{1,Float64}(
        map(gpu, p.x),
        map(gpu, p.v),
        gpu(p.weight),
        gpu(p.id),
        gpu(p.tag),
        p.q,
        p.m,
    )
    st = cuda_electrostatic_stepper(
        (Noise.M,),
        (W.L,),
        row;
        dt = Noise.dt,
        shape = PCS(),
        background_charge = W.background,
        charge_sum = :signed_bins,
        relativistic_c = W.light,
    )
    return st, p, row
end
function sample(K, seed, st, p, row)
    u = Noise.initial(K, seed)
    for i in eachindex(u)
        p.x[1][i] = mod(i - 1, Noise.M) + 0.5
        p.v[1][i] = u[i] / W.gammaof(u[i])
        p.v[2][i] = 1 / W.gammaof(u[i])
    end
    copyto!(row.x[1], p.x[1])
    foreach(copyto!, row.v, p.v)
    CUDA.synchronize()
    init!(st)
    for _ = 1:32
        step!(st)
    end
    @assert st.time == 1 && st.step == 32 && only(st.species) === row
    e = W.mode(Array(st.fields.E[1]))
    rho = W.mode(Array(st.fields.rho))
    reference = Noise.sample(K, seed)
    return (; e, err = abs(e - reference.final) / W.A, gauss = abs(im * W.kappa(1) * e - rho) / W.A)
end
@testset "D1 random uniform proper speeds, fixed grid and time" for seeds in Noise.blocks
    sets = map(Noise.counts) do K
        st, p, row = setup(K)
        rows = [sample(K, seed, st, p, row) for seed in seeds]
        err = maximum(r -> r.err, rows)
        gauss = maximum(r -> r.gauss, rows)
        println((; K, seeds, err, gauss))
        @test err < 1e-9
        @test gauss < 64eps(Float64)
        flush(stdout)
        return getproperty.(rows, :e)
    end
    println((; seeds, metrics = Noise.report(sets)))
    flush(stdout)
end
end
