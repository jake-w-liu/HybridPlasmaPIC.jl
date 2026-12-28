using Test, LinearAlgebra, Serialization
import CUDA
using HybridPlasmaPIC
const HP = HybridPlasmaPIC
const HI = Base.get_extension(HP, :HybridPlasmaPICCUDAExt)
const root174 = abspath(ARGS[2])
println(
    VERSION,
    " ",
    Base.pkgversion(CUDA),
    " ",
    CUDA.name(CUDA.device()),
    " ",
    CUDA.runtime_version(),
    " ",
    pathof(HP),
    " threads=",
    Threads.nthreads(),
    " blas=",
    BLAS.get_num_threads(),
)
@assert Threads.nthreads() == 1 && BLAS.get_num_threads() == 1 && VERSION >= v"1.13.0"
@assert realpath(pkgdir(HP)) == realpath(pwd())
@assert CUDA.functional() && HI !== nothing && isdefined(HI, :_ces_bound_bath)
CUDA.allowscalar(false)
println("A174 prepared");
flush(stdout);
dev174(a) = CUDA.CuArray{eltype(a),1,CUDA.DeviceMemory}(a)
snap174 = HP.cuda_electrostatic_host_snapshot
diag174 = HP.cuda_electrostatic_host_diagnostics
function make174(
    D,
    T;
    n = (5, 4, 3)[1:D],
    L = T.(n),
    counts = (0, 0),
    shape = CIC(),
    dt = 0.125,
    fill! = identity,
    q = (-1, 1),
    m = (3, 11),
    kw...,
)
    rows = map(1:2) do s
        r = ParticleSet{D,T}(counts[s]; q = T(q[s]), m = T(m[s]))
        for i = 1:counts[s]
            r.id[i] = UInt64((s - 1) * 100 + i)
            r.tag[i] = UInt32(i % 3)
            r.weight[i] = T((i % 4) / 32)
            for d = 1:D
                r.x[d][i] = T(mod((9 * s + 13 * i + 7 * d) / 16, L[d]))
            end
            for d = 1:3
                r.v[d][i] = T((-1)^(s + i + d) * (s + 2 * i + 3 * d) / 64)
            end
        end
        fill!((s, r))
        ParticleSet{D,T}(
            map(dev174, r.x),
            map(dev174, r.v),
            dev174(r.weight),
            dev174(r.id),
            dev174(r.tag),
            r.q,
            r.m,
        )
    end
    st = HP.cuda_electrostatic_stepper(n, L, rows; dt, shape, charge_sum = :signed_bins, kw...)
    init!(st)
    return st
end
include("restart.jl")

if first(ARGS) == "write"
    mkdir(root174)
    include("boundaries.jl")
    include(joinpath(@__DIR__, "physical.jl"))
    @testset "A174 independent tensor DFT, OU map, finite source, fresh replay" begin
        for D in (2, 1, 3), T in (Float32, Float64), isphoto in (false, true)
            @testset "D$D $T, photo=$isphoto" begin
                physics174(D, T, isphoto)
            end
        end
    end

    # Complete the physical fixtures and their finalizers before sampling live storage.
    GC.gc(true)
    CUDA.synchronize()
    include("cost.jl")
    @testset "Writer" begin
        save174()
    end
elseif first(ARGS) == "cross"
    @testset "Continuation across CUDA releases" begin
        reload174(ARGS[3])
    end
elseif first(ARGS) == "read"
    @testset "Continuation after changing marker counts" begin
        reload174()
    end
else
    error("Supply write or read and a scratch directory")
end
