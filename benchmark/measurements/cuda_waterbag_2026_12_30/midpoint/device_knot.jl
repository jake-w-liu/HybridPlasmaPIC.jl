module KnotDevice
using Test, HybridPlasmaPIC, LinearAlgebra
import CUDA
include("knot.jl")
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
function marker(x::T, q, w, id) where {T}
    p = ParticleSet{1,T}(1; q = T(q), m = one(T))
    p.x[1][1] = x
    p.weight[1] = w
    p.id[1] = id
    return ParticleSet{1,T}(
        map(gpu, p.x),
        map(gpu, p.v),
        gpu(p.weight),
        gpu(p.id),
        gpu(p.tag),
        p.q,
        p.m,
    )
end
snap(st) = cuda_electrostatic_host_snapshot(st)
build(g, rows, proper) = init!(
    cuda_electrostatic_stepper(
        (8,),
        (8g.h,),
        rows;
        shape = NGP(),
        dt = 1 / 16,
        charge_sum = proper ? :signed_bins : nothing,
        relativistic_c = proper ? 2 : nothing,
    ),
)
function test_pair(T, g, proper, mode)
    rows = [marker(g.left, 1, g.h, 1), marker(g.right, -1, g.h, 2)]
    st = build(g, rows, proper)
    a = snap(st)
    b = snap(step!(st))
    vhalf = g.E[3] / 32
    dx = (proper ? vhalf / sqrt(1 + (vhalf / 2)^2) : vhalf) / 16
    x1, x2 = (only(ps.x[1]) for ps in b.species)
    println(
        "pair ",
        (; T, proper, mode, a.fields.rho, E = a.fields.E[1][3], x1, x2, dx, expected = g.E[3]),
    )
    @test a.fields.rho == g.rho
    @test maximum(abs, a.fields.E[1] - g.E) <= 32eps(T)
    @test abs(Float64(x1) - g.left - dx) <= 8eps(T)
    @test abs(Float64(x2) - g.right + dx) <= 8eps(T)
    @test b.fields.rho == -g.rho
    mktempdir() do dir
        raw = joinpath(dir, "raw")
        save_checkpoint(raw, st)
        @test isequal(snap(load_checkpoint!(st, raw)), b)
    end
end
function test_probe(T, g, proper, mode)
    # Only the source at node 2 (zero based) deposits. Its field is zero
    # there but nonzero at 3. A positive weightless probe tests gathering.
    rows = [marker(2g.h, 1, g.h, 1), marker(g.left, 1, zero(T), 2)]
    st = build(g, rows, proper)
    a = snap(st)
    b = snap(step!(st))
    x = only(b.species[2].x[1])
    v = only(b.species[2].v[1])
    println(
        "probe ",
        (; T, proper, mode, x0 = g.left, x, v, E2 = a.fields.E[1][3], E3 = a.fields.E[1][4]),
    )
    @test a.fields.rho == T[0, 0, 1, 0, 0, 0, 0, 0]
    @test abs(a.fields.E[1][3]) <= 8eps(T)
    @test abs(a.fields.E[1][4] - g.E[3]) <= 32eps(T)
    @test abs(x - g.left) <= 8eps(T)
    @test abs(v) <= 8eps(T)
end
@testset "Two sides of a represented NGP midpoint" begin
    for T in (Float32, Float64), proper in (false, true), mode in (:exact, :adjacent)
        @testset "$T proper=$proper $mode" begin
            g = PlaneKnot.geometry(T, mode)
            test_pair(T, g, proper, mode)
            test_probe(T, g, proper, mode)
            flush(stdout)
        end
    end
end
end
