module KnotDevice
using Test, HybridPlasmaPIC
import CUDA
using Serialization: serialize
@assert CUDA.functional() && CUDA.cuFFT.functional()
CUDA.allowscalar(false)
const Q = Rational{BigInt}
function geometry(T, mode)
    @assert mode in (:adjacent, :exact)
    h = mode == :adjacent ? nextfloat(one(T)) : one(T)
    left = mode == :adjacent ? T(2.5) + 2eps(T) : prevfloat(T(2.5))
    right = nextfloat(left)
    mid = 5Q(h) / 2
    @assert Q(left) < mid <= Q(right)
    # True quotient, ties up. Nodes are zero based.
    node(x) = floor(Int, Q(x) / Q(h) + 1 // 2)
    nodes = (node(left), node(right))
    @assert nodes == (2, 3)
    rho = zeros(T, 8)
    rho[3] = 1
    rho[4] = -1
    # Direct odd spectral derivative solution on 8 nodes.
    k = 2pi / (8Float64(h))
    kernel(d) = sum(m -> sinpi(m * d / 4) / (m * k), 1:3) / 4
    E = [kernel(j - 2) - kernel(j - 3) for j = 0:7]
    return (; h, left, right, mid, nodes, rho, E)
end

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
    @test a.configuration.ngp === :physical_midpoint
    @test a.fields.rho == g.rho
    @test maximum(abs, a.fields.E[1] - g.E) <= 32eps(T)
    @test abs(Float64(x1) - g.left - dx) <= 8eps(T)
    @test abs(Float64(x2) - g.right + dx) <= 8eps(T)
    @test b.fields.rho == -g.rho
    mktempdir() do dir
        raw = joinpath(dir, "raw")
        save_checkpoint(raw, st)
        @test isequal(snap(load_checkpoint!(st, raw)), b)
        # A malformed arithmetic policy cannot take the legacy path.
        bad = (; b..., configuration = (; b.configuration..., ngp = :other))
        serialize(raw, bad)
        @test_throws ArgumentError load_checkpoint!(st, raw)
        @test isequal(snap(st), b)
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
    @test a.fields.rho == T[0, 0, 1, 0, 0, 0, 0, 0]
    @test abs(a.fields.E[1][3]) <= 8eps(T)
    @test abs(a.fields.E[1][4] - g.E[3]) <= 32eps(T)
    @test abs(x - g.left) <= 8eps(T)
    @test abs(v) <= 8eps(T)
end
@testset "Two sides of a represented NGP midpoint" begin
    for T in (Float32, Float64), proper in (false, true), mode in (:exact, :adjacent)
        @testset "$T proper=$proper $mode" begin
            g = geometry(T, mode)
            test_pair(T, g, proper, mode)
            test_probe(T, g, proper, mode)
            flush(stdout)
        end
    end
end
end
