using HybridPlasmaPIC, Test
import CUDA
CUDA.functional() || error("Physical NVIDIA device required")
CUDA.allowscalar(false)

dev(a::Array{T,D}) where {T,D} = CUDA.CuArray{T,D,CUDA.DeviceMemory}(a)
dev(ps::ParticleSet{D,T}) where {D,T} = ParticleSet{D,T}(
    map(dev, ps.x),
    map(dev, ps.v),
    dev(ps.weight),
    dev(ps.id),
    dev(ps.tag),
    ps.q,
    ps.m,
)

# Sum the complete cardinal basis over periodic copies. The primary
# coordinate uses exact rational reduction before rounding to the grid.
function basis(shape, x, node, n)
    shape isa NGP && return Float64(mod(floor(Int, x) + (x - floor(x) >= 0.5), n) == node)
    sum(-2:2) do j
        r = abs(x - node - j * n)
        shape isa CIC && return max(0.0, 1 - r)
        shape isa TSC && return r <= 0.5 ? 0.75 - r * r : max(0, 1.5 - r)^2 / 2
        r <= 1 ? 2 / 3 - r^2 + r^3 / 2 : max(0, 2 - r)^3 / 6
    end
end

function probe(T, n::NTuple{D}, shape, k) where {D}
    L = ntuple(d -> T(3 * n[d] / 8), D)
    g = FourierGrid(n, L)
    ps = ParticleSet{D,T}(k)
    Q = Rational{BigInt}
    coordinates = map(1:D) do d
        half = g.dx[d] / 2
        choices = T[
            0,
            -half,
            prevfloat(half),
            half,
            nextfloat(half),
            L[d],
            prevfloat(L[d]),
            -2L[d]-half,
            floatmax(T),
            -floatmax(T),
            -floatmin(T),
            0.125,
        ]
        for p = 1:k
            ps.x[d][p] = choices[mod1(p + 3d, length(choices))]
        end
        [Float64(T(mod(Q(x), Q(L[d]))) / g.dx[d]) for x in ps.x[d]]
    end
    vals = T[(mod(5p, 19) - 9) / 16 for p = 1:k]
    field = ntuple(c -> [T((sum(Tuple(I)) - c) / 8) for I in CartesianIndices(n)], 3)
    ref = zeros(Float64, n)
    force = ntuple(_ -> zeros(Float64, k), 3)
    for p = 1:k, I in CartesianIndices(n)
        w = prod(d -> basis(shape, coordinates[d][p], I[d] - 1, n[d]), 1:D)
        ref[I] += w * vals[p]
        for c = 1:3
            force[c][p] += w * field[c][I]
        end
    end
    gpu = dev(ps)
    data = dev(vals)
    mesh = map(dev, field)
    rho = dev(fill(T(17), n))
    outputs = ntuple(_ -> dev(fill(T(-1), k)), 3)
    scalar = dev(zeros(T, k))
    @test deposit_scalar!(rho, gpu, data, g, shape) === rho
    @test gather_vector!(outputs, mesh, gpu, g, shape) === outputs
    @test gather_scalar!(scalar, mesh[1], gpu, g, shape) === scalar
    @test Array(scalar) == Array(outputs[1])
    deposit = Array(rho)
    @test maximum(abs, deposit - ref) <= 64eps(T) * max(1, maximum(abs, ref))
    @test abs(sum(Float64, deposit) - sum(Float64, vals; init = 0.0)) <=
          32eps(T) * sum(abs, Float64.(vals))
    for c = 1:3
        f = Array(outputs[c])
        @test maximum(abs, f - force[c]; init = 0.0) <= 32eps(T)
        marker = sum(Float64.(vals) .* f)
        grid = sum(Float64.(field[c]) .* deposit)
        @test abs(marker - grid) <= 64eps(T) * sum(abs, Float64.(vals))
    end
end

@testset "Public periodic CUDA coupling $T $n" for T in (Float32, Float64),
    n in ((5,), (2, 5), (3, 2, 4))

    for shape in (NGP(), CIC(), TSC(), PCS()), count in (0, 1, 255, 256, 257, 513)
        probe(T, n, shape, count)
    end
end

@testset "Public CUDA coupling is atomic on rejection $T" for T in (Float32, Float64)
    g = FourierGrid((4,), (T(4),))
    host = ParticleSet{1,T}(4)
    host.x[1] .= T[0, 1, 2, 3]
    ps = dev(host)
    good = dev(T[1, 2, 3, 4])
    bad = dev(T[1, 2, 3, NaN])
    out = ntuple(c -> dev(fill(T(c + 1), 4)), 3)
    old = map(Array, out)
    fields = (good, good, good)
    @test_throws DimensionMismatch gather_vector!(out, (good, good, dev(zeros(T, 3))), ps, g, PCS())
    @test_throws DimensionMismatch gather_vector!(
        (out[1], out[2], dev(zeros(T, 3))),
        fields,
        ps,
        g,
        PCS(),
    )
    @test_throws ArgumentError gather_vector!(out, (good, good, bad), ps, g, CIC())
    @test_throws ArgumentError gather_vector!((out[1], out[1], out[2]), fields, ps, g, NGP())
    @test_throws ArgumentError gather_vector!(out, (good, out[1], good), ps, g, TSC())
    @test_throws ArgumentError gather_scalar!(ps.x[1], good, ps, g, CIC())
    @test_throws ArgumentError deposit_scalar!(ps.weight, ps, good, g, NGP())
    @test_throws ArgumentError deposit_scalar!(good, ps, good, g, PCS())
    @test_throws ArgumentError deposit_scalar!(out[1], ps, bad, g, CIC())
    copyto!(ps.x[1], bad)
    @test_throws ArgumentError gather_vector!(out, fields, ps, g, NGP())
    @test_throws ArgumentError deposit_scalar!(out[1], ps, good, g, CIC())
    copyto!(ps.x[1], dev(zeros(T, 4)))
    @test_throws ArgumentError deposit_scalar!(out[1], ps, dev(fill(floatmax(T), 4)), g, NGP())
    copyto!(ps.x[1], host.x[1])
    @test map(Array, out) == old
    @test Array(good) == T[1, 2, 3, 4]
    @test Array(ps.weight) == host.weight
    ctx, stream = CUDA.context(), CUDA.stream()
    alt = CUDA.CuStream()
    CUDA.stream!(alt) do
        @test CUDA.stream() === alt
        @test_throws ArgumentError gather_vector!(out, (good, good, bad), ps, g, CIC())
        @test CUDA.stream() === alt && CUDA.context() == ctx
        gather_vector!(out, fields, ps, g, NGP())
        @test CUDA.stream() === alt && CUDA.context() == ctx
    end
    @test CUDA.stream() === stream && CUDA.context() == ctx
    @test all(x -> Array(x) == Array(good), out)
    deposit_scalar!(out[1], ps, good, g, NGP())
    @test Array(out[1]) == Array(good)
end
