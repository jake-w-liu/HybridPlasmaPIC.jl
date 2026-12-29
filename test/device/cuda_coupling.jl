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

@testset "NGP resolves physical midpoints before quotient rounding in $T" for T in
                                                                              (Float32, Float64)
    Q = Rational{BigInt}
    for (n, L) in ((8, 8nextfloat(one(T))), (8, T(8)), (7, one(T)), (11, T(0.1)), (13, T(1.5)))
        g = FourierGrid((n,), (L,))
        h = only(g.dx)
        points = T[]
        for j = -2n:2n, turn in (-1, 0, 1)
            x = T((Q(j) + 1 // 2) * Q(h) + turn * Q(L))
            append!(points, (prevfloat(x), x, nextfloat(x)))
        end
        push!(points, zero(T), -zero(T), L, -L, floatmax(T), -floatmax(T))
        p = ParticleSet{1,T}(length(points))
        p.x[1] .= points
        nodes = [mod(floor(Int, mod(Q(x), Q(L)) / Q(h) + 1 // 2), n) + 1 for x in points]
        ps = dev(p)
        f = dev(T.(1:n))
        grid = similar(f)
        out = ntuple(_ -> dev(zeros(T, length(points))), 3)
        @test Array(gather_scalar!(out[1], f, ps, g, NGP())) == T.(nodes)
        @test all(a -> Array(a) == T.(nodes), gather_vector!(out, (f, f, f), ps, g, NGP()))
        deposit_scalar!(grid, ps, dev(ones(T, length(points))), g, NGP())
        @test Array(grid) == T[count(==(j), nodes) for j = 1:n]
    end
end

@testset "CUDA coupling on the negative side of the seam $T $n" for T in (Float32, Float64),
    n in ((5,), (5, 3), (5, 3, 2))

    g = FourierGrid(n, T.(n))
    half = T(-0.5)
    gap = eps(T) / 8
    for (shape, x, node, scale) in (
        (NGP(), prevfloat(half), 5, one(T)),
        (NGP(), half, 1, one(T)),
        (NGP(), nextfloat(half), 1, one(T)),
        (CIC(), -gap, 5, inv(gap)),
        (TSC(), prevfloat(half), 4, T(2) / (half - prevfloat(half))^2),
        (PCS(), -gap, 4, T(6) / gap^3),
    )
        # Each selected plane has cardinal weight 1/scale. A translation
        # through the full period rounds x onto a tie or knot instead.
        row = ParticleSet{length(n),T}(1)
        row.x[1][1] = x
        ps = dev(row)
        plane = zeros(T, n)
        selectdim(plane, 1, node) .= scale
        field = dev(plane)
        out = ntuple(_ -> dev(zeros(T, 1)), 3)
        grid = similar(field)
        deposit_scalar!(grid, ps, dev(T[scale]), g, shape)
        @test sum(selectdim(Array(grid), 1, node)) ≈ one(T) atol = 8eps(T)
        gather_scalar!(out[1], field, ps, g, shape)
        @test only(Array(out[1])) ≈ one(T) atol = 8eps(T)
        gather_vector!(out, (field, field, field), ps, g, shape)
        @test all(a -> abs(only(Array(a)) - 1) <= 8eps(T), out)
    end
end

@testset "CUDA negative image includes the represented width error $T" for T in (Float32, Float64)
    g = FourierGrid((7,), (one(T),))
    row = ParticleSet{1,T}(1)
    x = row.x[1][1] = -eps(T) / 8
    Q = Rational{BigInt}
    delta = (1 + Q(x)) / Q(only(g.dx)) - 7
    field = zeros(T, 7)
    field[delta < 0 ? 7 : 2] = 1
    out = dev(zeros(T, 1))
    gather_scalar!(out, dev(field), dev(row), g, CIC())
    @test only(Array(out)) == T(abs(delta))

    # A primary image that is exact must take the identical chart,
    # even where changing the division origin would break an NGP tie.
    for (n, L) in ((7, T(0.3)), (11, T(0.1)), (13, T(1.5)))
        row = ParticleSet{1,T}(2)
        row.x[1] .= (-L / 2, L / 2)
        out = dev(zeros(T, 2))
        gather_scalar!(out, dev(T.(1:n)), dev(row), FourierGrid((n,), (L,)), NGP())
        @test first(Array(out)) == last(Array(out))
    end
end

@testset "CIC chart range on both sides of the seam $T" for T in (Float32, Float64)
    x, dx, scale = T === Float32 ? (2.0f0^-120, 2.0f0^40, 2.0f0^100) : (0x1p-1000, 0x1p100, 0x1p970)
    g = FourierGrid((8,), (8dx,))
    Q = Rational{BigInt}
    @test iszero(x / dx)
    @test floatmin(T) < Q(scale) * Q(x) / Q(dx) < one(T)
    for (sign, node) in ((1, 2), (-1, 8))
        p = ParticleSet{1,T}(1)
        p.x[1][1] = sign * x
        row = dev(p)
        mesh = zeros(T, 8)
        mesh[node] = scale
        field, vals = dev(mesh), dev(T[scale])
        out = ntuple(_ -> dev(T[7]), 3)
        density = dev(fill(T(7), 8))
        @test_throws ArgumentError deposit_scalar!(density, row, vals, g, CIC())
        @test_throws ArgumentError gather_scalar!(out[1], field, row, g, CIC())
        @test_throws ArgumentError gather_vector!(out, (field, field, field), row, g, CIC())
        @test all(==(7), Array(density)) && all(v -> only(Array(v)) == 7, out)
        fill!(row.x[1], sign * dx * floatmin(T))
        deposit_scalar!(density, row, vals, g, CIC())
        gather_scalar!(out[1], field, row, g, CIC())
        @test Array(density)[node] == only(Array(out[1])) == scale * floatmin(T)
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

@testset "An isolated cubic tail across the periodic seam $T" for T in (Float32, Float64)
    # A single nonzero field value must sample the same outer basis
    # function as a particle depositing an equal source at that node.
    g = FourierGrid((8,), (T(8),))
    scale = T === Float32 ? 2.0f0^100 : 0x1p970
    powers = T === Float32 ? (-50, -49, -41) : (-360, -357, -339)
    for exponent in powers, sign in (-1, 1)
        x = T(2)^exponent
        target = T(Rational{BigInt}(x)^3 * Rational{BigInt}(scale) / 6)
        @test floatmin(T) <= target < one(T)
        p = ParticleSet{1,T}(1)
        p.x[1][1] = sign * x
        row = dev(p)
        node = sign > 0 ? 3 : 7
        grid = zeros(T, 8)
        grid[node] = scale
        f, a = dev(grid), dev(T[scale])
        density = dev(fill(T(7), 8))
        out = ntuple(_ -> dev(T[7]), 3)
        if T === Float64 && exponent < -339
            @test_throws ArgumentError deposit_scalar!(density, row, a, g, PCS())
            @test_throws ArgumentError gather_scalar!(out[1], f, row, g, PCS())
            @test_throws ArgumentError gather_vector!(out, (f, f, f), row, g, PCS())
            @test all(==(7), Array(density)) && all(v -> only(Array(v)) == 7, out)
        else
            deposit_scalar!(density, row, a, g, PCS())
            gather_scalar!(out[1], f, row, g, PCS())
            @test Array(density)[node] == only(Array(out[1])) == target
            gather_vector!(out, (f, f, f), row, g, PCS())
            @test all(v -> only(Array(v)) == target, out)
        end
    end
end
