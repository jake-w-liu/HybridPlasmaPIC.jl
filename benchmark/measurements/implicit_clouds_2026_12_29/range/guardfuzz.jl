using HybridPlasmaPIC, LinearAlgebra, FFTW, Test
import MPI, PencilArrays, PencilFFTs
@assert VERSION ≥ v"1.13" && !MPI.Initialized()
BLAS.set_num_threads(1)
FFTW.set_num_threads(1)
const H = HybridPlasmaPIC
const P = Base.get_extension(H, :HybridPlasmaPICPencilFFTSExt)
const Rat = Rational{BigInt}
function test_guard(T, shape, n)
    g = FourierGrid(n, T.(n))
    pts = (0.0, 0.25, 0.5, prevfloat(T(0.5)), nextfloat(T(0.5)), 0.6875, prevfloat(one(T)))
    np = length(pts)^2
    tiny = nextfloat(zero(T))
    p = ParticleSet{3,T}(np)
    for (i, (a, b)) in enumerate(Iterators.product(pts, pts))
        p.x[1][i] = a
        p.x[2][i] = b
        p.x[3][i] = i % 2 == 0 ? prevfloat(T(n[3])) : zero(T)
    end
    b = P._pencil_stencil_block([p], g, shape, Val(:periodic), map(x -> 1:x, n); anchored = nothing)
    values = [
        (T((11i[1] + 7i[2] - 13i[3]) % 19) * tiny, T(sin(i[1] + 7i[2] + i[3])), T(-2) * tiny)
        for i in CartesianIndices(n)
    ]
    blocks = [values[map(getindex, b.coordinates, Tuple(i))...] for i in CartesianIndices(b.size)]
    stamp = CartesianIndices(ntuple(_ -> H.width(shape), 3))
    dst = ntuple(_ -> zeros(T, np), 3)
    exact = ntuple(_ -> zeros(T, np), 3)
    orig = ntuple(_ -> zeros(T, np), 3)
    fields = ntuple(k -> map(v -> v[k], values), 3)
    H._gather_vector!(dst, fields, p, g, shape, Val(:implicit))
    H._gather_vector!(orig, fields, p, g, shape, Val(false))
    @test dst[2] == orig[2]
    @test all(==(T(-2) * tiny), dst[3])
    for i = 1:np
        shapeweights = ntuple(d -> H._stencil1d(shape, p.x[d][i]), 3)
        x = sum(stamp) do off
            j = ntuple(d -> mod1(shapeweights[d][1] + off[d], n[d]), 3)
            prod(d -> Rat(shapeweights[d][2][off[d]]), 1:3) * Rat(values[j...][1])
        end
        @test dst[1][i] == T(round(Int, x / Rat(tiny), RoundNearest)) * tiny
    end
    P._pencil_gather_population!(
        (exact,),
        (blocks,),
        b,
        p,
        g,
        shape,
        stamp,
        T,
        Val(:periodic),
        Val(:implicit),
        0,
    )
    @test dst == exact
    return count(!iszero, dst[1] .- orig[1])
end
@testset "Retain ordinary gather bits and restore tiny components" begin
    total = 0
    for T in (Float32, Float64),
        shape in (CIC(), TSC(), PCS()),
        n in ((1, 1, 1), (3, 3, 3), (5, 7, 3))

        total += test_guard(T, shape, n)
    end
    println((; changed = total))
    @test total > 0
    @test !MPI.Initialized()
end
@testset "Finite PCS gather near the upper boundary" begin
    s = PCS()
    n = (3, 3, 3)
    g = FourierGrid(n, Float64.(n))
    p = ParticleSet{3,Float64}(1)
    p.x[1][1] = 11 / 16
    f = (fill(floatmax(), n), zeros(n), zeros(n))
    dst = ntuple(_ -> zeros(1), 3)
    H._gather_vector!(dst, f, p, g, s, Val(false))
    native = dst[1][1]
    H._gather_vector!(dst, f, p, g, s, Val(:implicit))
    expected = Rat(floatmax()) * prod(d -> sum(Rat, last(H._stencil1d(s, p.x[d][1]))), 1:3)
    @test expected < Rat(floatmax())
    @test dst[1][1] == prevfloat(floatmax())
    @test abs(Rat(dst[1][1]) - expected) < Rat(eps(floatmax())) / 2
    println((; native, replayed = dst[1][1]))
end
