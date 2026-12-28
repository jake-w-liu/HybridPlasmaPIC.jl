using HybridPlasmaPIC, Random, Test
import MPI, PencilArrays, PencilFFTs
ensure_mpi_initialized!()
const HP = HybridPlasmaPIC
const XP = Base.get_extension(HP, :HybridPlasmaPICPencilFFTSExt)
const C = MPI.COMM_WORLD
const R = MPI.Comm_rank(C)
@assert MPI.Comm_size(C) == 2
const Q = Rational{BigInt}
const N = (5, 5, 5)
const CELLS = CartesianIndices(N)
function test_deposit(T, shape, process_grid)
    dx = T.((0.5, 0.75, 2.0))
    volume = prod(Q, dx)
    g = distributed_fourier_grid(N, N .* dx; process_grid)
    layout = XP._pencil_particle_layout(g)
    out = ntuple(_ -> distributed_field(g), 4)
    rng = Xoshiro(0x147)
    weights = rand(rng, T, length(CELLS))
    weights[1] = T === Float64 ? T(2)^-160 : T(2)^-110
    a = randn(rng, T, length(CELLS))
    b = randn(rng, T, length(CELLS))
    δ = T(2)^(-precision(T) - 90)
    coords = ntuple(d -> T[(I[d] - 1) * dx[d] for I in CELLS][:], 3)
    cloud = ParticleSet{3,T}(length(CELLS); q = 1, m = 1)
    cloud.weight .= weights
    foreach(copyto!, cloud.x, coords)
    cloud.v[1] .= R == 0 ? a : b
    cloud.v[2] .= R == 0 ? a : -a
    cloud.v[3] .= R == 0 ? b : δ * b
    offset = T.((0, -3 / 16, 0, 0))
    order = (0, 1, 2, 3)
    stencil =
        shape isa CIC ? (zero(T), one(T), zero(T)) :
        shape isa TSC ? T.((1 / 8, 3 / 4, 1 / 8)) : T.((1 / 6, 2 / 3, 1 / 6))
    function deposit()
        XP._pencil_deposit_moments!(out, [cloud], g, layout, offset, order, shape, "fresh oracle")
    end
    # The expected values use every marker on both ranks and the known
    # integer-node tensor weights, with the whole expression rounded once.
    expected = ntuple(_ -> zeros(Q, N), 4)
    for (p, I) in enumerate(CELLS)
        terms = (Q(2), Q(a[p]) + Q(b[p]), Q(0), Q(b[p]) + Q(δ * b[p]))
        for r in CartesianIndices((-1:1, -1:1, -1:1))
            weight = prod(i -> Q(stencil[i+2]), Tuple(r))
            iszero(weight) && continue
            J = CartesianIndex(mod1.(Tuple(I + r), N))
            for c = 1:4
                expected[c][J] += Q(weights[p]) * terms[c] * weight
            end
        end
    end
    setprecision(BigFloat, 4096) do
        for k = 1:2
            foreach(f -> fill!(parent(f), T(NaN)), out)
            deposit()
            for c = 1:4
                x = PencilArrays.global_view(out[c])
                ok = all(CartesianIndices(x)) do I
                    want = T(BigFloat(Q(offset[c]) + expected[c][I] / volume))
                    isequal(x[I], want)
                end
                @test ok
            end
        end
    end
    MPI.Barrier(C)
end
@testset "Independent tensor weights and rational remote replay" begin
    for T in (Float32, Float64), shape in (CIC(), TSC(), PCS()), grid in ((2, 1), (1, 2))
        test_deposit(T, shape, grid)
    end
end
MPI.Barrier(C)
