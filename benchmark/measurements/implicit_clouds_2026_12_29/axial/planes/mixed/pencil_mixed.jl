module DistributedMixedAxis
using HybridPlasmaPIC, Test, LinearAlgebra
using MPI, PencilArrays, PencilFFTs
ensure_mpi_initialized!()
const COMM = MPI.COMM_WORLD
const RANKS = Int(MPI.Comm_size(COMM))
const RANK = mpi_comm_rank()
const H = HybridPlasmaPIC
BLAS.set_num_threads(1)
H.FFTW.set_num_threads(1)
@assert realpath(pkgdir(H)) == realpath(pwd()) && Threads.nthreads() == 1

@show VERSION pathof(H)
function probe(T, n, d, layout)
    D, m = length(n), prod(n)
    L = ntuple(i -> i == d ? T(8) : T(n[i] / 2), D)
    g = distributed_fourier_grid(n, L; process_grid = layout)
    st = distributed_implicit_empic(g, ParticleSet{3,T}[]; c = 2)
    cells = CartesianIndices(st._layout.by_rank[st._layout.rank])
    m = length(cells)
    st.work.h = T(1 / 4)
    N = H._implicit_pic_right_preconditioner(st)
    weak = T(2)^-(T === Float32 ? 50 : 100)
    t = mod1(d + 1, 3)
    r = mod1(d + 2, 3)
    k = 2π / 8
    a = k / 4
    for strong in (0, 3m)
        rhs = zeros(T, 6m)
        want = zeros(T, 6m)
        for (i, I) in enumerate(cells)
            g = 2I[d] / n[d]
            rhs[strong+(d-1)*m+i] = T(sinpi(g) + 0.5) / 2
            rhs[3m-strong+(d-1)*m+i] = weak
            rhs[(t-1)*m+i] = T(cospi(g)) / 8
            want[(t-1)*m+i] = cospi(g) / (8 * (1 + a^2))
            want[(r+2)*m+i] = a * sinpi(g) / (16 * (1 + a^2))
        end
        out = mul!(similar(rhs), N, rhs)
        w = 3m - strong + (d - 1) * m
        s = strong + (d - 1) * m
        rel = maximum(abs, out[w+1:w+m] .- weak) / weak
        err = maximum(abs, out[s+1:s+m] - rhs[s+1:s+m])
        field = maximum(
            q -> maximum(abs, out[(q-1)*m+1:q*m] - want[(q-1)*m+1:q*m]),
            filter(q -> mod1(q, 3) != d, 1:6),
        )
        rel, err, field = MPI.Allreduce([rel, err, field], max, COMM)
        @test field <= 64eps(T)
        RANK == 0 && println((; T, n, d, layout, strong = strong > 0 ? :B : :E, rel, err, field))
        if "--assert" in ARGS
            @test iszero(rel) && iszero(err)
        end
    end
end
@testset "Mixed longitudinal and transverse waves" begin
    for T in (Float32, Float64), d = 1:3, layout in unique(((2, RANKS ÷ 2), (RANKS ÷ 2, 2)))
        probe(T, (9, 9, 9), d, layout)
    end
end
end
