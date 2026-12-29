# Standalone CPU rank probe. Run under the package launcher with 2, 4 or 8 ranks.
using HybridPlasmaPIC, MPI, PencilArrays, PencilFFTs, LinearAlgebra, Test
ensure_mpi_initialized!()
@assert realpath(pkgdir(HybridPlasmaPIC)) == realpath(pwd())
const COMM = MPI.COMM_WORLD
const RANK = Int(MPI.Comm_rank(COMM))
const RANKS = Int(MPI.Comm_size(COMM))
@assert Threads.nthreads() == BLAS.get_num_threads() == 1 && RANKS in (2, 4, 8)

function polarizations(T, n, layout, c)
    grid = distributed_fourier_grid(n, T.(n); process_grid = layout)
    st = distributed_implicit_empic(grid, ParticleSet{3,T}[]; c)
    st.work.h = T(1 / 4)
    inverse = HybridPlasmaPIC._implicit_pic_right_preconditioner(st)
    cells = CartesianIndices(st._layout.by_rank[st._layout.rank])
    m = length(cells)
    row(q) = (q-1)*m+1:q*m
    weak = T(2)^-(T === Float32 ? 50 : 100)
    for d = 1:3, (e, b) in ((one(T), weak), (weak, one(T)))
        t, r = mod1(d + 1, 3), mod1(d + 2, 3)
        a = π * c / (4n[d])
        gain = c * a / (1 + a^2)
        loneE, loneB, target = zeros(T, 6m), zeros(T, 6m), zeros(T, 6m)
        for (i, I) in enumerate(cells)
            phase = 2I[d] / n[d]
            s, q = sinpi(phase), cospi(phase)
            loneE[row(t)[i]] = e * T(s)
            loneB[row(t + 3)[i]] = b * T(q)
            target[row(t)[i]] = e * s / (1 + a^2)
            target[row(r + 3)[i]] = -e * (a / c) * q / (1 + a^2)
            target[row(r)[i]] = -b * gain * s
            target[row(t + 3)[i]] = b * q / (1 + a^2)
        end
        both = loneE + loneB
        out = mul!(similar(both), inverse, both)
        for (alone, cols, scale) in ((loneE, (t, r + 3), e), (loneB, (r, t + 3), b * max(1, gain)))
            result = mul!(similar(both), inverse, alone)
            distance(x, y) = maximum(i -> maximum(abs, x[row(i)] - y[row(i)]), cols) / scale
            isolated = MPI.Allreduce(distance(result, target), max, COMM)
            error = MPI.Allreduce(distance(out, target), max, COMM)
            leak = MPI.Allreduce(distance(out, result), max, COMM)
            if RANK == 0
                println((; T, n, layout, c, d, e, b, cols, isolated, error, leak))
                flush(stdout)
            end
            @test isolated <= 64eps(T)
            @test error <= 64eps(T)
            @test iszero(leak)
        end
    end
end

@testset "Independent pencil polarizations" begin
    for T in (Float32, Float64),
        layout in unique(((2, RANKS ÷ 2), (RANKS ÷ 2, 2))),
        n in ((9, 9, 9), (9, 11, 13)),
        c in (T(2), T(2)^(T === Float32 ? 28 : 57))

        polarizations(T, n, layout, c)
    end
end
