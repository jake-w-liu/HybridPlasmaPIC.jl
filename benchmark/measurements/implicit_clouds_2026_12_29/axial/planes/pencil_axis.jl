using HybridPlasmaPIC, MPI, PencilArrays, PencilFFTs, LinearAlgebra, Test
ensure_mpi_initialized!()
const COMM = MPI.COMM_WORLD
const RANK = Int(MPI.Comm_rank(COMM))
const RANKS = Int(MPI.Comm_size(COMM))
@assert Threads.nthreads() == BLAS.get_num_threads() == 1 && RANKS in (2, 4, 8)
function test_axes(T, layout)
    n = (9, 9, 9)
    grid = distributed_fourier_grid(n, T.((8, 8, 8)); process_grid = layout)
    st = distributed_implicit_empic(grid, ParticleSet{3,T}[]; c = 2)
    st.work.h = T(1 / 4)
    N = HybridPlasmaPIC._implicit_pic_right_preconditioner(st)
    owned = st._layout.by_rank[st._layout.rank]
    cells = CartesianIndices(owned)
    m = length(cells)
    for axis = 1:3, strong in (0, 3m)
        rhs = zeros(T, 6m)
        weak = T(2)^-(T === Float32 ? 50 : 100)
        for (i, I) in enumerate(cells)
            rhs[strong+(axis-1)*m+i] = T(sinpi(2I[axis] / 9) + 0.5) / 2
            rhs[3m-strong+(axis-1)*m+i] = weak
        end
        out = mul!(similar(rhs), N, rhs)
        k = 3m - strong + (axis - 1) * m
        relative = MPI.Allreduce(maximum(abs, out[k+1:k+m] .- weak) / weak, max, COMM)
        changed = MPI.Allreduce(count(!iszero, out - rhs), +, COMM)
        RANK == 0 && println((; T, layout, axis, strong = strong > 0 ? :B : :E, relative, changed))
        "--assert" in ARGS && @test changed == 0
    end
    # An E_x jump across a y ownership seam is not an axial field even
    # when each local slab is constant. The inverse must excite B_z.
    stop = minimum(r -> last(r[2]), st._layout.by_rank)
    if stop < n[2]
        rhs = zeros(T, 6m)
        for (i, I) in enumerate(cells)
            rhs[i] = I[2] <= stop
        end
        out = mul!(similar(rhs), N, rhs)
        peak = MPI.Allreduce(maximum(abs, out[5m+1:6m]), max, COMM)
        RANK == 0 && println((; T, layout, stop, peak))
        @test peak > 1e-3
    end
end
@testset "Axial rows and a transverse jump" begin
    for T in (Float32, Float64), layout in unique(((2, RANKS ÷ 2), (RANKS ÷ 2, 2)))
        test_axes(T, layout)
    end
end
