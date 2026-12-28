using HybridPlasmaPIC, LinearAlgebra, FFTW, Test
import MPI, PencilArrays, PencilFFTs
BLAS.set_num_threads(1);
FFTW.set_num_threads(1);
ensure_mpi_initialized!()
const R = MPI.Comm_size(MPI.COMM_WORLD)
const K = MPI.Comm_rank(MPI.COMM_WORLD)
@testset "scaled longitudinal DC" begin
    for T in (Float32, Float64)
        n = (3, 3, 3)
        g = distributed_fourier_grid(n, T.(n); process_grid = (1, R))
        s = ParticleSet{3,T}[]
        st = distributed_implicit_empic(g, s)
        huge = floatmax(T) / 4
        tiny = nextfloat(zero(T))
        for small in (3tiny, 3000tiny)
            a = PencilArrays.global_view(st.fields.E[1])
            for I in CartesianIndices(a)
                a[I] = (huge, small, -huge)[I[1]]
            end
            init!(st, s)
            result = first(parent(st.fields.E[1]))
            K == 0 && println("scaled ", T, " want=", small / 3, " got=", result)
            @test all(==(small / 3), parent(st.fields.E[1]))
        end
    end
end
