using HybridPlasmaPIC, Test, LinearAlgebra, FFTW
import MPI, PencilFFTs, PencilArrays
BLAS.set_num_threads(1)
FFTW.set_num_threads(1)
ensure_mpi_initialized!()
const comm = MPI.COMM_WORLD
const rank = Int(MPI.Comm_rank(comm))
const ranks = Int(MPI.Comm_size(comm))
const N = (3, 5, 5)
function waves(T, c, grid)
    tol = 128eps(T)
    ps = ParticleSet{3,T}[]
    st = distributed_implicit_empic(grid, ps; c, nonlinear_rtol = 0, nonlinear_atol = tol)
    E = PencilArrays.global_view(st.fields.E[3])
    B = PencilArrays.global_view(st.fields.B[1])
    a = min(c, one(T)) / 8
    b = a / c
    wave(i, θ) = cos(2pi * (i[2] - 1) / 5 - θ)
    for i in CartesianIndices(E)
        E[i] = a * wave(i, 0)
        B[i] = b * wave(i, 0)
    end
    init!(st, ps)
    initial = Float64(implicit_em_diagnostics(st).total)
    phase = 0.0
    maxerr = 0.0
    for dt in T.((1, 0.5, 1.5))
        h = dt / c
        phase += 2atan(dt * pi / 5)
        step!(st, st.owners, h)
        d = implicit_em_diagnostics(st)
        err = maximum(
            i -> max(abs(E[i] / a - wave(i, phase)), abs(B[i] / b - wave(i, phase))),
            CartesianIndices(E),
        )
        maxerr = max(maxerr, MPI.Allreduce(err, max, comm))
        @test abs(Float64(d.total) / initial - 1) < 64tol
        @test d.last_report.electric_residual <= tol && d.last_report.magnetic_residual <= tol
    end
    rank == 0 && println((; T, c, maxerr, peak = Int(Sys.maxrss())))
    flush(stdout)
    @test maxerr < 64tol
end
@testset "Vacuum propagation" begin
    for T in (Float32, Float64)
        grid = distributed_fourier_grid(N, T.(N); process_grid = (ranks, 1))
        far = T(2)^(T == Float32 ? 28 : 57)
        for c in (T(2), far, inv(far))
            waves(T, c, grid)
        end
    end
end
MPI.Barrier(comm)
