using HybridPlasmaPIC, LinearAlgebra, FFTW, Test
import MPI, PencilArrays, PencilFFTs
BLAS.set_num_threads(1)
FFTW.set_num_threads(1)
ensure_mpi_initialized!()
const H = HybridPlasmaPIC
const X = Base.get_extension(H, :HybridPlasmaPICPencilFFTSExt)
const comm = MPI.COMM_WORLD
const rank = MPI.Comm_rank(comm)
const nranks = MPI.Comm_size(comm)
function scan(T, layout)
    cells = (3, 3, 3)
    g = distributed_fourier_grid(cells, T.(cells); process_grid = layout)
    inds = CartesianIndices(cells)
    large = T(2)^(precision(T) + 5)
    vacuum = ParticleSet{3,T}[]
    build() = distributed_implicit_empic(g, vacuum)
    function seed!(dest, f)
        dd = PencilArrays.global_view(dest)
        for I in CartesianIndices(dd)
            dd[I] = f(I)
        end
    end
    function project(a, d)
        m = build()
        seed!(m.fields.E[d], I -> a[I])
        init!(m, vacuum)
        return map(parent, m.fields.E)
    end
    for d = 1:3
        F = [I[d] == 2 ? T((1, 0, -1)[I[mod1(d + 1, 3)]]) : zero(T) for I in inds]
        G = [(large, zero(T), -large)[I[d]] for I in inds]
        A = project(F, d)
        B = project(F .+ G, d)
        diff = map((a, b) -> MPI.Allreduce(maximum(abs, a .- b), max, comm), A, B)
        @test maximum(diff) <= 256eps(T)
        rank == 0 && println(
            "pencil axial combined ",
            T,
            " ",
            d,
            " target=",
            map(a -> maximum(abs, a), A),
            " error=",
            diff,
            " physical=",
            map(a -> maximum(abs, a), B),
        )
    end
    st = build()
    init!(st, vacuum)
    H._implicit_em_stage!(st, vacuum, T(1 / 8))
    w = st.work
    n = length(w.old.rho_n)
    v = T(2)^(T == Float32 ? 80 : 600)
    h = inv(v)
    seed!(st.fields.B[1], I -> (v, -v, 0)[I[1]])
    seed!(st.fields.B[2], I -> (h, -h, 0)[I[1]])
    w.z[3n+1:4n] .= vec(parent(st.fields.B[1]))
    w.z[4n+1:5n] .= vec(parent(st.fields.B[2]))
    H._implicit_em_residual!(w.residual, st, w.z, false)
    err = maximum(abs, w.endpoint.B[2] ./ h .- parent(st.fields.B[2]) ./ h)
    @test MPI.Allreduce(err, max, comm) <= 256eps(T)
    rank == 0 && println(
        "pencil magnetic axial ",
        T,
        " error=",
        err,
        " retained=",
        maximum(abs, w.endpoint.B[2]),
        " expected=",
        h,
    )
end
for T in (Float32, Float64), layout in unique([(1, nranks), (nranks, 1)])
    scan(T, layout)
end
